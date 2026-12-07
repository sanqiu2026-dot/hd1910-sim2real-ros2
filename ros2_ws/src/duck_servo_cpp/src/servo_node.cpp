#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <sys/select.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float64.hpp"

using namespace std::chrono_literals;

struct ServoFeedback {
  int position = 0;      // 0 ~ 4095
  int speed = 0;         // steps/s (带正负号)
  double load_pct = 0.0; // -100.0% ~ +100.0%
  double voltage = 0.0;  // V
  int temperature = 0;   // °C
};

class FeetechSerialDriver {
public:
  bool open_port(const std::string &port) {
    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_SYNC);
    if (fd_ < 0) return false;

    struct termios tty {};
    if (tcgetattr(fd_, &tty) != 0) return false;
    cfmakeraw(&tty);
    cfsetispeed(&tty, B1000000);
    cfsetospeed(&tty, B1000000);
    tty.c_cflag |= (CLOCAL | CREAD);
    tty.c_cflag &= ~CSIZE;
    tty.c_cflag |= CS8;
    tty.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS);
    return tcsetattr(fd_, TCSANOW, &tty) == 0;
  }

  void close_port() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  // 控制扭矩开关：enable=false 即泄力（关节可自由手掰）
  bool set_torque(uint8_t id, bool enable) {
    std::vector<uint8_t> pkt = {0xFF, 0xFF, id, 0x04, 0x03, 0x28, static_cast<uint8_t>(enable ? 1 : 0)};
    pkt.push_back(calc_checksum(pkt));
    tcflush(fd_, TCIFLUSH);
    return ::write(fd_, pkt.data(), pkt.size()) == static_cast<ssize_t>(pkt.size());
  }

  // 下发位置、速度(steps/s)、加速度指令（寄存器 0x29 起连写 7 字节）
  bool write_pos_ex(uint8_t id, uint16_t pos, uint16_t speed, uint8_t acc) {
    std::vector<uint8_t> pkt = {
      0xFF, 0xFF, id, 0x0A, 0x03, 0x29,
      acc,
      static_cast<uint8_t>(pos & 0xFF), static_cast<uint8_t>((pos >> 8) & 0xFF),
      0x00, 0x00,
      static_cast<uint8_t>(speed & 0xFF), static_cast<uint8_t>((speed >> 8) & 0xFF)
    };
    pkt.push_back(calc_checksum(pkt));
    tcflush(fd_, TCIFLUSH);
    return ::write(fd_, pkt.data(), pkt.size()) == static_cast<ssize_t>(pkt.size());
  }

  // 单次突发读取 8 字节（0x38~0x3F）：位置、速度、负载、电压、温度
  bool read_feedback(uint8_t id, ServoFeedback &fb) {
    std::vector<uint8_t> req = {0xFF, 0xFF, id, 0x04, 0x02, 0x38, 0x08};
    req.push_back(calc_checksum(req));

    tcflush(fd_, TCIFLUSH);
    if (::write(fd_, req.data(), req.size()) != static_cast<ssize_t>(req.size())) {
      return false;
    }

    // 应答帧长度 = 帧头(2) + ID(1) + 长度(1) + 状态(1) + 数据(8) + 校验(1) = 14 字节
    std::vector<uint8_t> resp;
    resp.reserve(14);
    uint8_t buf[32];
    auto deadline = std::chrono::steady_clock::now() + 12ms;

    while (resp.size() < 14) {
      auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return false;
      auto rem_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();

      fd_set fds;
      FD_ZERO(&fds);
      FD_SET(fd_, &fds);
      struct timeval tv {};
      tv.tv_sec = 0;
      tv.tv_usec = static_cast<long>(rem_us);

      int ret = select(fd_ + 1, &fds, nullptr, nullptr, &tv);
      if (ret <= 0) return false;

      ssize_t n = ::read(fd_, buf, std::min<size_t>(sizeof(buf), 14 - resp.size()));
      if (n > 0) resp.insert(resp.end(), buf, buf + n);
    }

    if (resp[0] != 0xFF || resp[1] != 0xFF || resp[2] != id) return false;
    uint8_t expected_cs = calc_checksum(std::vector<uint8_t>(resp.begin(), resp.end() - 1));
    if (resp.back() != expected_cs) return false;

    const uint8_t *d = &resp[5];
    fb.position = d[0] | (d[1] << 8);

    uint16_t raw_spd = d[2] | (d[3] << 8);
    fb.speed = (raw_spd & 0x8000) ? -static_cast<int>(raw_spd & 0x7FFF) : static_cast<int>(raw_spd & 0x7FFF);

    uint16_t raw_load = d[4] | (d[5] << 8);
    int load_signed = (raw_load & 0x0400) ? -static_cast<int>(raw_load & 0x03FF) : static_cast<int>(raw_load & 0x03FF);
    fb.load_pct = load_signed / 10.0;

    fb.voltage = d[6] / 10.0;
    fb.temperature = d[7];
    return true;
  }

private:
  int fd_ = -1;

  uint8_t calc_checksum(const std::vector<uint8_t> &pkt) {
    uint32_t sum = 0;
    for (size_t i = 2; i < pkt.size(); ++i) sum += pkt[i];
    return static_cast<uint8_t>(~sum & 0xFF);
  }
};

class ServoJointCppNode : public rclcpp::Node {
public:
  ServoJointCppNode() : Node("servo_joint_cpp_node") {
    if (!driver_.open_port("/dev/ttyACM0")) {
      RCLCPP_ERROR(get_logger(), "串口 /dev/ttyACM0 打开失败！");
      throw std::runtime_error("Serial open failed");
    }
    driver_.set_torque(servo_id_, true);

    joint_pub_ = create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
    target_sub_ = create_subscription<std_msgs::msg::Float64>(
      "/target_angle", 10, std::bind(&ServoJointCppNode::target_cb, this, std::placeholders::_1));
    reset_sub_ = create_subscription<std_msgs::msg::Bool>(
      "/reset_safety", 10, std::bind(&ServoJointCppNode::reset_cb, this, std::placeholders::_1));

    // 50Hz (20ms) 实时读取与安全监控循环
    timer_ = create_wall_timer(20ms, std::bind(&ServoJointCppNode::loop_cb, this));
    RCLCPP_INFO(get_logger(), "C++ 50Hz 舵机节点已启动 (ID=%d, 堵转泄力阈值=50%%)", servo_id_);
  }

  ~ServoJointCppNode() override {
    driver_.close_port();
  }

private:
  void loop_cb() {
    ServoFeedback fb;
    if (!driver_.read_feedback(servo_id_, fb)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "串口读取超时或校验失败");
      return;
    }

    // 安全监控 1：堵转过载自动泄力（连续 20 帧 = 0.4 秒超过 50% 负载）
    if (!safety_tripped_) {
      if (std::abs(fb.load_pct) > 50.0) {
        overload_ticks_++;
        if (overload_ticks_ >= 20) {
          driver_.set_torque(servo_id_, false);
          safety_tripped_ = true;
          RCLCPP_ERROR(get_logger(),
            "触发堵转保护！(负载 %.1f%%) 已自动泄力，发送 /reset_safety=true 恢复", fb.load_pct);
        }
      } else {
        overload_ticks_ = 0;
      }

      // 安全监控 2：过温与异常电压
      if (fb.temperature > 65 || fb.voltage < 4.2 || fb.voltage > 8.4) {
        driver_.set_torque(servo_id_, false);
        safety_tripped_ = true;
        RCLCPP_ERROR(get_logger(),
          "触发硬件异常保护！(电压 %.1fV, 温度 %d°C) 已自动泄力", fb.voltage, fb.temperature);
      }
    }

    // 每 2 秒打印一次健康诊断日志
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
      "状态 | 角度: %.1f° | 负载: %+.1f%% | 电压: %.1fV | 温度: %d°C | 保护锁: %s",
      fb.position * 360.0 / 4096.0, fb.load_pct, fb.voltage, fb.temperature,
      safety_tripped_ ? "已泄力" : "正常");

    // 发布标准 JointState（effort 填入归一化负载 -1.0 ~ +1.0）
    sensor_msgs::msg::JointState msg;
    msg.header.stamp = now();
    msg.name = {"servo_5_joint"};
    msg.position = {fb.position * (2.0 * M_PI / 4096.0)};
    msg.velocity = {fb.speed * (2.0 * M_PI / 4096.0)};
    msg.effort = {fb.load_pct / 100.0};
    joint_pub_->publish(msg);
  }

  void target_cb(const std_msgs::msg::Float64::SharedPtr msg) {
    if (safety_tripped_) {
      RCLCPP_WARN(get_logger(), "处于安全泄力状态，已拦截指令！请先发送 /reset_safety");
      return;
    }
    double clamped = std::clamp(msg->data, min_deg_, max_deg_);
    uint16_t target_pos = static_cast<uint16_t>(clamped / 360.0 * 4095.0);
    // 速度 2000 steps/s (~29 RPM), 加速度 50
    driver_.write_pos_ex(servo_id_, target_pos, 2000, 50);
  }

  void reset_cb(const std_msgs::msg::Bool::SharedPtr msg) {
    if (msg->data && safety_tripped_) {
      overload_ticks_ = 0;
      safety_tripped_ = false;
      driver_.set_torque(servo_id_, true);
      RCLCPP_INFO(get_logger(), "安全保护已解除，舵机恢复扭矩输出。");
    }
  }

  FeetechSerialDriver driver_;
  uint8_t servo_id_ = 5;
  double min_deg_ = 90.0;
  double max_deg_ = 270.0;
  int overload_ticks_ = 0;
  bool safety_tripped_ = false;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr target_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr reset_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ServoJointCppNode>());
  rclcpp::shutdown();
  return 0;
}
