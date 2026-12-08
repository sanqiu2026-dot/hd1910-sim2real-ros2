#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float64.hpp"

using namespace std::chrono_literals;

class PolicyHilNode : public rclcpp::Node {
public:
  PolicyHilNode(bool self_test_only = false)
  : Node("duck_policy_hil_node"),
    ort_env_(ORT_LOGGING_LEVEL_WARNING, "duck_policy_hil"),
    mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
  {
    model_path_ = declare_parameter<std::string>(
      "model_path", std::string(std::getenv("HOME")) + "/duck_compliant_rl/duck_policy_compliant.onnx");
    compliant_mode_ = declare_parameter<bool>("compliant_mode", true);
    wave_target_ = declare_parameter<bool>("wave_target", true);
    motion_scale_ = declare_parameter<double>("motion_scale", 4.8);  // 放大物理摆幅至 ~80° 跨度

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(ort_env_, model_path_.c_str(), opts);

    obs_.fill(0.0f);
    obs_[2] = -1.0f;
    prev_action_.fill(0.0f);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) run_onnx_inference();
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - t0).count();

    RCLCPP_INFO(get_logger(),
      "[C++ ONNX Runtime] 单帧推理: %.4f ms | 摆幅倍率: %.1fx | 模式: %s",
      us / 1000.0 / 1000.0, motion_scale_,
      compliant_mode_ ? "COMPLIANT (大行程柔顺退让)" : "STIFF (刚性抗拒基线)");

    if (self_test_only) return;

    target_pub_ = create_publisher<std_msgs::msg::Float64>("/target_angle", 10);
    reset_pub_ = create_publisher<std_msgs::msg::Bool>("/reset_safety", 10);
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", 10, std::bind(&PolicyHilNode::joint_cb, this, std::placeholders::_1));

    timer_ = create_wall_timer(20ms, std::bind(&PolicyHilNode::control_loop, this));
    start_time_ = now();
  }

private:
  std::array<float, 14> run_onnx_inference() {
    std::array<int64_t, 2> shape{1, 64};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
      mem_info_, obs_.data(), obs_.size(), shape.data(), shape.size());
    const char *in_names[] = {"obs"};
    const char *out_names[] = {"action"};

    auto out_tensors = session_->Run(
      Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
    const float *ptr = out_tensors[0].GetTensorData<float>();

    std::array<float, 14> act{};
    std::memcpy(act.data(), ptr, sizeof(float) * 14);
    return act;
  }

  void joint_cb(const sensor_msgs::msg::JointState::SharedPtr msg) {
    if (msg->position.empty()) return;
    real_pos_rad_ = msg->position[0];
    real_vel_rad_s_ = msg->velocity.empty() ? 0.0 : msg->velocity[0];
    real_effort_ = msg->effort.empty() ? 0.0 : msg->effort[0];
    last_fb_time_ = now();

    if (!has_feedback_) {
      has_feedback_ = true;
      init_deg_ = real_pos_rad_ * 180.0 / M_PI;
      last_sent_deg_ = init_deg_;
      soft_start_begin_ = now();

      std_msgs::msg::Bool unlock;
      unlock.data = true;
      reset_pub_->publish(unlock);
      RCLCPP_INFO(get_logger(), "捕获初始角度 %.1f°，启动 2.0s 平滑缓启动...", init_deg_);
    }
  }

  void control_loop() {
    if (!has_feedback_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "等待 /joint_states 真机反馈...");
      return;
    }
    double fb_age_ms = (now() - last_fb_time_).seconds() * 1000.0;
    if (fb_age_ms > 200.0) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
        "[看门狗拦截] 舵机反馈超时 %.1f ms (>200ms)，暂停下发！", fb_age_ms);
      return;
    }

    double elapsed = (now() - start_time_).seconds();
    float target_yaw = wave_target_ ? static_cast<float>(0.45 * std::sin(2.0 * M_PI * 0.16 * elapsed)) : 0.0f;

    // 将放大后的物理行程加上柔顺偏置还原回仿真尺度，保证 ONNX 状态分布严格对齐
    double net_servo_rad = (real_pos_rad_ - M_PI) - (compliance_offset_deg_ * M_PI / 180.0);
    double sim_equiv_rad = net_servo_rad / std::max(1.0, motion_scale_);

    obs_.fill(0.0f);
    obs_[2] = -1.0f;
    constexpr int HIL_IDX = 7;
    obs_[6 + HIL_IDX] = static_cast<float>(sim_equiv_rad);
    obs_[20 + HIL_IDX] = static_cast<float>((real_vel_rad_s_ / std::max(1.0, motion_scale_)) * 0.1);
    for (int i = 0; i < 14; ++i) obs_[34 + i] = prev_action_[i];
    float real_torque_nm = static_cast<float>(real_effort_ * 1.8);
    obs_[48 + HIL_IDX] = std::clamp(real_torque_nm / 2.0f, -2.0f, 2.0f);
    obs_[62] = target_yaw;
    obs_[63] = 0.0f;

    auto action = run_onnx_inference();
    for (int i = 0; i < 14; ++i) {
      if (!std::isfinite(action[i])) return;
      action[i] = std::clamp(action[i], -1.0f, 1.0f);
    }
    prev_action_ = action;

    // 映射至 ~140° ~ 220° 大幅度巡航区间
    double onnx_deg = 180.0 + (static_cast<double>(action[HIL_IDX]) * 0.50 * motion_scale_) * (180.0 / M_PI);

    double real_deg = real_pos_rad_ * 180.0 / M_PI;
    double real_vel_deg_s = std::abs(real_vel_rad_s_ * 180.0 / M_PI);
    double load_signed_pct = real_effort_ * 100.0;
    double load_abs_pct = std::abs(load_signed_pct);

    if (compliant_mode_) {
      // 动态死区：静止/被挡停时仅 3.3%（手指 5% 轻推即触发），空载高速转动时自动补偿齿轮摩擦
      double dynamic_deadzone = 3.3 + 0.07 * real_vel_deg_s;
      if (load_abs_pct > dynamic_deadzone) {
        hold_ticks_ = 15;  // 0.3s 保持窗口
        // 实测极性对齐：往大角度推负载为 +，往小角度推负载为 -
        double dir = (load_signed_pct > 0.0) ? 1.0 : -1.0;
        double step_yield = dir * 0.85 * (load_abs_pct - dynamic_deadzone);
        step_yield = std::clamp(step_yield, -4.5, 4.5);
        compliance_offset_deg_ = std::clamp(compliance_offset_deg_ + step_yield, -60.0, 60.0);
      } else {
        if (hold_ticks_ > 0) {
          hold_ticks_--;
        } else {
          // 松手后以最高 45 deg/s 大跨度丝滑回弹
          double step_back = std::clamp(-0.08 * compliance_offset_deg_, -0.90, 0.90);
          compliance_offset_deg_ += step_back;
          if (std::abs(compliance_offset_deg_) < 0.1) compliance_offset_deg_ = 0.0;
        }
      }
    } else {
      compliance_offset_deg_ = 0.0;
    }

    double desired_deg = onnx_deg + compliance_offset_deg_;
    double ramp_alpha = std::clamp((now() - soft_start_begin_).seconds() / 2.0, 0.0, 1.0);
    double cmd_deg = std::clamp((1.0 - ramp_alpha) * init_deg_ + ramp_alpha * desired_deg, 105.0, 255.0);
    last_sent_deg_ = cmd_deg;

    std_msgs::msg::Float64 out_msg;
    out_msg.data = cmd_deg;
    target_pub_->publish(out_msg);

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 300,
      "ONNX目标: %5.1f° | 柔顺退让: %+5.1f° | 实测角: %5.1f° | 负载: %+5.1f%%",
      onnx_deg, compliance_offset_deg_, real_deg, load_signed_pct);
  }

  std::string model_path_;
  bool compliant_mode_{true};
  bool wave_target_{true};
  double motion_scale_{4.8};

  Ort::Env ort_env_;
  Ort::MemoryInfo mem_info_;
  std::unique_ptr<Ort::Session>(session_);
  std::array<float, 64> obs_{};
  std::array<float, 14> prev_action_{};

  bool has_feedback_{false};
  int hold_ticks_{0};
  double real_pos_rad_{M_PI};
  double real_vel_rad_s_{0.0};
  double real_effort_{0.0};
  double init_deg_{180.0};
  double last_sent_deg_{180.0};
  double compliance_offset_deg_{0.0};

  rclcpp::Time start_time_;
  rclcpp::Time last_fb_time_;
  rclcpp::Time soft_start_begin_;

  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr target_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr reset_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  bool self_test = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--self-test") self_test = true;
  }
  auto node = std::make_shared<PolicyHilNode>(self_test);
  if (!self_test) rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
