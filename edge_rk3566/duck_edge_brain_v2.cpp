#include <onnxruntime_cxx_api.h>

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <sys/select.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static std::atomic<bool> g_running{true};
static void sig_handler(int) { g_running = false; }

struct ServoFeedback {
  int position = 2048;
  int speed = 0;
  double load_pct = 0.0;
  double voltage = 6.7;
  int temperature = 20;
};

struct SharedDecision {
  std::atomic<int> mode{0};           // 0=PATROL, 1=COMPLIANT, 2=SLEEP
  std::atomic<double> stiffness{0.6}; // 0.1(极软) ~ 1.0(偏硬)
  std::atomic<bool> llm_busy{false};
};
static SharedDecision g_dec;

class FeetechDriver {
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
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
  }

  bool set_torque(uint8_t id, bool enable) {
    std::vector<uint8_t> pkt = {0xFF, 0xFF, id, 0x04, 0x03, 0x28, static_cast<uint8_t>(enable ? 1 : 0)};
    pkt.push_back(checksum(pkt));
    tcflush(fd_, TCIFLUSH);
    return ::write(fd_, pkt.data(), pkt.size()) == static_cast<ssize_t>(pkt.size());
  }

  bool write_pos_ex(uint8_t id, uint16_t pos, uint16_t speed, uint8_t acc) {
    std::vector<uint8_t> pkt = {
      0xFF, 0xFF, id, 0x0A, 0x03, 0x29, acc,
      static_cast<uint8_t>(pos & 0xFF), static_cast<uint8_t>((pos >> 8) & 0xFF),
      0x00, 0x00,
      static_cast<uint8_t>(speed & 0xFF), static_cast<uint8_t>((speed >> 8) & 0xFF)
    };
    pkt.push_back(checksum(pkt));
    tcflush(fd_, TCIFLUSH);
    return ::write(fd_, pkt.data(), pkt.size()) == static_cast<ssize_t>(pkt.size());
  }

  bool read_feedback(uint8_t id, ServoFeedback &fb) {
    std::vector<uint8_t> req = {0xFF, 0xFF, id, 0x04, 0x02, 0x38, 0x08};
    req.push_back(checksum(req));
    tcflush(fd_, TCIFLUSH);
    if (::write(fd_, req.data(), req.size()) != static_cast<ssize_t>(req.size())) return false;

    std::vector<uint8_t> resp;
    resp.reserve(14);
    uint8_t buf[32];
    auto deadline = Clock::now() + std::chrono::milliseconds(10);

    while (resp.size() < 14) {
      auto now = Clock::now();
      if (now >= deadline) return false;
      auto rem_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();
      fd_set fds;
      FD_ZERO(&fds);
      FD_SET(fd_, &fds);
      struct timeval tv {0, static_cast<long>(rem_us)};
      if (select(fd_ + 1, &fds, nullptr, nullptr, &tv) <= 0) return false;
      ssize_t n = ::read(fd_, buf, std::min<size_t>(sizeof(buf), 14 - resp.size()));
      if (n > 0) resp.insert(resp.end(), buf, buf + n);
    }

    if (resp[0] != 0xFF || resp[1] != 0xFF || resp[2] != id) return false;
    if (resp.back() != checksum(std::vector<uint8_t>(resp.begin(), resp.end() - 1))) return false;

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
  uint8_t checksum(const std::vector<uint8_t> &pkt) {
    uint32_t s = 0;
    for (size_t i = 2; i < pkt.size(); ++i) s += pkt[i];
    return static_cast<uint8_t>(~s & 0xFF);
  }
};

static std::string unescape_quotes(const std::string &s) {
  std::string r;
  r.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '"') {
      r.push_back('"');
      ++i;
    } else if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') {
      r.push_back(' ');
      ++i;
    } else {
      r.push_back(s[i]);
    }
  }
  return r;
}

void query_local_llm(double peak_load, int temp, double volt) {
  auto t0 = Clock::now();
  std::ostringstream prompt;
  prompt << "负载" << std::fixed << std::setprecision(1) << peak_load
         << "%,温度" << temp << "C,电压" << volt << "V。请决策";

  // 极简系统提示词 + cache_prompt 复用 KV 缓存，将 RK3566 响应压缩到 3~5 秒
  std::ostringstream payload;
  payload << "{\"cache_prompt\":true,\"temperature\":0.1,\"max_tokens\":55,\"messages\":["
          << "{\"role\":\"system\",\"content\":\"你是机器人大脑,严格按示例只输出一行JSON。负载<13为PATROL,13到35为COMPLIANT,>35或温度>60为SLEEP。\\n例1 负载8%,温度20C -> {\\\"mode\\\":\\\"PATROL\\\",\\\"stiffness\\\":0.7,\\\"reason\\\":\\\"空载正常巡航\\\"}\\n例2 负载20%,温度22C -> {\\\"mode\\\":\\\"COMPLIANT\\\",\\\"stiffness\\\":0.3,\\\"reason\\\":\\\"检测到外力柔顺退让\\\"}\\n例3 负载42%,温度25C -> {\\\"mode\\\":\\\"SLEEP\\\",\\\"stiffness\\\":0.1,\\\"reason\\\":\\\"严重过载泄力保护\\\"}\"},"
          << "{\"role\":\"user\",\"content\":\"" << prompt.str() << "\"}"
          << "]}";

  std::string cmd = "curl -s --max-time 25 -X POST http://127.0.0.1:8080/v1/chat/completions "
                    "-H \"Content-Type: application/json\" -d '" + payload.str() + "'";

  FILE *pipe = popen(cmd.c_str(), "r");
  if (!pipe) { g_dec.llm_busy = false; return; }
  std::string raw;
  char buf[512];
  while (fgets(buf, sizeof(buf), pipe)) raw += buf;
  pclose(pipe);

  double latency_s = std::chrono::duration<double>(Clock::now() - t0).count();
  if (!g_running) { g_dec.llm_busy = false; return; }

  if (raw.empty()) {
    std::cout << "\n>>> [Qwen2.5-0.5B] 响应超时 (" << std::fixed << std::setprecision(1) << latency_s << "s)\n";
    g_dec.llm_busy = false;
    return;
  }

  size_t cpos = raw.find("\"content\"");
  std::string content = (cpos != std::string::npos) ? unescape_quotes(raw.substr(cpos)) : unescape_quotes(raw);

  int new_mode = g_dec.mode.load();
  size_t mpos = content.find("\"mode\"");
  if (mpos != std::string::npos) {
    std::string mwin = content.substr(mpos, 32);
    if (mwin.find("\"SLEEP\"") != std::string::npos) new_mode = 2;
    else if (mwin.find("\"COMPLIANT\"") != std::string::npos) new_mode = 1;
    else if (mwin.find("\"PATROL\"") != std::string::npos) new_mode = 0;
  }

  double new_stiff = g_dec.stiffness.load();
  size_t spos = content.find("\"stiffness\"");
  if (spos != std::string::npos) {
    size_t num_start = content.find_first_of("0123456789", spos);
    if (num_start != std::string::npos && num_start - spos < 25) {
      double val = std::atof(content.c_str() + num_start);
      if (val >= 0.05 && val <= 1.0) new_stiff = val;
    }
  }

  std::string reason = "(解析失败)";
  size_t rpos = content.find("\"reason\"");
  if (rpos != std::string::npos) {
    size_t colon = content.find(':', rpos);
    size_t q1 = (colon != std::string::npos) ? content.find('"', colon) : std::string::npos;
    size_t q2 = (q1 != std::string::npos) ? content.find('"', q1 + 1) : std::string::npos;
    if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
      reason = content.substr(q1 + 1, std::min<size_t>(q2 - q1 - 1, 90));
    }
  }

  // 底层确定性安全护栏：防止 0.5B 小模型幻觉误休眠
  bool guard_blocked = false;
  if (new_mode == 2 && peak_load < 30.0 && temp <= 60) {
    new_mode = (peak_load >= 13.0) ? 1 : 0;
    guard_blocked = true;
  }

  g_dec.mode = new_mode;
  g_dec.stiffness = new_stiff;
  const char *m_str = (new_mode == 2) ? "SLEEP" : (new_mode == 1 ? "COMPLIANT" : "PATROL");
  std::cout << "\n>>> [Qwen2.5-0.5B 决策 | 耗时:" << std::fixed << std::setprecision(1) << latency_s
            << "s] 峰值负载:" << peak_load << "% -> 模式:" << m_str
            << " | 刚度:" << std::setprecision(2) << new_stiff
            << (guard_blocked ? " [护栏拦截误休眠]" : "")
            << "\n    [大脑理由] " << reason << "\n";
  g_dec.llm_busy = false;
}

int main(int argc, char **argv) {
  std::signal(SIGINT, sig_handler);
  std::signal(SIGTERM, sig_handler);
  std::string port = (argc > 1) ? argv[1] : "/dev/ttyACM0";
  std::string model_path = std::string(std::getenv("HOME")) +
                           "/hd1910-sim2real-ros2/rl_compliance/duck_policy_compliant.onnx";

  Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "duck_edge_v2");
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  Ort::Session session(ort_env, model_path.c_str(), opts);
  auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  std::array<float, 64> obs{};
  std::array<float, 14> prev_act{};
  obs[2] = -1.0f;

  auto run_onnx = [&]() -> std::array<float, 14> {
    std::array<int64_t, 2> shape{1, 64};
    auto in_t = Ort::Value::CreateTensor<float>(mem_info, obs.data(), obs.size(), shape.data(), shape.size());
    const char *in_n[] = {"obs"};
    const char *out_n[] = {"action"};
    auto out_t = session.Run(Ort::RunOptions{nullptr}, in_n, &in_t, 1, out_n, 1);
    std::array<float, 14> act{};
    std::memcpy(act.data(), out_t[0].GetTensorData<float>(), sizeof(float) * 14);
    return act;
  };

  FeetechDriver drv;
  if (!drv.open_port(port)) {
    std::cerr << "[错误] 无法打开串口 " << port << "\n";
    return 1;
  }

  constexpr uint8_t SERVO_ID = 5;
  constexpr double MOTION_SCALE = 4.8;
  drv.set_torque(SERVO_ID, true);

  ServoFeedback fb{};
  double init_deg = 180.0;
  if (drv.read_feedback(SERVO_ID, fb)) init_deg = fb.position * 360.0 / 4096.0;

  std::cout << "[双脑系统启动 v2.2] 50Hz C++ ONNX 小脑 + 本地 Qwen2.5-0.5B 大脑 | 初始角="
            << std::fixed << std::setprecision(1) << init_deg << "° (Ctrl+C 退出)\n";

  double compliance_offset = 0.0;
  double window_peak_load = 0.0;
  int hold_ticks = 0;
  int sleep_clear_ticks = 0;
  bool torque_on = true;

  auto t_start = Clock::now();
  auto last_llm_time = Clock::now();
  auto next_tick = Clock::now();
  int frame = 0;

  while (g_running) {
    next_tick += std::chrono::milliseconds(20);
    double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();

    if (!drv.read_feedback(SERVO_ID, fb)) {
      std::this_thread::sleep_until(next_tick);
      continue;
    }

    double real_deg = fb.position * 360.0 / 4096.0;
    double real_rad = real_deg * M_PI / 180.0;
    double real_vel_rad_s = fb.speed * (2.0 * M_PI / 4096.0);
    double real_vel_deg_s = std::abs(real_vel_rad_s * 180.0 / M_PI);
    double load_signed = fb.load_pct;
    double load_abs = std::abs(load_signed);

    if (elapsed > 2.2) {
      window_peak_load = std::max(window_peak_load, load_abs);
    }

    int cur_mode = g_dec.mode.load();
    double cur_stiff = g_dec.stiffness.load();

    if (cur_mode == 2) {
      if (torque_on) {
        drv.set_torque(SERVO_ID, false);
        torque_on = false;
      }
      if (load_abs < 5.0) {
        if (++sleep_clear_ticks >= 150) {
          drv.set_torque(SERVO_ID, true);
          torque_on = true;
          compliance_offset = 0.0;
          g_dec.mode = 0;
          sleep_clear_ticks = 0;
          std::cout << "\n>>> [自主恢复] 危险解除，重新上电回到 PATROL 模式！\n";
        }
      } else {
        sleep_clear_ticks = 0;
      }
      std::this_thread::sleep_until(next_tick);
      continue;
    } else if (!torque_on) {
      drv.set_torque(SERVO_ID, true);
      torque_on = true;
    }

    float target_yaw = static_cast<float>(0.42 * std::sin(2.0 * M_PI * 0.16 * elapsed));
    double sim_equiv_rad = ((real_rad - M_PI) - (compliance_offset * M_PI / 180.0)) / MOTION_SCALE;

    obs.fill(0.0f);
    obs[2] = -1.0f;
    constexpr int HIL_IDX = 7;
    obs[6 + HIL_IDX] = static_cast<float>(sim_equiv_rad);
    obs[20 + HIL_IDX] = static_cast<float>((real_vel_rad_s / MOTION_SCALE) * 0.1);
    for (int i = 0; i < 14; ++i) obs[34 + i] = prev_act[i];
    obs[48 + HIL_IDX] = std::clamp(static_cast<float>((load_signed / 100.0) * 1.8 / 2.0), -2.0f, 2.0f);
    obs[62] = target_yaw;

    auto act = run_onnx();
    prev_act = act;
    double onnx_deg = 180.0 + (static_cast<double>(std::clamp(act[HIL_IDX], -1.0f, 1.0f)) * 0.50 * MOTION_SCALE) * (180.0 / M_PI);

    // 适配 6.7V 供电，清零空载惯性微漂
    double deadzone = 10.5 + 0.08 * real_vel_deg_s;
    double yield_gain = 1.35 - 0.85 * cur_stiff;
    if (elapsed > 2.2 && load_abs > deadzone) {
      hold_ticks = 15;
      double dir = (load_signed > 0.0) ? 1.0 : -1.0;
      double step_y = std::clamp(dir * yield_gain * (load_abs - deadzone), -4.5, 4.5);
      compliance_offset = std::clamp(compliance_offset + step_y, -60.0, 60.0);
    } else if (hold_ticks > 0) {
      hold_ticks--;
    } else {
      double back_rate = 0.05 + 0.08 * cur_stiff;
      compliance_offset += std::clamp(-back_rate * compliance_offset, -1.0, 1.0);
      if (std::abs(compliance_offset) < 0.15) compliance_offset = 0.0;
    }

    double since_llm = std::chrono::duration<double>(Clock::now() - last_llm_time).count();
    bool trigger = (elapsed > 2.5) && !g_dec.llm_busy.load() &&
                   ((window_peak_load >= 13.0 && since_llm >= 3.0) || since_llm >= 6.0);
    if (trigger) {
      g_dec.llm_busy = true;
      last_llm_time = Clock::now();
      double peak_snap = window_peak_load;
      window_peak_load = 0.0;
      std::thread(query_local_llm, peak_snap, fb.temperature, fb.voltage).detach();
    }

    double ramp = std::clamp(elapsed / 2.0, 0.0, 1.0);
    double cmd_deg = std::clamp((1.0 - ramp) * init_deg + ramp * (onnx_deg + compliance_offset), 105.0, 255.0);
    drv.write_pos_ex(SERVO_ID, static_cast<uint16_t>(cmd_deg / 360.0 * 4095.0), 2200, 50);

    if (++frame % 20 == 0) {
      const char *m_str = (cur_mode == 1) ? "COMPLIANT" : "PATROL";
      std::cout << "[大脑:" << std::setw(9) << m_str << " 刚度:" << std::setprecision(2) << cur_stiff
                << "] 目标:" << std::setprecision(1) << std::setw(5) << onnx_deg
                << "° | 退让:" << std::showpos << std::setw(5) << compliance_offset << std::noshowpos
                << "° | 实测:" << std::setw(5) << real_deg
                << "° | 负载:" << std::showpos << std::setw(5) << load_signed << std::noshowpos << "%\n";
    }

    std::this_thread::sleep_until(next_tick);
  }

  drv.close_port();
  std::cout << "\n双脑系统已安全退出。\n";
  return 0;
}
