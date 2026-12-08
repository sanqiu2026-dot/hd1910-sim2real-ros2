#include <onnxruntime_cxx_api.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static std::atomic<bool> g_running{true};
static void sig_handler(int) { g_running = false; }

static void pin_core(int core) {
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(core, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

extern "C" {
struct RknnInput { uint32_t index; void *buf; uint32_t size; uint8_t pass_through; int32_t type; int32_t fmt; };
struct RknnOutput { uint8_t want_float; uint8_t is_prealloc; uint32_t index; void *buf; uint32_t size; };
int rknn_init(uint64_t *ctx, void *model, uint32_t size, uint32_t flag, void *ext);
int rknn_inputs_set(uint64_t ctx, uint32_t n, RknnInput *in);
int rknn_run(uint64_t ctx, void *ext);
int rknn_outputs_get(uint64_t ctx, uint32_t n, RknnOutput *out, void *ext);
int rknn_outputs_release(uint64_t ctx, uint32_t n, RknnOutput *out);
int rknn_destroy(uint64_t ctx);
}

struct ServoFeedback { int position = 2048, speed = 0, temperature = 20; double load_pct = 0.0, voltage = 6.7; };
struct NutritionRes { float mass = 0, kcal = 0, fat = 0, carb = 0, prot = 0; double cap_ms = 0, npu_ms = 0; bool ok = false; };
struct SharedState {
  std::atomic<int> mode{0};        // 0=PATROL, 1=COMPLIANT, 2=SLEEP
  std::atomic<double> stiffness{0.7};
  std::atomic<int> gesture_req{0}; // 1=NOD(健康), 2=SHAKE(高热警告)
  std::atomic<bool> scan_busy{false};
} g_st;

class RknnNutrition {
public:
  bool init(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    size_t sz = static_cast<size_t>(f.tellg()); f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read(reinterpret_cast<char *>(buf.data()), sz);
    return rknn_init(&ctx_, buf.data(), static_cast<uint32_t>(sz), 0, nullptr) == 0;
  }
  ~RknnNutrition() { if (ctx_) rknn_destroy(ctx_); }

  NutritionRes infer_source(const std::string &src) {
    NutritionRes r;
    std::vector<uint8_t> rgb(224 * 224 * 3);
    auto tc0 = Clock::now();
    if (src.rfind("/dev/video", 0) == 0) {
      std::string cmd = "v4l2-ctl -d " + src +
        " --set-fmt-video=width=640,height=480,pixelformat=NV12"
        " --stream-mmap=3 --stream-skip=5 --stream-count=1 --stream-to=/tmp/cam.nv12 >/dev/null 2>&1";
      if (std::system(cmd.c_str()) != 0) return r;
      std::ifstream f("/tmp/cam.nv12", std::ios::binary | std::ios::ate);
      if (!f || f.tellg() != 640 * 480 * 3 / 2) return r;
      f.seekg(0);
      std::vector<uint8_t> nv12(640 * 480 * 3 / 2);
      f.read(reinterpret_cast<char *>(nv12.data()), nv12.size());
      const uint8_t *yp = nv12.data(), *uvp = nv12.data() + 640 * 480;
      for (int y = 0; y < 224; ++y) {
        int sy = y * 480 / 224;
        for (int x = 0; x < 224; ++x) {
          int sx = x * 640 / 224;
          int Y = yp[sy * 640 + sx];
          int U = uvp[(sy / 2) * 640 + (sx & ~1)] - 128;
          int V = uvp[(sy / 2) * 640 + (sx & ~1) + 1] - 128;
          size_t idx = (y * 224 + x) * 3;
          rgb[idx]     = uint8_t(std::clamp(Y + ((359 * V) >> 8), 0, 255));
          rgb[idx + 1] = uint8_t(std::clamp(Y - ((88 * U + 183 * V) >> 8), 0, 255));
          rgb[idx + 2] = uint8_t(std::clamp(Y + ((454 * U) >> 8), 0, 255));
        }
      }
      std::ofstream dbg("/tmp/last_scan_224.ppm", std::ios::binary);
      dbg << "P6\n224 224\n255\n"; dbg.write(reinterpret_cast<const char *>(rgb.data()), rgb.size());
    } else {
      std::ifstream f(src, std::ios::binary);
      std::string magic; int w = 0, h = 0, mv = 0;
      if (!(f >> magic >> w >> h >> mv) || magic != "P6" || w != 224 || h != 224) return r;
      f.get(); f.read(reinterpret_cast<char *>(rgb.data()), rgb.size());
    }
    r.cap_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();

    std::lock_guard<std::mutex> lk(mtx_);
    auto t0 = Clock::now();
    RknnInput in{0, rgb.data(), static_cast<uint32_t>(rgb.size()), 0, 3, 1};
    RknnOutput out{1, 0, 0, nullptr, 0};
    if (rknn_inputs_set(ctx_, 1, &in) == 0 && rknn_run(ctx_, nullptr) == 0 &&
        rknn_outputs_get(ctx_, 1, &out, nullptr) == 0) {
      const float *v = static_cast<const float *>(out.buf);
      r.mass = std::max(0.0f, v[0]) * 500.0f; r.kcal = std::max(0.0f, v[1]) * 500.0f;
      r.fat  = std::max(0.0f, v[2]) * 50.0f;  r.carb = std::max(0.0f, v[3]) * 100.0f;
      r.prot = std::max(0.0f, v[4]) * 100.0f;
      r.npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      r.ok = true;
      rknn_outputs_release(ctx_, 1, &out);
    }
    return r;
  }
private:
  uint64_t ctx_ = 0; std::mutex mtx_;
};
class FeetechDriver {
public:
  bool open_port(const std::string &port) {
    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_SYNC);
    if (fd_ < 0) return false;
    struct termios tty {};
    if (tcgetattr(fd_, &tty) != 0) return false;
    cfmakeraw(&tty); cfsetispeed(&tty, B1000000); cfsetospeed(&tty, B1000000);
    tty.c_cflag |= (CLOCAL | CREAD); tty.c_cflag &= ~CSIZE; tty.c_cflag |= CS8;
    tty.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS);
    return tcsetattr(fd_, TCSANOW, &tty) == 0;
  }
  void close_port() { if (fd_ >= 0) { ::close(fd_); fd_ = -1; } }
  bool set_torque(uint8_t id, bool en) {
    std::vector<uint8_t> p = {0xFF, 0xFF, id, 0x04, 0x03, 0x28, static_cast<uint8_t>(en ? 1 : 0)};
    p.push_back(csum(p)); tcflush(fd_, TCIFLUSH);
    return ::write(fd_, p.data(), p.size()) == static_cast<ssize_t>(p.size());
  }
  bool write_pos_ex(uint8_t id, uint16_t pos, uint16_t spd, uint8_t acc) {
    std::vector<uint8_t> p = {0xFF, 0xFF, id, 0x0A, 0x03, 0x29, acc,
      static_cast<uint8_t>(pos & 0xFF), static_cast<uint8_t>((pos >> 8) & 0xFF), 0, 0,
      static_cast<uint8_t>(spd & 0xFF), static_cast<uint8_t>((spd >> 8) & 0xFF)};
    p.push_back(csum(p)); tcflush(fd_, TCIFLUSH);
    return ::write(fd_, p.data(), p.size()) == static_cast<ssize_t>(p.size());
  }
  bool read_feedback(uint8_t id, ServoFeedback &fb) {
    std::vector<uint8_t> req = {0xFF, 0xFF, id, 0x04, 0x02, 0x38, 0x08};
    req.push_back(csum(req)); tcflush(fd_, TCIFLUSH);
    if (::write(fd_, req.data(), req.size()) != static_cast<ssize_t>(req.size())) return false;
    std::vector<uint8_t> resp; resp.reserve(14); uint8_t buf[32];
    auto ddl = Clock::now() + std::chrono::milliseconds(10);
    while (resp.size() < 14) {
      auto now = Clock::now(); if (now >= ddl) return false;
      auto us = std::chrono::duration_cast<std::chrono::microseconds>(ddl - now).count();
      fd_set fds; FD_ZERO(&fds); FD_SET(fd_, &fds);
      struct timeval tv{0, static_cast<long>(us)};
      if (select(fd_ + 1, &fds, nullptr, nullptr, &tv) <= 0) return false;
      ssize_t n = ::read(fd_, buf, std::min<size_t>(sizeof(buf), 14 - resp.size()));
      if (n > 0) resp.insert(resp.end(), buf, buf + n);
    }
    if (resp[0] != 0xFF || resp[1] != 0xFF || resp[2] != id) return false;
    if (resp.back() != csum(std::vector<uint8_t>(resp.begin(), resp.end() - 1))) return false;
    const uint8_t *d = &resp[5];
    fb.position = d[0] | (d[1] << 8);
    uint16_t rs = d[2] | (d[3] << 8); fb.speed = (rs & 0x8000) ? -int(rs & 0x7FFF) : int(rs & 0x7FFF);
    uint16_t rl = d[4] | (d[5] << 8); fb.load_pct = ((rl & 0x0400) ? -int(rl & 0x03FF) : int(rl & 0x03FF)) / 10.0;
    fb.voltage = d[6] / 10.0; fb.temperature = d[7];
    return true;
  }
private:
  int fd_ = -1;
  uint8_t csum(const std::vector<uint8_t> &p) {
    uint32_t s = 0; for (size_t i = 2; i < p.size(); ++i) s += p[i];
    return static_cast<uint8_t>(~s & 0xFF);
  }
};
static std::string extract_llm_content(const std::string &raw) {
  size_t p = raw.find("\"content\"");
  if (p == std::string::npos) return "(无响应)";
  size_t c = raw.find(':', p), q1 = raw.find('"', c);
  if (c == std::string::npos || q1 == std::string::npos) return "(解析失败)";
  std::string out;
  for (size_t i = q1 + 1; i < raw.size(); ++i) {
    if (raw[i] == '\\' && i + 1 < raw.size()) {
      char nx = raw[++i];
      out.push_back(nx == 'n' ? ' ' : nx);
    } else if (raw[i] == '"') break;
    else out.push_back(raw[i]);
  }
  return out;
}

static void run_nutrition_task(RknnNutrition *npu, std::string src, std::string reason) {
  pin_core(2);
  auto res = npu->infer_source(src);
  if (!res.ok) {
    std::cout << "\n>>> [视觉错误] 抓拍或读图失败: " << src << "\n";
    g_st.scan_busy = false; return;
  }

  bool high_cal = (res.kcal > 600.0f);
  g_st.gesture_req = high_cal ? 2 : 1;
  g_st.stiffness = high_cal ? 0.30 : 0.70;
  g_st.mode = high_cal ? 1 : 0;

  std::cout << "\n================ [IMX219实拍 + RK3566 NPU | 触发:" << reason << "] ================\n"
            << std::fixed << std::setprecision(1)
            << ">>> [取图:" << res.cap_ms << "ms | NPU:" << std::setprecision(2) << res.npu_ms << "ms] "
            << std::setprecision(1) << "重:" << res.mass << "g | 热:" << res.kcal
            << "kcal | 脂:" << res.fat << "g | 碳:" << res.carb << "g | 蛋:" << res.prot << "g\n"
            << ">>> [硬规则瞬时动作] " << (high_cal ? "高热量(>600) -> 摇头警告(SHAKE)" : "均衡(<=600) -> 点头认可(NOD)")
            << " | 刚度:" << std::setprecision(2) << g_st.stiffness.load() << "\n" << std::flush;

  auto t0 = Clock::now();
  std::ostringstream msg;
  msg << "餐食重" << int(res.mass) << "g,热量" << int(res.kcal) << "kcal,蛋白" << int(res.prot)
      << "g,脂肪" << int(res.fat) << "g。结论:" << (high_cal ? "热量偏高" : "热量适中")
      << "。请顺着该结论用15字以内给一句中文提醒：";
  std::string cmd = "curl -s --max-time 20 -X POST http://127.0.0.1:8081/v1/chat/completions "
                    "-H \"Content-Type: application/json\" -d '{\"cache_prompt\":true,"
                    "\"temperature\":0.2,\"max_tokens\":28,\"messages\":[{\"role\":\"user\",\"content\":\"" +
                    msg.str() + "\"}]}'";
  FILE *fp = popen(cmd.c_str(), "r");
  std::string raw; char buf[512];
  if (fp) { while (fgets(buf, sizeof(buf), fp)) raw += buf; pclose(fp); }
  double llm_s = std::chrono::duration<double>(Clock::now() - t0).count();
  if (g_running) {
    std::cout << ">>> [Qwen2.5 异步点评 | " << std::fixed << std::setprecision(2) << llm_s
              << "s] " << extract_llm_content(raw) << "\n"
              << "======================================================================\n" << std::flush;
  }
  g_st.scan_busy = false;
}

static bool enter_pressed() {
  fd_set fds; FD_ZERO(&fds); FD_SET(STDIN_FILENO, &fds);
  struct timeval tv{0, 0};
  if (select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv) > 0) {
    char b[64]; return ::read(STDIN_FILENO, b, sizeof(b)) > 0;
  }
  return false;
}
int main(int argc, char **argv) {
  std::signal(SIGINT, sig_handler); std::signal(SIGTERM, sig_handler);
  pin_core(0);

  std::string port = (argc > 1) ? argv[1] : "/dev/ttyACM0";
  std::string src  = (argc > 2) ? argv[2] : "/dev/video1";
  std::string home = std::getenv("HOME");
  std::string rl_onnx = home + "/hd1910-sim2real-ros2/rl_compliance/duck_policy_compliant.onnx";
  std::string rknn_path = home + "/duck_edge/nutrition_ai/nutrition_rk3566.rknn";

  RknnNutrition npu;
  if (!npu.init(rknn_path)) { std::cerr << "[错误] RKNN 初始化失败\n"; return 1; }

  Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "duck_edge_v3");
  Ort::SessionOptions opts; opts.SetIntraOpNumThreads(1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  Ort::Session session(ort_env, rl_onnx.c_str(), opts);
  auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<float, 64> obs{}; std::array<float, 14> prev_act{}; obs[2] = -1.0f;

  auto run_onnx = [&]() {
    std::array<int64_t, 2> shape{1, 64};
    auto in_t = Ort::Value::CreateTensor<float>(mem_info, obs.data(), obs.size(), shape.data(), shape.size());
    const char *in_n[] = {"obs"}, *out_n[] = {"action"};
    auto out_t = session.Run(Ort::RunOptions{nullptr}, in_n, &in_t, 1, out_n, 1);
    std::array<float, 14> act{}; std::memcpy(act.data(), out_t[0].GetTensorData<float>(), sizeof(float) * 14);
    return act;
  };

  FeetechDriver drv;
  if (!drv.open_port(port)) { std::cerr << "[错误] 无法打开串口 " << port << "\n"; return 1; }
  constexpr uint8_t SERVO_ID = 5; constexpr double MOTION_SCALE = 4.8;
  drv.set_torque(SERVO_ID, true);
  ServoFeedback fb{}; double init_deg = 180.0;
  if (drv.read_feedback(SERVO_ID, fb)) init_deg = fb.position * 360.0 / 4096.0;

  std::cout << "[具身营养系统 v3.2 启动] 相机:" << src << " | Core0: 50Hz ONNX | NPU: RK3566 | LLM: :8081\n"
            << "初始角=" << std::fixed << std::setprecision(1) << init_deg
            << "° | 触发: 3秒自动首拍 / 轻碰舵机(负载>=14%) / 按[回车] | Ctrl+C 退出\n";

  double comp_off = 0.0; int hold_ticks = 0, sleep_ok = 0, active_g = 0, g_ticks = 0, blend_ticks = 0, frame = 0; double last_g_deg = 180.0;
  bool torque_on = true, auto_done = false;
  auto t_start = Clock::now(), last_scan = Clock::now() - std::chrono::seconds(10), next_tick = Clock::now();

  while (g_running) {
    next_tick += std::chrono::milliseconds(20);
    double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
    if (!drv.read_feedback(SERVO_ID, fb)) { std::this_thread::sleep_until(next_tick); continue; }

    double real_deg = fb.position * 360.0 / 4096.0, real_rad = real_deg * M_PI / 180.0;
    double vel_rad = fb.speed * (2.0 * M_PI / 4096.0), vel_deg = std::abs(vel_rad * 180.0 / M_PI);
    double load_s = fb.load_pct, load_a = std::abs(load_s);

    if ((elapsed > 2.2 && load_a >= 38.0) || fb.temperature > 60) {
      if (g_st.mode.load() != 2) std::cout << "\n>>> [安全护栏] 过载/过温触发立即泄力保护!\n";
      g_st.mode = 2;
    }
    if (g_st.mode.load() == 2) {
      if (torque_on) { drv.set_torque(SERVO_ID, false); torque_on = false; }
      if (load_a < 5.0 && ++sleep_ok >= 150) {
        drv.set_torque(SERVO_ID, true); torque_on = true; comp_off = 0; g_st.mode = 0; sleep_ok = 0;
        std::cout << "\n>>> [自主恢复] 危险解除，重新上电回巡航!\n";
      } else if (load_a >= 5.0) sleep_ok = 0;
      std::this_thread::sleep_until(next_tick); continue;
    } else if (!torque_on) { drv.set_torque(SERVO_ID, true); torque_on = true; }

    double since_scan = std::chrono::duration<double>(Clock::now() - last_scan).count();
    std::string trig;
    if (!g_st.scan_busy.load()) {
      if (!auto_done && elapsed >= 3.0) { auto_done = true; trig = "开机实拍"; }
      else if (enter_pressed()) trig = "手动回车";
      else if (elapsed > 3.5 && load_a >= 14.0 && since_scan >= 6.0 && g_ticks == 0) trig = "触碰唤醒";
      if (!trig.empty()) {
        g_st.scan_busy = true; last_scan = Clock::now();
        std::thread(run_nutrition_task, &npu, src, trig).detach();
      }
    }

    int req = g_st.gesture_req.exchange(0);
    if (req > 0) { active_g = req; g_ticks = (req == 2) ? 100 : 60; }

    double cur_stiff = g_st.stiffness.load();
    obs.fill(0.0f); obs[2] = -1.0f; constexpr int HIL = 7;
    obs[6 + HIL] = float(((real_rad - M_PI) - (comp_off * M_PI / 180.0)) / MOTION_SCALE);
    obs[20 + HIL] = float((vel_rad / MOTION_SCALE) * 0.1);
    for (int i = 0; i < 14; ++i) obs[34 + i] = prev_act[i];
    obs[48 + HIL] = std::clamp(float((load_s / 100.0) * 0.9), -2.0f, 2.0f);
    obs[62] = float(0.42 * std::sin(2.0 * M_PI * 0.16 * elapsed));
    auto act = run_onnx(); prev_act = act;
    double base_deg = 180.0 + (double(std::clamp(act[HIL], -1.0f, 1.0f)) * 0.50 * MOTION_SCALE) * (180.0 / M_PI);

    if (g_ticks > 0 || blend_ticks > 0) {
      double ph = (active_g == 2) ? (100 - g_ticks) / 100.0 : (60 - g_ticks) / 60.0;
      double g_off = (active_g == 2) ? (26.0 * std::sin(4.0 * M_PI * ph)) : (16.0 * std::sin(M_PI * ph));
      base_deg = 180.0 + g_off;
      last_g_deg = base_deg;
      if (--g_ticks == 0) { active_g = 0; blend_ticks = 30; }
    } else if (blend_ticks > 0) {
      double a = (30 - blend_ticks) / 30.0;
      base_deg = (1.0 - a) * last_g_deg + a * base_deg;
      --blend_ticks;
    }

    double dz = 10.5 + 0.08 * vel_deg, yg = 1.35 - 0.85 * cur_stiff;
    if (g_ticks > 0 || blend_ticks > 0) {
      comp_off *= 0.8; // 主动点头/摇头期间屏蔽柔顺自激
    } else if (elapsed > 2.2 && load_a > dz) {
      hold_ticks = 15;
      double step = std::clamp((load_s > 0 ? 1.0 : -1.0) * yg * (load_a - dz), -4.5, 4.5);
      comp_off = std::clamp(comp_off + step, -60.0, 60.0);
    } else if (hold_ticks > 0) hold_ticks--;
    else {
      comp_off += std::clamp(-(0.05 + 0.08 * cur_stiff) * comp_off, -1.0, 1.0);
      if (std::abs(comp_off) < 0.15) comp_off = 0.0;
    }

    double ramp = std::clamp(elapsed / 2.0, 0.0, 1.0);
    double cmd_deg = std::clamp((1.0 - ramp) * init_deg + ramp * (base_deg + comp_off), 105.0, 255.0);
    drv.write_pos_ex(SERVO_ID, uint16_t(cmd_deg / 360.0 * 4095.0), 2200, 50);

    if (++frame % 25 == 0) {
      const char *st = (active_g == 2) ? "SHAKE摇头" : (active_g == 1 ? "NOD点头" : (g_st.mode == 1 ? "COMPLIANT" : "PATROL"));
      std::cout << "[" << std::setw(9) << st << " 刚度:" << std::setprecision(2) << cur_stiff
                << "] 目标:" << std::setprecision(1) << std::setw(5) << base_deg
                << "° | 退让:" << std::showpos << std::setw(5) << comp_off << std::noshowpos
                << "° | 实测:" << std::setw(5) << real_deg << "° | 负载:" << std::showpos << std::setw(5) << load_s << std::noshowpos << "%\n";
    }
    std::this_thread::sleep_until(next_tick);
  }
  drv.close_port();
  std::cout << "\n具身营养系统 v3.2 已安全退出。\n";
  return 0;
}
