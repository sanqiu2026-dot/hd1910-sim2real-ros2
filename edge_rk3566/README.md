# Radxa ZERO 3W (RK3566) 离线双脑边缘控制终端

脱离 PC 与 ROS2 中间件，在 ARM64 单板机（4GB RAM）上实现异步双脑闭环：
- **实时小脑（50Hz）**：C++17 + ONNX Runtime（单帧推理 `0.12 ms`），1Mbps 串口直驱飞特 HD-1910 舵机，带速度补偿动态死区导纳柔顺与确定性安全护栏。
- **语义大脑（异步）**：本地 `llama.cpp` 运行 `Qwen2.5-0.5B-Instruct (Q4_K_M)`（KV Cache 命中后约 `6s` 响应），基于负载/温度/电压动态下发 `PATROL / COMPLIANT / SLEEP` 模式与柔顺刚度。

## 编译与运行

```bash
# 1. 后台常驻本地大模型服务（保留 2 核给 50Hz 实时控制）
nohup ~/llama.cpp/build/bin/llama-server \
  -m ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -t 2 -c 1024 --port 8080 --host 127.0.0.1 > ~/llama_server.log 2>&1 &

# 2. 编译并启动 C++17 双脑节点
g++ -O3 -std=c++17 duck_edge_brain_v2.cpp \
  -I$HOME/onnxruntime/include \
  -L$HOME/onnxruntime/lib -lonnxruntime \
  -Wl,-rpath,$HOME/onnxruntime/lib \
  -lpthread -o duck_edge_brain_v2

./duck_edge_brain_v2 /dev/ttyACM0
```
