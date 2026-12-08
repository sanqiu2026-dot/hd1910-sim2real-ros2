# RK3566 端侧异构具身营养感知与柔顺交互系统 (v3.2)

基于 **Radxa ZERO 3W (RK3566 · 4GB RAM · 0.8 TOPS NPU)** + **IMX219 MIPI-CSI 相机** + **飞特 HD-1910 总线舵机**，实现纯离线、单板端到端视觉营养评估与 50Hz 物理柔顺交互闭环。

## 系统异构架构

```text
[Radxa ZERO 3W (RK3566 · 4GB RAM)]
 ├── CPU Core 0 (50Hz 物理绑核): C++17 + ONNX RL 柔顺小脑 + 飞特 HD-1910 1Mbps 串口 + <1ms 硬规则护栏
 ├── RK3566 NPU (0.8 TOPS):     IMX219 (/dev/video1 NV12) -> MobileNetV2 INT8 (2.45 MB, 5.31~5.91 ms/帧)
 └── CPU Cores 1-3 (后台异步):  Qwen2.5-0.5B-Q4_K_M (:8081, -np 1 -c 512, KV缓存命中 1.60~5.55 s)
```

## 三代架构实机演进对比

| 演进阶段 | 核心方案与运行硬件 | 视觉单帧耗时 | 系统实占内存 | 工程结论 |
| :--- | :--- | :--- | :--- | :--- |
| **v1.0 级联拆解** | FoodSeg103 + Depth 双 ONNX (CPU) | `10,512 ms` | `~1.5 GiB` | CPU 满载，链式误差放大 |
| **v2.0 端到端 VLM** | Qwen3.5-0.8B VLM (CPU) | `60,850 ms` | `1.2 GiB` | 卡顿 1 分钟，存在 `0g` 数值幻觉 |
| **v3.2 端侧异构 (最终)** | **C++17 绑核 + RK3566 NPU INT8 + Qwen2.5 异步** | **`5.31 ms`** *(11,400x)* | **`506 MiB`** *(Swap 0)* | **50Hz 零抖动、8ms 动作反馈、言行一致** |

## 视觉模型消融：v1.0 单任务 vs v2.0 多任务+物理能量约束

在训练阶段引入 Nutrition5k-FoodSeg103 **42 类食材多标签辅助头**与能量守恒约束 $\mathcal{L}_{\text{phys}} = \text{SmoothL1}(\hat{E}, 9\hat{F}+4\hat{C}+4\hat{P})$，导出时剥离辅助头实现零延迟部署。

| 模型版本 (同盘鸡肉沙拉 NPU 实测) | 重量 (g) | 热量 (kcal) | 脂肪 (g) | 碳水 (g) | 蛋白 (g) | 机器人动作判定 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **电子秤真值** | `444.0` | `425.4` | `11.0` | `18.5` | `61.9` | 均衡 -> `NOD 点头` |
| **v1.0 INT8 (单任务)** | `429.9` (-3.2%) | `600.6` (+41.2%) | `21.8` (+98%) | `25.3` | `74.0` | 误判超标 -> `SHAKE 摇头` |
| **v2.0 INT8 (MTL+物理约束)** | **`454.7` (+2.4%)** | **`419.4` (-1.4%)** | **`9.5` (-13.6%)** | **`17.6` (-4.9%)** | **`65.6` (+6.0%)** | **精准判定 -> `NOD 点头`** |

## 板端快速编译与运行

```bash
# 1. 启动本地语义大脑 (CPU 1-3 核, 8081 端口)
nohup taskset -c 1-3 ~/llama.cpp/build/bin/llama-server \
  -m ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -t 3 -np 1 -c 512 --port 8081 --host 127.0.0.1 > ~/llama_text.log 2>&1 &

# 2. 编译并启动真机闭环 (/dev/ttyACM0 飞特舵机 + /dev/video1 实拍)
g++ -O3 -std=c++17 duck_edge_brain_v3.cpp -o duck_edge_brain_v3 \
  -I"$ORT_INC" -L"$ORT_LIB" -lonnxruntime -Wl,-rpath,"$ORT_LIB" -lrknnrt -lpthread
./duck_edge_brain_v3 /dev/ttyACM0 /dev/video1
```
