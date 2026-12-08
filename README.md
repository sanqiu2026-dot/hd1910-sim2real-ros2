# End-to-End Sim2Real & Compliant HRC Deployment for Bipedal Robot Actuators
**面向人机物理协同的关节真机系统辨识、柔顺强化学习与纯 C++17 ONNX 硬件在环部署全栈闭环**

本项目针对大减速比（1:320）总线舵机在 Sim2Real 迁移与人机接触中的**通信延迟震颤、刚性顶撞过载、Python 部署实时性不足**三大工程痛点，打通了从 **硬件台架辨识 → 域随机化柔顺 RL 训练 → ONNX 剥离导出 → 纯 C++17 微秒级硬件在环（HIL）导纳控制** 的完整工业落地流水线。

---

## 核心量化指标总览

### 1. 真机多激励系统辨识与跨轨迹盲测（Feetech HD-1910 @ 50Hz / 1Mbps）
通过 18 秒三阶段复合激励（900 帧满帧无丢包），将**纯总线通信延迟**与**固件梯形加减速饱和**解耦建模；仅使用小阶跃与 Chirp 扫频拟合，在未见轨迹上完成盲测：

| 辨识物理参数 / 评测集 | 实测辨识值 / 盲测误差 | 工程意义 |
| :--- | :--- | :--- |
| **纯总线通信延迟 (Bus Delay)** | **45.1 ms** | 揭示仿真零延迟假设失效根源，直接指导 RL 延迟队列设计 |
| **最大转速饱和 / 缓启动加速度** | **485.7 deg/s** / **4974 deg/s²** | 还原固件内部梯形速度规划上限 |
| **等效刚度 / 静摩擦损耗** | **kp = 9.16** (官方默认 13.37) / **0.031** | 修正开源 MJCF 模型过硬的理想化假设 |
| **跨轨迹盲测 RMSE（未见大阶跃 / 三角波）** | **0.52°** / **0.80°** | 严格防止参数过拟合，自动导出 `domain_randomization.yaml` |

![System Identification Report](assets/sysid_report.png)

---

### 2. 人机协同柔顺强化学习消融实验（1M Steps, N=30 同种子盲测）
在 OpenDuck Mini v2（14-DOF）模型中注入实测 `45.1 ms` 延迟队列与动力学随机化，对比传统刚性位置跟踪（Baseline）与**功率缓冲型柔顺策略（Ours）**：

| 评测指标 (30 Episodes 严格同推力/同延迟种子) | Baseline (僵硬跟踪) | Ours (功率缓冲柔顺) | 相对收益 |
| :--- | :---: | :---: | :--- |
| **10 秒连续抗推搡存活率 (%)** | 63.3% | **66.7%** | **+3.4%**（兼顾卸力与不倒） |
| **全程最大冲击力矩 (Nm)** | 2.313 Nm | **1.596 Nm** | **下降 31.0%**（压制在 1.8Nm 物理堵转极限内） |
| **过载触发率 (>0.9 Nm, %)** | 2.75% | **1.72%** | **下降 37.5%** |
| **关节均方根发热力矩 (Nm)** | 0.284 Nm | **0.271 Nm** | **下降 4.6%** |
| **头部目标随动平均误差 (deg)** | 10.00° | **10.39°** | 追踪精度基本无损 |

![Compliance Ablation Report](assets/ablation_report.png)

---

### 3. 纯 C++17 ONNX Runtime 实时推理与真机 HIL 安全指标
剥离 Conda 与 PyTorch 依赖，构建 `duck_servo_cpp`（底层 1Mbps 串口驱动）+ `duck_policy_hil_cpp`（策略推理与安全导纳监控）双节点架构：

* **模型体积与数值对齐**：`337.3 KB`（IR v8），PyTorch vs ONNX 随机状态最大绝对误差 **`4.77e-07`**（小于 `1e-6`）。
* **纯 C++17 单帧推理耗时**：**`0.0044 ms`（4.4 微秒）**，仅占 50Hz（20ms）控制周期预算的 **0.022%**。
* **大减速比力矩导纳柔顺**：设计速度补偿动态负载死区（`3.3% + 0.07·|ω|`），实现手指约 `5%` 轻推负载下 **`±60°` 大行程丝滑顺力退让**与松手阻尼回弹，全程零堵转断电。
* **四重工业级防炸机保护**：2.0 秒上电平滑缓启动（Soft-Start）、200ms 通信超时看门狗（Watchdog）、`NaN/Inf` 异常拦截、底层连续 0.4s 超 50% 负载硬件自动泄力。

---

## 仓库目录结构

```text
├── assets/                     # 真机辨识对齐曲线与 RL 消融实验对比图
├── sysid/                      # 多激励自动采数、延迟/梯形加减速解耦辨识与 YAML 导出
├── rl_compliance/              # 注入真机延迟的 14-DOF 柔顺 RL 环境、训练/消融与 ONNX 导出
└── ros2_ws/src/
    ├── duck_servo_cpp/         # 纯 C++ 1Mbps 飞特总线驱动节点 (50Hz 读写 + 堵转自动泄力)
    └── duck_policy_hil_cpp/    # 纯 C++17 ONNX Runtime 策略推理 + 力矩导纳柔顺与看门狗节点
```

## 快速复现指南

```bash
# 1. 真机物理参数辨识与导出
python sysid/identify_and_export.py

# 2. 柔顺策略消融评测与 ONNX 导出
python rl_compliance/benchmark_ablation.py
python rl_compliance/export_onnx.py

# 3. 编译并运行纯 C++17 ONNX 硬件在环节点 (ROS2 Jazzy)
cd ros2_ws && colcon build
source install/setup.bash
ros2 run duck_servo_cpp servo_node_cpp
ros2 run duck_policy_hil_cpp policy_hil_node
```
