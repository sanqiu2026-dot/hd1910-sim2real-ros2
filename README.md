# HD-1910 具身单关节全栈闭环：ROS2 C++ 驱动、MuJoCo Sim2Real 对齐与 AI 视觉随动

本项目基于 **Feetech HD-1910 串口总线舵机**，在 **Ubuntu 24.04 (WSL2) + ROS2 Jazzy + MuJoCo** 环境下，打通了从底层 C++ 实时硬件驱动、安全兜底保护、URDF/RViz2 虚实同步、MuJoCo 动力学系统辨识，到跨系统 AI 视觉追踪的完整工程闭环。

## 核心亮点与实测指标

- **高性能 C++ 底层驱动（手写协议）**：基于 Linux `termios` 手写飞特总线二进制通信协议与 8 字节突发读取（位置/速度/负载/电压/温度），在 WSL2 串口穿透环境下稳定跑通 **50.00 Hz** 闭环控制，周期抖动标准差仅 **0.15 ms**。
- **人机协同安全兜底机制**：内置软件角度限幅（`90° ~ 270°`）、过温/欠压监控及 **0.4 s 堵转过载（>50%）自动泄力保护**，支持通过 `/reset_safety` 话题在线恢复扭矩。
- **Sim2Real 动力学系统辨识**：针对 `120° → 240°` 阶跃响应采集真机 50Hz 轨迹，利用 Nelder-Mead 优化器联合辨识 MuJoCo 刚度（`kp=2.61`）、阻尼（`kv=0.17`）、力矩饱和与等效延迟（`188.0 ms`，含底层梯形加减速缓启动），将仿真-真机 RMSE 误差从 **38.62° 降至 1.67°（降幅 95.7%）**。
- **跨平台 AI 视觉随动闭环**：Windows 端运行 OpenCV 人脸检测并通过 TCP（端口 `15555`）实时回传归一化偏移量，Ubuntu ROS2 桥接节点滤波后驱动真机平滑追踪。

![Sim2Real Step Response Alignment](assets/sim2real_curve.png)

## 目录结构

```text
.
├── assets/
│   └── sim2real_curve.png        # Sim2Real 阶跃对齐曲线对比图
├── ros2_ws/src/
│   ├── duck_servo_cpp/           # C++ 50Hz 底层驱动与过载泄力节点 (ament_cmake)
│   └── duck_servo/               # Python 节点、URDF 3D模型、RViz2 Launch 与视觉桥接节点
├── mujoco_sim2real/
│   ├── servo_arm.xml             # 初始 MuJoCo MJCF 模型
│   ├── servo_arm_aligned.xml     # 系统辨识对齐后的 MJCF 模型
│   ├── record_real_step.py       # 真机 50Hz 阶跃响应采集脚本
│   ├── sim2real_align.py         # Nelder-Mead 参数辨识与曲线绘制脚本
│   └── sim2real_servo.py         # MuJoCo 与真机实时双向联动脚本
└── vision_client_win/
    └── face_track.py             # Windows 端摄像头人脸识别 TCP 客户端
```

## 快速启动

### 1. 编译并启动 C++ 50Hz 舵机节点
```bash
cd ros2_ws
colcon build --packages-select duck_servo_cpp duck_servo
source install/setup.bash
ros2 run duck_servo_cpp servo_node_cpp
```

### 2. 运行 Sim2Real 曲线辨识
```bash
cd mujoco_sim2real
python3 record_real_step.py
python3 sim2real_align.py
```

## 工程排障复盘 (Troubleshooting)

1. **WSL2 USB 串口挂载冲突**：宿主机安全软件过滤驱动占用 USB 设备，通过 `usbipd bind --force` 强制穿透解决。
2. **设备名与舵机 ID 定位**：CH343 芯片映射为 `/dev/ttyACM0`（非默认 `/dev/ttyUSB0`）；通过总线扫描脚本定位舵机实际 ID 为 `5`。
3. **欠压锁死保护**：仅靠 USB 供电会触发 `Input voltage error!` 导致舵机拒动，接入外部稳压 5V/2A 电源后恢复。
4. **跨系统通信与依赖兼容**：规避本地 `5005` 端口 HTTP 探测干扰（切换至 `15555`）；降级 `opencv-python<5` 修复旧版级联分类器接口移除问题。
