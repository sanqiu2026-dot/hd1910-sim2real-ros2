import sys
import time
import math
import mujoco
import mujoco.viewer

# 引入飞特官方 SDK
sys.path.insert(0, '/home/asus/FTServo_Python')
from scservo_sdk import PortHandler, COMM_SUCCESS
from scservo_sdk.sms_sts import sms_sts as SmsStsPacketHandler

# 1. 连接桌上的真实 1910 舵机 (ID=5)
portHandler = PortHandler('/dev/ttyACM0')
packetHandler = SmsStsPacketHandler(portHandler)
if not portHandler.openPort() or not portHandler.setBaudRate(1000000):
    print("串口 /dev/ttyACM0 打开失败！请先确认之前的 ROS2 节点已按 Ctrl+C 关闭。")
    sys.exit(1)

# 2. 加载 MuJoCo 物理模型
model = mujoco.MjModel.from_xml_path("servo_arm.xml")
data = mujoco.MjData(model)

print("Sim2Real 联动已启动！桌上的 5 号舵机现在会跟着 MuJoCo 仿真实时转动。")

try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.15]
        viewer.cam.distance = 0.45
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 135

        start_time = time.time()
        last_send = 0.0

        while viewer.is_running():
            step_start = time.time()
            elapsed = step_start - start_time

            # 仿真目标角度：每 2 秒在 +60° 和 -60° 之间切换
            target_deg = 60.0 if int(elapsed / 2.0) % 2 == 0 else -60.0
            data.ctrl[0] = math.radians(target_deg)

            mujoco.mj_step(model, data)
            viewer.sync()

            # 每 0.05 秒（20Hz）把仿真当前的真实物理角度同步发给真舵机
            if step_start - last_send >= 0.05:
                sim_deg = math.degrees(data.qpos[0])
                # 仿真 0° 对应真机 180° 中位，并做 [90°, 270°] 安全限幅
                real_deg = max(90.0, min(270.0, 180.0 + sim_deg))
                real_pos = int(real_deg / 360.0 * 4095)

                packetHandler.WritePosEx(5, real_pos, 60, 50)
                print(f"仿真角度: {sim_deg:+6.1f}°  --->  真机目标: {real_deg:5.1f}° (刻度: {real_pos})")
                last_send = step_start

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
finally:
    portHandler.closePort()
    print("串口已安全关闭。")
