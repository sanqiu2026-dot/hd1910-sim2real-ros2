import time
import math
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("servo_arm.xml")
data = mujoco.MjData(model)

print("MuJoCo 物理仿真已启动！关闭窗口即可退出。")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.0, 0.0, 0.15]
    viewer.cam.distance = 0.45
    viewer.cam.elevation = -20
    viewer.cam.azimuth = 135

    start_time = time.time()
    last_print = 0.0

    while viewer.is_running():
        step_start = time.time()
        elapsed = step_start - start_time

        # 每 2 秒切换一次目标角度（+60° <-> -60°）
        target_deg = 60.0 if int(elapsed / 2.0) % 2 == 0 else -60.0
        data.ctrl[0] = math.radians(target_deg)

        # 推进物理引擎计算并刷新画面
        mujoco.mj_step(model, data)
        viewer.sync()

        # 每 0.5 秒打印一次仿真关节状态
        if step_start - last_print > 0.5:
            cur_deg = math.degrees(data.qpos[0])
            cur_vel = math.degrees(data.qvel[0])
            torque = data.actuator_force[0]
            print(f"目标: {target_deg:+6.1f}° | 当前: {cur_deg:+6.1f}° | 速度: {cur_vel:+7.1f}°/s | 力矩: {torque:+.4f} N·m")
            last_print = step_start

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
