import csv
import math
import numpy as np
import mujoco
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# 1. 读取真机阶跃数据
t_real, y_real = [], []
with open('real_step.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        t_real.append(float(row['time_s']))
        y_real.append(float(row['angle_deg']))

t_real = np.array(t_real)
y_real = np.array(y_real)
start_deg = float(np.mean(y_real[:3]))
target_deg = 240.0

# 粗估真机通信+启动死区延迟（首次偏离起点超过 1.0° 的时刻）
moved_idx = np.where(np.abs(y_real - start_deg) > 1.0)[0]
est_delay = float(t_real[moved_idx[0]]) if len(moved_idx) > 0 else 0.02
print(f"真机起点: {start_deg:.1f}° | 实测启动延迟约: {est_delay * 1000:.1f} ms")

# 2. 定义 MuJoCo 阶跃仿真函数（无重力平面等效，对齐关节内部伺服特性）
model = mujoco.MjModel.from_xml_path('servo_arm.xml')
model.opt.gravity[:] = [0.0, 0.0, 0.0]  # 水平空载测试，聚焦电机本身动力学
data = mujoco.MjData(model)


def run_sim(params):
    kp, kv, damping, fmax, delay_s = params
    if kp <= 0.05 or kv < 0.0 or damping <= 0.001 or fmax <= 0.01 or delay_s < 0.0 or delay_s > 0.3:
        return np.full_like(y_real, 1e6)

    # 动态写入物理参数（无需反复读写 XML）
    model.actuator_gainprm[0, 0] = kp
    model.actuator_biasprm[0, 1] = -kp
    model.actuator_biasprm[0, 2] = -kv
    model.dof_damping[0] = damping
    model.actuator_forcelimited[0] = 1
    model.actuator_forcerange[0] = [-fmax, fmax]

    mujoco.mj_resetData(model, data)
    # 仿真 0° 对应真机 180° 中位
    q0_rad = math.radians(start_deg - 180.0)
    q_target_rad = math.radians(target_deg - 180.0)
    data.qpos[0] = q0_rad
    data.qvel[0] = 0.0
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    y_sim = np.zeros_like(y_real)
    sim_t = 0.0

    for i, target_t in enumerate(t_real):
        while sim_t < target_t:
            data.ctrl[0] = q0_rad if sim_t < delay_s else q_target_rad
            mujoco.mj_step(model, data)
            sim_t += dt
        y_sim[i] = 180.0 + math.degrees(data.qpos[0])
    return y_sim


# 3. 对比【辨识前】默认参数
init_params = [1.5, 0.15, 0.05, 5.0, 0.0]
y_before = run_sim(init_params)
rmse_before = float(np.sqrt(np.mean((y_before - y_real) ** 2)))
print(f"[对齐前] 默认参数 RMSE 误差: {rmse_before:.2f}°")

# 4. 用 Nelder-Mead 优化器自动反推最贴合真机的物理参数
def loss_fn(params):
    y_sim = run_sim(params)
    return float(np.mean((y_sim - y_real) ** 2))

x0 = [2.0, 0.2, 0.15, 0.5, est_delay]
res = minimize(loss_fn, x0, method='Nelder-Mead', options={'maxiter': 400, 'xatol': 1e-3})
best_params = res.x
y_after = run_sim(best_params)
rmse_after = float(np.sqrt(np.mean((y_after - y_real) ** 2)))

kp, kv, damping, fmax, delay_s = best_params
print("-" * 55)
print(f"[对齐后] 最优参数 RMSE 误差: {rmse_after:.2f}° (误差下降 {(1 - rmse_after / rmse_before) * 100:.1f}%)")
print(f"辨识结果 -> kp={kp:.3f}, kv={kv:.3f}, damping={damping:.4f}, fmax={fmax:.3f} N·m, delay={delay_s*1000:.1f} ms")
print("-" * 55)

# 5. 自动导出对齐后的 MJCF 模型文件
aligned_xml = f"""<mujoco model="hd1910_servo_aligned">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002"/>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.85 0.85 0.85 1"/>

    <body name="base_link" pos="0 0 0.15">
      <geom name="servo_body" type="box" size="0.02 0.01 0.02" rgba="0.2 0.2 0.2 1"/>
      <body name="arm_link" pos="0 0.02 0">
        <joint name="servo_5_joint" type="hinge" axis="0 1 0" range="-3.14 3.14" damping="{damping:.4f}"/>
        <geom name="arm_geom" type="box" pos="0.06 0 0" size="0.06 0.0075 0.005" mass="0.05" rgba="1.0 0.45 0.0 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <!-- 系统辨识对齐参数 (测得通信延迟: {delay_s*1000:.1f} ms) -->
    <position name="servo_5_motor" joint="servo_5_joint" kp="{kp:.3f}" kv="{kv:.3f}"
              forcelimited="true" forcerange="-{fmax:.3f} {fmax:.3f}" ctrlrange="-3.14 3.14"/>
  </actuator>
</mujoco>
"""
with open('servo_arm_aligned.xml', 'w') as f:
    f.write(aligned_xml)

# 6. 绘制 Sim2Real 对比图并保存
plt.figure(figsize=(9, 5), dpi=130)
plt.plot(t_real, y_real, 'k-', linewidth=2.5, label='Real HD-1910 (50Hz C++ Node)')
plt.plot(t_real, y_before, 'r--', linewidth=1.8, alpha=0.8, label=f'MuJoCo Before (RMSE={rmse_before:.2f} deg)')
plt.plot(t_real, y_after, 'b-', linewidth=2.0, label=f'MuJoCo Aligned (RMSE={rmse_after:.2f} deg)')
plt.axhline(target_deg, color='gray', linestyle=':', label='Target Step (240 deg)')
plt.xlabel('Time (s)')
plt.ylabel('Joint Angle (deg)')
plt.title(f'Sim2Real Step Response Alignment (Delay={delay_s*1000:.1f}ms, kp={kp:.2f}, kv={kv:.2f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('sim2real_curve.png')
print("对比图已保存到 ~/mujoco_demo/sim2real_curve.png，正在弹出窗口...")
plt.show()
