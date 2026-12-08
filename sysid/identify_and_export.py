import csv
import math
import time
import numpy as np
import mujoco
import yaml
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = "/home/asus/servo_sysid_tool/sysid_dataset.csv"

# 1. 读取真机多激励数据并做基础体检
times, stages, targets, pos_real, vel_real, load_real = [], [], [], [], [], []
with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        times.append(float(row["time_s"]))
        stages.append(row["stage"])
        targets.append(float(row["target_deg"]))
        pos_real.append(float(row["pos_deg"]))
        vel_real.append(float(row["vel_deg_s"]))
        load_real.append(float(row["load_pct"]))

times = np.array(times)
stages = np.array(stages)
targets = np.array(targets)
pos_real = np.array(pos_real)
load_real = np.array(load_real)

move_range = np.max(pos_real) - np.min(pos_real)
print(f"数据体检 | 总帧数: {len(times)} | 实际运动范围: {np.min(pos_real):.1f}° ~ {np.max(pos_real):.1f}° (跨度 {move_range:.1f}°)")
if move_range < 10.0:
    raise RuntimeError("舵机实际运动幅度小于 10°，请检查舵机 5V 供电是否开启或是否触发了过载锁死！")

# 转为相对 180° 的弧度
ref_offset = 180.0
targets_rad = np.radians(targets - ref_offset)
pos_real_rad = np.radians(pos_real - ref_offset)

# 划分训练集（小阶跃 + 扫频正弦）与 盲测集（大阶跃 + 低速三角波）
train_mask = np.isin(stages, ["step_small", "chirp"])
test_step_mask = (stages == "step_large")
test_tri_mask = (stages == "triangle")

# 2. 构建轻量 MuJoCo 单关节物理模型
BASE_XML = """
<mujoco model="hd1910_sysid">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="servo_arm" pos="0 0 0.1">
      <joint name="servo_joint" type="hinge" axis="0 0 1" damping="0.05" frictionloss="0.02" armature="0.005"/>
      <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.005" mass="0.02"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo_act" joint="servo_joint" kp="5.0" kv="0.2" forcerange="-1.8 1.8"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(BASE_XML)
data = mujoco.MjData(model)
dt_sim = model.opt.timestep  # 0.002s
substeps = 10  # 10 * 0.002s = 0.02s (50Hz)


def simulate_trajectory(params):
    """
    params = [delay_ms, max_vel_deg_s, max_acc_deg_s2, kp, kv, damping, frictionloss]
    """
    delay_ms, max_vel_deg, max_acc_deg, kp, kv, damping, frictionloss = params

    # 参数物理约束
    delay_s = np.clip(delay_ms, 0.0, 150.0) / 1000.0
    v_max = math.radians(np.clip(max_vel_deg, 50.0, 800.0))
    a_max = math.radians(np.clip(max_acc_deg, 100.0, 15000.0))
    kp = np.clip(kp, 0.2, 50.0)
    kv = np.clip(kv, 0.0, 5.0)
    damping = np.clip(damping, 0.0, 2.0)
    frictionloss = np.clip(frictionloss, 0.0, 0.5)

    # 动态更新 MuJoCo 底层参数（无需重编 XML）
    model.actuator_gainprm[0, 0] = kp
    model.actuator_biasprm[0, 1] = -kp
    model.actuator_biasprm[0, 2] = -kv
    model.dof_damping[0] = damping
    model.dof_frictionloss[0] = frictionloss

    mujoco.mj_resetData(model, data)
    data.qpos[0] = pos_real_rad[0]
    data.qvel[0] = 0.0

    # 连续时间插值计算纯通信延迟后的目标指令
    delayed_targets = np.interp(times - delay_s, times, targets_rad, left=targets_rad[0])

    q_cmd = pos_real_rad[0]
    v_cmd = 0.0
    sim_pos_rad = np.zeros_like(pos_real_rad)

    for i in range(len(times)):
        q_des = delayed_targets[i]
        for _ in range(substeps):
            # 固件梯形加减速规划器（显式建模缓启动与最大转速饱和）
            err = q_des - q_cmd
            v_brake = math.sqrt(2.0 * a_max * abs(err))
            v_des = math.copysign(min(v_max, v_brake, abs(err) / dt_sim), err)
            dv = np.clip(v_des - v_cmd, -a_max * dt_sim, a_max * dt_sim)
            v_cmd += dv
            q_cmd += v_cmd * dt_sim

            data.ctrl[0] = q_cmd
            mujoco.mj_step(model, data)
        sim_pos_rad[i] = data.qpos[0]

    return np.degrees(sim_pos_rad) + ref_offset


def loss_fn(params):
    # 越界软惩罚
    bounds = [(0, 150), (60, 700), (100, 12000), (0.3, 40.0), (0.0, 3.0), (0.0, 1.5), (0.0, 0.4)]
    penalty = 0.0
    for val, (lo, hi) in zip(params, bounds):
        if val < lo:
            penalty += 100.0 * (lo - val) ** 2
        elif val > hi:
            penalty += 100.0 * (val - hi) ** 2

    sim_deg = simulate_trajectory(params)
    # 仅在训练集（小阶跃 + Chirp 扫频）上计算 MSE
    err = sim_deg[train_mask] - pos_real[train_mask]
    return float(np.mean(err ** 2)) + penalty


print("开始高保真物理参数辨识（仅使用小阶跃 + 扫频正弦训练，大阶跃与三角波留作盲测）...")
t0 = time.time()
x0 = [35.0, 380.0, 1800.0, 6.0, 0.25, 0.05, 0.02]
res = minimize(loss_fn, x0, method="Nelder-Mead", options={"maxiter": 450, "xatol": 1e-2, "fatol": 1e-2})
best_p = res.x
print(f"辨识完成！耗时: {time.time() - t0:.1f} 秒")

# 3. 评估训练集与盲测集表现
sim_deg_opt = simulate_trajectory(best_p)
rmse_train = np.sqrt(np.mean((sim_deg_opt[train_mask] - pos_real[train_mask]) ** 2))
rmse_step = np.sqrt(np.mean((sim_deg_opt[test_step_mask] - pos_real[test_step_mask]) ** 2))
rmse_tri = np.sqrt(np.mean((sim_deg_opt[test_tri_mask] - pos_real[test_tri_mask]) ** 2))
rmse_all = np.sqrt(np.mean((sim_deg_opt - pos_real) ** 2))
max_err = np.max(np.abs(sim_deg_opt - pos_real))

delay_ms, max_vel, max_acc, kp, kv, damping, fric = best_p
print("\n================ 辨识结果与盲测报告 ================")
print(f"纯通信延迟 (Bus Delay)      : {delay_ms:.1f} ms")
print(f"最大转速饱和 (Max Velocity) : {max_vel:.1f} deg/s")
print(f"固件缓启动加速度 (Max Accel): {max_acc:.1f} deg/s²")
print(f"MuJoCo 刚度/阻尼 (kp / kv)  : kp={kp:.3f}, kv={kv:.3f}")
print(f"关节阻尼/静摩擦 (damp/fric) : damping={damping:.4f}, frictionloss={fric:.4f}")
print("----------------------------------------------------")
print(f"训练集 RMSE (小阶跃+扫频)   : {rmse_train:.2f}°")
print(f"盲测集 RMSE (未见大阶跃)    : {rmse_step:.2f}°")
print(f"盲测集 RMSE (未见三角波)    : {rmse_tri:.2f}°")
print(f"全轨迹综合 RMSE / 最大误差  : {rmse_all:.2f}° / {max_err:.2f}°")
print("====================================================\n")

# 4. 一键导出对齐后的 MJCF 与 RL 域随机化配置文件
aligned_xml = f"""<mujoco model="hd1910_aligned">
  <!-- Auto-generated by servo-sysid-tool | Blind-Test RMSE: Step={rmse_step:.2f}deg, Tri={rmse_tri:.2f}deg -->
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="servo_arm" pos="0 0 0.1">
      <joint name="servo_joint" type="hinge" axis="0 0 1"
             damping="{damping:.4f}" frictionloss="{fric:.4f}" armature="0.005"/>
      <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.005" mass="0.02"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo_act" joint="servo_joint"
              kp="{kp:.3f}" kv="{kv:.3f}" forcerange="-1.8 1.8"/>
  </actuator>
</mujoco>
"""
with open("servo_aligned.xml", "w") as f:
    f.write(aligned_xml)

dr_config = {
    "servo_model": "Feetech_HD1910",
    "validation_metrics_deg": {
        "train_rmse": round(float(rmse_train), 3),
        "blind_test_large_step_rmse": round(float(rmse_step), 3),
        "blind_test_triangle_rmse": round(float(rmse_tri), 3),
    },
    "nominal_parameters": {
        "bus_delay_ms": round(float(delay_ms), 2),
        "max_vel_deg_s": round(float(max_vel), 2),
        "max_acc_deg_s2": round(float(max_acc), 2),
        "kp": round(float(kp), 4),
        "kv": round(float(kv), 4),
        "damping": round(float(damping), 4),
        "frictionloss": round(float(fric), 4),
    },
    "rl_domain_randomization": {
        "action_delay_ms": [round(max(0.0, float(delay_ms) - 10.0), 1), round(float(delay_ms) + 15.0, 1)],
        "max_vel_scale": [0.85, 1.10],
        "kp_scale": [0.80, 1.20],
        "damping_scale": [0.75, 1.30],
        "frictionloss_scale": [0.70, 1.50],
    },
}
with open("domain_randomization.yaml", "w") as f:
    yaml.safe_dump(dr_config, f, sort_keys=False)

# 5. 生成 GitHub 级专业诊断图
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(times, targets, "--", color="gray", alpha=0.6, label="Target Command")
axes[0].plot(times, pos_real, color="#1f77b4", linewidth=2.0, label="Real HD-1910")
axes[0].plot(times, sim_deg_opt, color="#d62728", linewidth=1.6, linestyle="-.", label="Aligned MuJoCo Sim")
axes[0].axvspan(3.0, 6.0, color="orange", alpha=0.12, label="Blind Test: Large Step")
axes[0].axvspan(14.0, 18.0, color="green", alpha=0.12, label="Blind Test: Triangle")
axes[0].set_ylabel("Angle (deg)")
axes[0].set_title(f"HD-1910 Multi-Excitation Sim2Real SysID | Train RMSE={rmse_train:.2f}° | Blind-Test Step={rmse_step:.2f}°, Tri={rmse_tri:.2f}°")
axes[0].legend(loc="upper right", ncol=3, fontsize=8)
axes[0].grid(True, alpha=0.3)

axes[1].plot(times, sim_deg_opt - pos_real, color="#9467bd", linewidth=1.4)
axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
axes[1].axvspan(3.0, 6.0, color="orange", alpha=0.12)
axes[1].axvspan(14.0, 18.0, color="green", alpha=0.12)
axes[1].set_ylabel("Sim - Real Error (deg)")
axes[1].grid(True, alpha=0.3)

axes[2].plot(times, load_real, color="#2ca02c", linewidth=1.4, label="Real Servo Load (%)")
axes[2].set_ylabel("Load (%)")
axes[2].set_xlabel("Time (s)")
axes[2].legend(loc="upper right", fontsize=9)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("sysid_report.png", dpi=180)
print("已自动导出: servo_aligned.xml | domain_randomization.yaml | sysid_report.png")
