import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from duck_compliant_env import DuckCompliantEnv

OVERLOAD_TH = 0.90  # 与环境过载保护红线 (0.9 Nm) 严格对齐


def evaluate_policy(model_name: str, n_episodes: int = 30):
    model = PPO.load(model_name)
    env = DuckCompliantEnv(compliant_mode=True, render_mode=None)

    ep_lens, survived = [], 0
    all_peak_torques, push_peak_torques, rms_torques = [], [], []
    overload_steps, total_steps = 0, 0
    head_errs = []
    trace_t, trace_torque, trace_push = [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=100 + ep)
        for step in range(env.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)

            pt = info["peak_torque"]
            rms_tq = float(np.sqrt(np.mean(env.data.actuator_force ** 2)))
            all_peak_torques.append(pt)
            rms_torques.append(rms_tq)
            head_errs.append(info["head_err"])
            total_steps += 1

            if pt > OVERLOAD_TH:
                overload_steps += 1
            if info["is_pushed"]:
                push_peak_torques.append(pt)

            if ep == 0:
                trace_t.append(step * 0.02)
                trace_torque.append(pt)
                trace_push.append(1.0 if info["is_pushed"] else 0.0)

            if terminated or truncated:
                ep_lens.append(step + 1)
                if not info["fallen"]:
                    survived += 1
                break

    env.close()
    return {
        "survival_rate": 100.0 * survived / n_episodes,
        "mean_len": float(np.mean(ep_lens)),
        "rms_torque": float(np.mean(rms_torques)),
        "push_peak_torque": float(np.mean(push_peak_torques)) if push_peak_torques else 0.0,
        "max_torque": float(np.max(all_peak_torques)),
        "overload_rate": 100.0 * overload_steps / max(1, total_steps),
        "head_err_deg": float(np.degrees(np.mean(head_errs))),
        "trace": (np.array(trace_t), np.array(trace_torque), np.array(trace_push)),
    }


print("正在相同 30 组随机推力与真实 45ms 延迟种子下评测 Baseline vs Compliant ...")
res_base = evaluate_policy("ppo_duck_baseline", n_episodes=30)
res_comp = evaluate_policy("ppo_duck_compliant", n_episodes=30)

print("\n==================== 消融实验对比表 (N=30 Episodes) ====================")
print(f"{'评测指标':<24s} | {'Baseline (僵硬跟踪)':<18s} | {'Ours (柔顺退让)':<18s}")
print("-" * 68)
print(f"{'10秒抗推搡存活率 (%)':<22s} | {res_base['survival_rate']:>16.1f}% | {res_comp['survival_rate']:>16.1f}%")
print(f"{'平均存活步数 (满500)':<21s} | {res_base['mean_len']:>17.1f} | {res_comp['mean_len']:>17.1f}")
print(f"{'关节均方根发热力矩 (Nm)':<20s} | {res_base['rms_torque']:>17.3f} | {res_comp['rms_torque']:>17.3f}")
print(f"{'受推瞬间平均峰值力矩(Nm)':<19s} | {res_base['push_peak_torque']:>17.3f} | {res_comp['push_peak_torque']:>17.3f}")
print(f"{'全程最大冲击力矩 (Nm)':<21s} | {res_base['max_torque']:>17.3f} | {res_comp['max_torque']:>17.3f}")
print(f"{'过载触发率 (>0.9Nm, %)':<21s} | {res_base['overload_rate']:>16.2f}% | {res_comp['overload_rate']:>16.2f}%")
print(f"{'头部随动平均误差 (deg)':<21s} | {res_base['head_err_deg']:>17.2f} | {res_comp['head_err_deg']:>17.2f}")
print("=======================================================================\n")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

t_b, tq_b, p_b = res_base["trace"]
t_c, tq_c, p_c = res_comp["trace"]
axes[0].plot(t_b, tq_b, color="#d62728", alpha=0.8, label="Baseline (Stiff)")
axes[0].plot(t_c, tq_c, color="#1f77b4", linewidth=2.0, label="Ours (Compliant)")
axes[0].axhline(OVERLOAD_TH, color="black", linestyle="--", linewidth=1.0, label=f"Overload Limit ({OVERLOAD_TH} Nm)")
ref_t, ref_p = (t_c, p_c) if len(t_c) >= len(t_b) else (t_b, p_b)
axes[0].fill_between(ref_t, 0, max(np.max(tq_b), np.max(tq_c)) * 1.05, where=(ref_p > 0.5),
                     color="orange", alpha=0.15, label="External Push")
axes[0].set_title("Peak Joint Torque Under Identical Push Disturbances")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Peak Joint Torque (Nm)")
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)

metrics = ["RMS Torque\n(Nm)", "Push Peak\nTorque (Nm)", "Overload Rate\n(% / 20)"]
base_vals = [res_base["rms_torque"], res_base["push_peak_torque"], res_base["overload_rate"] / 20.0]
comp_vals = [res_comp["rms_torque"], res_comp["push_peak_torque"], res_comp["overload_rate"] / 20.0]
x = np.arange(len(metrics))
w = 0.35
axes[1].bar(x - w / 2, base_vals, w, color="#d62728", alpha=0.85, label="Baseline (Stiff)")
axes[1].bar(x + w / 2, comp_vals, w, color="#1f77b4", alpha=0.9, label="Ours (Compliant)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(metrics)
axes[1].set_title("Actuator Safety & Compliance Ablation (Lower is Better)")
axes[1].legend(fontsize=9)
axes[1].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("ablation_report.png", dpi=180)
print("已生成消融对比图: ~/duck_compliant_rl/ablation_report.png")
