import argparse
import math
import time
import numpy as np
from stable_baselines3 import PPO
from duck_compliant_env import DuckCompliantEnv

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["compliant", "baseline"], default="compliant")
parser.add_argument("--slow", type=float, default=1.0, help="慢放倍数，例如 2.0 表示 0.5 倍慢动作")
args = parser.parse_args()

model_path = f"ppo_duck_{args.mode}"
print(f"加载策略: {model_path}.zip | 取消10秒刷新，摔倒后延迟 2 秒再重置（关闭窗口或 Ctrl+C 退出）...")

env = DuckCompliantEnv(compliant_mode=(args.mode == "compliant"), render_mode="human")
env.max_steps = 999999  # 取消 10 秒强制刷新，只要稳住就一直跑
model = PPO.load(model_path)

obs, _ = env.reset(seed=42)
was_pushed = False
fall_watch_steps = 0  # 失衡观察倒计时（0 表示正常站立）

try:
    step = 0
    while env.viewer is None or env.viewer.is_running():
        step += 1
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        # 计算机身真实倾斜角度（0° = 完全笔直，90° = 躺平）
        tilt_deg = math.degrees(math.acos(float(np.clip(-obs[2], -1.0, 1.0))))
        base_z = float(env.data.xpos[env.base_id, 2])

        # 触发推力瞬间播报
        if info["is_pushed"] and not was_pushed:
            f_mag = np.linalg.norm(env.push_force)
            print(f"[Step {step:4d}] >>> 受到外力推搡 {f_mag:.1f} N | 当前倾角 {tilt_deg:4.1f}° | 峰值力矩 {info['peak_torque']:.2f} Nm")
        was_pushed = info["is_pushed"]

        # 每 0.5 秒打印一次站立状态
        if step % 25 == 0 and fall_watch_steps == 0:
            print(f"[Step {step:4d}] 站立中 | 倾角: {tilt_deg:4.1f}° | 高度: {base_z:.3f}m | 峰值力矩: {info['peak_torque']:.2f} Nm")

        # 延迟重置逻辑：触发失衡后继续播放 2 秒（100 帧）让你看清结果
        if info["fallen"]:
            if fall_watch_steps == 0:
                print(f"[Step {step:4d}] !!! 触发失衡红线 (倾角 {tilt_deg:.1f}°, 高度 {base_z:.3f}m)，继续观察 2 秒看是否真摔倒...")
            fall_watch_steps += 1
        else:
            if fall_watch_steps > 0:
                print(f"[Step {step:4d}] +++ 居然自己救回来了！继续站立")
                fall_watch_steps = 0

        if fall_watch_steps >= 100:  # 100 帧 = 2 秒
            print(f"[Step {step:4d}] === 确认已摔倒，准备重置下一轮 ===\n")
            time.sleep(0.5)
            obs, _ = env.reset()
            fall_watch_steps = 0
            was_pushed = False

        time.sleep(0.02 * args.slow)
except KeyboardInterrupt:
    pass
finally:
    env.close()
