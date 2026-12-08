import argparse
import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from duck_compliant_env import DuckCompliantEnv


def linear_schedule(initial_value: float):
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["compliant", "baseline"], default="compliant")
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--resume", action="store_true", help="加载已有权重继续精调")
    args = parser.parse_args()

    is_compliant = (args.mode == "compliant")
    save_name = f"ppo_duck_{args.mode}"

    env = make_vec_env(
        lambda: DuckCompliantEnv(compliant_mode=is_compliant),
        n_envs=8,
        vec_env_cls=SubprocVecEnv,
    )

    if args.resume and os.path.exists(f"{save_name}.zip"):
        print(f"加载已有权重 {save_name}.zip 续训 {args.steps} 步 (CPU 高速 MLP 模式)...")
        model = PPO.load(save_name, env=env, device="cpu")
        model.learning_rate = linear_schedule(2e-4)
    else:
        print(f"从零启动训练 | 模式: {args.mode} | 步数: {args.steps} (CPU 高速 MLP 模式)...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            device="cpu",
            n_steps=2048,
            batch_size=256,
            learning_rate=linear_schedule(3e-4),
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.003,
            policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.2),
        )

    t0 = time.time()
    model.learn(total_timesteps=args.steps, reset_num_timesteps=not args.resume)
    print(f"训练完成！耗时: {time.time() - t0:.1f} 秒 | 已更新权重: {save_name}.zip")
    model.save(save_name)
    env.close()


if __name__ == "__main__":
    main()
