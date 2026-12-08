import inspect
import os
import time
import numpy as np
import torch
import onnx
import onnxruntime as ort
from stable_baselines3 import PPO


class OnnxableActor(torch.nn.Module):
    """剥离 Critic 与训练图，仅保留纯确定性推理 Actor 网络 + [-1, 1] 安全硬限幅"""
    def __init__(self, policy):
        super().__init__()
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent = self.policy_net(obs)
        mean_actions = self.action_net(latent)
        return torch.clamp(mean_actions, -1.0, 1.0)


model = PPO.load("ppo_duck_compliant", device="cpu")
model.policy.eval()
actor = OnnxableActor(model.policy)
actor.eval()

onnx_path = "duck_policy_compliant.onnx"
dummy_obs = torch.zeros(1, 64, dtype=torch.float32)

export_kwargs = dict(
    input_names=["obs"],
    output_names=["action"],
    opset_version=17,
)
if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    export_kwargs["dynamo"] = False

torch.onnx.export(actor, dummy_obs, onnx_path, **export_kwargs)
onnx.checker.check_model(onnx.load(onnx_path))

# 1. 工业部署必查项：100 组随机状态下的 PyTorch vs ONNX 数值一致性审计
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
max_diff = 0.0
for _ in range(100):
    test_obs = np.random.uniform(-1.5, 1.5, size=(1, 64)).astype(np.float32)
    pt_act, _ = model.predict(test_obs, deterministic=True)
    ort_act = sess.run(["action"], {"obs": test_obs})[0]
    max_diff = max(max_diff, float(np.max(np.abs(pt_act - ort_act))))

# 2. 单帧实时推理延迟基准测试（50Hz 控制周期预算为 20.0 ms）
t0 = time.perf_counter()
for _ in range(2000):
    sess.run(["action"], {"obs": test_obs})
avg_ms = (time.perf_counter() - t0) * 1000.0 / 2000.0
size_kb = os.path.getsize(onnx_path) / 1024.0

print("\n================ ONNX 工业导出与校验报告 ================")
print(f"导出文件体积             : {onnx_path} ({size_kb:.1f} KB)")
print(f"PyTorch vs ONNX 最大误差 : {max_diff:.2e} (合格红线 < 1e-6)")
print(f"单帧平均推理耗时         : {avg_ms:.4f} ms (仅占 50Hz/20ms 周期的 {avg_ms/20.0*100:.2f}%)")
print("=========================================================\n")
