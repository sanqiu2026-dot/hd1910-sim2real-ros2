import collections
import math
import os
import yaml
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer


class DuckCompliantEnv(gym.Env):
    """
    原创人机协同柔顺交互环境：
    - 注入方向二实测 HD-1910 真实动力学与 45ms 通信延迟域随机化
    - 任务：双足抗扰平衡 + 头部目标随动 + 遇人手推搡柔顺卸力退让
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, compliant_mode: bool = True, render_mode: str | None = None):
        super().__init__()
        self.compliant_mode = compliant_mode
        self.render_mode = render_mode

        xml_path = os.path.expanduser(
            "~/duck_compliant_rl/assets_src/playground/open_duck_mini_v2/xmls/scene_flat_terrain.xml"
        )
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        dr_path = os.path.expanduser("~/servo_sysid_tool/domain_randomization.yaml")
        with open(dr_path, "r") as f:
            self.dr_cfg = yaml.safe_load(f)

        self.control_dt = 0.02
        self.substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))

        self.home_qpos = self.model.key_qpos[0].copy()
        self.home_ctrl = self.model.key_ctrl[0].copy()
        self.base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.trunk_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_assembly")
        self.head_pitch_idx = 6
        self.head_yaw_idx = 7

        # 分区动作缩放：腿部精细平衡 (0.18 rad)，颈/头部灵活追踪 (0.50 rad)
        self.action_scale = np.array(
            [0.18] * 5 + [0.50] * 4 + [0.18] * 5, dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(64,), dtype=np.float32)

        self.max_steps = 500
        self.step_count = 0
        self.prev_action = np.zeros(14, dtype=np.float32)
        self.delay_steps = 2
        self.cmd_queue = collections.deque(maxlen=5)

        self.target_yaw = 0.0
        self.target_pitch = 0.0
        self.push_force = np.zeros(3)
        self.push_steps_left = 0
        self.next_push_step = 60

        self.viewer = None

    def _apply_domain_randomization(self):
        nom = self.dr_cfg["nominal_parameters"]
        dr = self.dr_cfg["rl_domain_randomization"]

        kp = nom["kp"] * self.np_random.uniform(*dr["kp_scale"])
        kv = nom["kv"]
        damping = nom["damping"] * self.np_random.uniform(*dr["damping_scale"])
        friction = nom["frictionloss"] * self.np_random.uniform(*dr["frictionloss_scale"])

        for i in range(self.model.nu):
            self.model.actuator_gainprm[i, 0] = kp
            self.model.actuator_biasprm[i, 1] = -kp
            self.model.actuator_biasprm[i, 2] = -kv
            jnt_id = self.model.actuator_trnid[i, 0]
            dof_adr = self.model.jnt_dofadr[jnt_id]
            self.model.dof_damping[dof_adr] = damping
            self.model.dof_frictionloss[dof_adr] = friction

        delay_ms = self.np_random.uniform(*dr["action_delay_ms"])
        self.delay_steps = int(np.clip(round(delay_ms / (self.control_dt * 1000.0)), 1, 4))

    def _get_projected_gravity(self):
        rot_mat = self.data.xmat[self.base_id].reshape(3, 3)
        return rot_mat.T @ np.array([0.0, 0.0, -1.0])

    def _get_obs(self):
        proj_grav = self._get_projected_gravity()
        base_ang_vel = self.data.qvel[3:6] * 0.25
        joint_pos = self.data.qpos[7:21] - self.home_qpos[7:21]
        joint_vel = self.data.qvel[6:20] * 0.1
        joint_torque = np.clip(self.data.actuator_force / 2.0, -2.0, 2.0)
        target_vec = np.array([self.target_yaw, self.target_pitch], dtype=np.float32)

        return np.concatenate([
            proj_grav, base_ang_vel, joint_pos, joint_vel,
            self.prev_action, joint_torque, target_vec
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self._apply_domain_randomization()

        self.data.qpos[7:21] += self.np_random.uniform(-0.02, 0.02, size=14)
        self.data.ctrl[:] = self.home_ctrl
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action = np.zeros(14, dtype=np.float32)
        self.cmd_queue.clear()
        for _ in range(5):
            self.cmd_queue.append(self.home_ctrl.copy())

        self.target_yaw = float(self.np_random.uniform(-0.40, 0.40))
        self.target_pitch = float(self.np_random.uniform(-0.25, 0.25))
        self.push_force = np.zeros(3)
        self.push_steps_left = 0
        self.next_push_step = int(self.np_random.integers(45, 95))

        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        self.step_count += 1

        if self.step_count % 125 == 0:
            self.target_yaw = float(self.np_random.uniform(-0.45, 0.45))
            self.target_pitch = float(self.np_random.uniform(-0.25, 0.25))

        # 贴合 ~1kg 桌面级机器鸭的人手推搡外力（1.5N~4.5N，持续 0.2~0.35s）
        if self.step_count == self.next_push_step:
            angle = self.np_random.uniform(0.0, 2.0 * math.pi)
            mag = self.np_random.uniform(1.5, 4.5)
            self.push_force = np.array([mag * math.cos(angle), mag * math.sin(angle), 0.0])
            self.push_steps_left = int(self.np_random.integers(10, 18))
            self.next_push_step = self.step_count + int(self.np_random.integers(75, 130))

        if self.push_steps_left > 0:
            self.data.xfrc_applied[self.trunk_id, :3] = self.push_force
            self.push_steps_left -= 1
            is_pushed = True
        else:
            self.data.xfrc_applied[self.trunk_id, :3] = 0.0
            is_pushed = False

        target_ctrl = self.home_ctrl + action * self.action_scale
        self.cmd_queue.append(target_ctrl)
        delayed_ctrl = self.cmd_queue[max(0, len(self.cmd_queue) - 1 - self.delay_steps)]
        self.data.ctrl[:] = delayed_ctrl

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        if self.render_mode == "human":
            self.render()

        obs = self._get_obs()
        proj_grav = obs[0:3]
        base_z = float(self.data.xpos[self.base_id, 2])
        torques = self.data.actuator_force.copy()
        peak_torque = float(np.max(np.abs(torques)))

        # 正向奖励项
        r_alive = 1.5
        r_upright = 1.5 * math.exp(-5.0 * (proj_grav[0] ** 2 + proj_grav[1] ** 2))

        head_yaw_err = (self.data.qpos[7 + self.head_yaw_idx] - self.target_yaw) ** 2
        head_pitch_err = (self.data.qpos[7 + self.head_pitch_idx] - self.target_pitch) ** 2
        r_track = 1.2 * math.exp(-5.0 * (head_yaw_err + head_pitch_err))

        leg_idx = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
        leg_dev = float(np.mean((self.data.qpos[7 + np.array(leg_idx)] - self.home_qpos[7 + np.array(leg_idx)]) ** 2))
        r_pose = -0.5 * leg_dev if not is_pushed else 0.0

        action_rate = float(np.mean((action - self.prev_action) ** 2))
        torque_sq = float(np.mean(torques ** 2))

        if self.compliant_mode:
            # 工业级柔顺：平时低发热，受推时惩罚硬顶机械冲击功率与 >0.9Nm 过载尖峰，不锁死救命平衡力
            mech_power = float(np.mean(np.abs(torques * self.data.qvel[6:20])))
            overload_pen = min(1.5, 2.0 * max(0.0, peak_torque - 0.9) ** 2)
            tq_weight = 0.20 if is_pushed else 0.45
            r_compliance = -tq_weight * torque_sq - 0.15 * mech_power - overload_pen - 0.35 * action_rate
        else:
            # Baseline：纯僵硬位置跟踪，不限制力矩
            r_compliance = -0.02 * action_rate

        # Legged Gym 标准技巧：截断为非负，彻底杜绝自杀策略
        reward = max(0.0, r_alive + r_upright + r_track + r_pose + r_compliance)
        self.prev_action = action

        fallen = (base_z < 0.105) or (proj_grav[2] > -0.55)
        terminated = bool(fallen)
        truncated = bool(self.step_count >= self.max_steps)

        info = {
            "peak_torque": peak_torque,
            "is_pushed": is_pushed,
            "fallen": fallen,
            "head_err": math.sqrt(head_yaw_err + head_pitch_err),
        }
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if self.viewer.is_running():
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
