import csv
import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64
from sensor_msgs.msg import JointState


def generate_target_deg(t: float) -> tuple[str, float]:
    """三阶段激励轨迹（全程严格限制在 120°~240° 安全区间内）"""
    # 阶段 1 (0~6s): 多幅度阶跃（测死区、小幅响应与最大转速饱和）
    if t < 1.5:
        return "step_small", 180.0
    elif t < 3.0:
        return "step_small", 205.0
    elif t < 4.5:
        return "step_large", 130.0
    elif t < 6.0:
        return "step_large", 230.0
    # 阶段 2 (6~14s): 线性扫频正弦 Chirp (0.2Hz -> 1.8Hz，振幅 ±40°)
    elif t < 14.0:
        tau = t - 6.0
        f0, f1, T = 0.2, 1.8, 8.0
        phase = 2.0 * math.pi * (f0 * tau + 0.5 * (f1 - f0) * tau * tau / T)
        return "chirp", 180.0 + 40.0 * math.sin(phase)
    # 阶段 3 (14~18s): 低速三角波（测静摩擦与反向齿轮虚位）
    else:
        tau = t - 14.0
        if tau < 2.0:
            return "triangle", 140.0 + 40.0 * tau
        else:
            return "triangle", 220.0 - 40.0 * (tau - 2.0)


class SysIdCollector(Node):
    def __init__(self):
        super().__init__('sysid_collector')
        self.reset_pub = self.create_publisher(Bool, '/reset_safety', 10)
        self.target_pub = self.create_publisher(Float64, '/target_angle', 10)
        self.sub = self.create_subscription(JointState, '/joint_states', self.cb, 10)

        self.latest_state = None

    def cb(self, msg):
        if len(msg.position) > 0:
            pos_deg = math.degrees(msg.position[0])
            vel_deg_s = math.degrees(msg.velocity[0]) if len(msg.velocity) > 0 else 0.0
            load_pct = msg.effort[0] * 100.0 if len(msg.effort) > 0 else 0.0
            self.latest_state = (pos_deg, vel_deg_s, load_pct)


def main():
    rclpy.init()
    node = SysIdCollector()

    # 1. 解除安全锁并归位到 180° 中位
    time.sleep(0.3)
    node.reset_pub.publish(Bool(data=True))
    time.sleep(0.2)
    print("正在将 5 号舵机归位到 180.0° 中位 ...")
    node.target_pub.publish(Float64(data=180.0))

    t_wait = time.monotonic() + 2.0
    while time.monotonic() < t_wait:
        rclpy.spin_once(node, timeout_sec=0.01)

    # 2. 以 50Hz 同步下发激励信号并采集反馈（总时长 18 秒）
    print("开始执行 18 秒自动标定激励（阶跃 -> 扫频正弦 -> 低速三角波）...")
    rows = []
    t0 = time.monotonic()
    dt = 0.02  # 50Hz
    step_idx = 0

    while True:
        now = time.monotonic() - t0
        if now >= 18.0:
            break

        stage, target_deg = generate_target_deg(now)
        node.target_pub.publish(Float64(data=target_deg))
        rclpy.spin_once(node, timeout_sec=0.005)

        if node.latest_state is not None:
            pos_deg, vel_deg_s, load_pct = node.latest_state
            rows.append((round(now, 4), stage, round(target_deg, 3),
                         round(pos_deg, 3), round(vel_deg_s, 3), round(load_pct, 2)))

        step_idx += 1
        sleep_time = (t0 + step_idx * dt) - time.monotonic()
        if sleep_time > 0:
            time.sleep(sleep_time)

    # 结束后归位到 180°
    node.target_pub.publish(Float64(data=180.0))

    out_csv = '/home/asus/servo_sysid_tool/sysid_dataset.csv'
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_s', 'stage', 'target_deg', 'pos_deg', 'vel_deg_s', 'load_pct'])
        writer.writerows(rows)

    print(f"采集完成！共录制 {len(rows)} 帧多激励数据，已保存到 {out_csv}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
