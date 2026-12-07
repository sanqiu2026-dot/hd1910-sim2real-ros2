import csv
import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64
from sensor_msgs.msg import JointState


class StepRecorder(Node):
    def __init__(self):
        super().__init__('step_recorder')
        self.reset_pub = self.create_publisher(Bool, '/reset_safety', 10)
        self.target_pub = self.create_publisher(Float64, '/target_angle', 10)
        self.sub = self.create_subscription(JointState, '/joint_states', self.cb, 10)

        self.recording = False
        self.t0 = 0.0
        self.samples = []

    def cb(self, msg):
        if self.recording and len(msg.position) > 0:
            t = time.monotonic() - self.t0
            deg = math.degrees(msg.position[0])
            self.samples.append((t, deg))


def main():
    rclpy.init()
    node = StepRecorder()

    # 1. 解除可能触发的安全锁，并先转到 120° 起始位
    time.sleep(0.3)
    node.reset_pub.publish(Bool(data=True))
    time.sleep(0.2)
    print("正在将真舵机归位到 120.0° ...")
    node.target_pub.publish(Float64(data=120.0))

    end_wait = time.monotonic() + 2.0
    while time.monotonic() < end_wait:
        rclpy.spin_once(node, timeout_sec=0.01)

    # 2. 下发 240° 阶跃指令并记录 2.0 秒响应曲线
    print("下发阶跃指令: 120.0° -> 240.0°，开始 50Hz 采样 ...")
    node.t0 = time.monotonic()
    node.recording = True
    node.target_pub.publish(Float64(data=240.0))

    while time.monotonic() - node.t0 < 2.0:
        rclpy.spin_once(node, timeout_sec=0.005)

    node.recording = False
    out_path = '/home/asus/mujoco_demo/real_step.csv'
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_s', 'angle_deg'])
        writer.writerows(node.samples)

    print(f"采样完成！共记录 {len(node.samples)} 帧数据，已保存到 {out_path}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
