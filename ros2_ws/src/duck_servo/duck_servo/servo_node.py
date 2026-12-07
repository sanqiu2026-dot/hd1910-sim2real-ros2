import sys
import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState

# 引入飞特官方 SDK
sys.path.insert(0, '/home/asus/FTServo_Python')
from scservo_sdk import PortHandler, COMM_SUCCESS
from scservo_sdk.sms_sts import sms_sts as SmsStsPacketHandler


class ServoJointNode(Node):
    def __init__(self):
        super().__init__('servo_joint_node')

        # 硬件参数与安全限位（90° ~ 270°，防止转过头撞坏结构）
        self.servo_id = 5
        self.min_deg = 90.0
        self.max_deg = 270.0

        # 初始化串口
        self.portHandler = PortHandler('/dev/ttyACM0')
        self.packetHandler = SmsStsPacketHandler(self.portHandler)
        if not self.portHandler.openPort() or not self.portHandler.setBaudRate(1000000):
            self.get_logger().error('串口 /dev/ttyACM0 打开或设置波特率失败！')
            raise RuntimeError('Failed to open serial port')

        self.get_logger().info('1910 舵机 (ID=5) 连接成功，ROS2 关节节点已启动')

        # 发布实时关节状态 /joint_states
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        # 订阅目标角度指令 /target_angle（单位：度，0~360）
        self.target_sub = self.create_subscription(
            Float64, '/target_angle', self.target_callback, 10
        )
        # 20Hz 定时器读取舵机状态（每 0.05 秒读一次）
        self.timer = self.create_timer(0.05, self.read_servo_state)

    def read_servo_state(self):
        pos, spd, comm_res, err = self.packetHandler.ReadPosSpeed(self.servo_id)
        if comm_res != COMM_SUCCESS:
            self.get_logger().warn(f'读取通信异常: {self.packetHandler.getTxRxResult(comm_res)}')
            return
        if err != 0:
            self.get_logger().error(f'舵机硬件报警(如电压/过载): {self.packetHandler.getRxPacketError(err)}')

        # 封装标准 JointState 消息（ROS2 标准单位为弧度）
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ['servo_5_joint']
        msg.position = [pos * (2.0 * math.pi / 4096.0)]
        msg.velocity = [float(spd)]
        self.joint_pub.publish(msg)

    def target_callback(self, msg):
        req_deg = msg.data
        # 软件安全限位保护
        clamped_deg = max(self.min_deg, min(self.max_deg, req_deg))
        if clamped_deg != req_deg:
            self.get_logger().warn(
                f'目标角度 {req_deg:.1f}° 超出安全范围 [{self.min_deg}°, {self.max_deg}°]，已自动限幅为 {clamped_deg:.1f}°'
            )

        target_pos = int(clamped_deg / 360.0 * 4095)
        comm_res, err = self.packetHandler.WritePosEx(self.servo_id, target_pos, 30, 30)
        if comm_res != COMM_SUCCESS:
            self.get_logger().error(f'下发失败: {self.packetHandler.getTxRxResult(comm_res)}')
        elif err != 0:
            self.get_logger().error(f'舵机状态异常: {self.packetHandler.getRxPacketError(err)}')
        else:
            self.get_logger().info(f'已下发指令 -> {clamped_deg:.1f}° (刻度: {target_pos})')

    def destroy_node(self):
        self.portHandler.closePort()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ServoJointNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
