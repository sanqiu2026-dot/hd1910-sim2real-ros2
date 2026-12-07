import socket
import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


class VisionBridgeNode(Node):
    def __init__(self):
        super().__init__('vision_bridge_node')
        self.pub = self.create_publisher(Float64, '/target_angle', 10)
        self.smooth_angle = 180.0
        self.last_pub_angle = 180.0

        self.thread = threading.Thread(target=self.tcp_server, daemon=True)
        self.thread.start()
        self.get_logger().info('视觉桥接节点已启动，等待 Windows 摄像头程序连接 (端口 15555)...')

    def tcp_server(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('0.0.0.0', 15555))
        server.listen(1)

        while rclpy.ok():
            conn, addr = server.accept()
            self.get_logger().info(f'已连接摄像头视觉端: {addr}')
            buf = ''
            try:
                while rclpy.ok():
                    data = conn.recv(1024).decode('utf-8')
                    if not data:
                        break
                    buf += data
                    while '\n' in buf:
                        line, buf = buf.split('\n', 1)
                        line = line.strip()
                        if not line:
                            continue
                        err_x = float(line)  # 范围 -1.0(最左) ~ +1.0(最右)
                        raw_angle = 180.0 - err_x * 60.0  # 映射到 120° ~ 240°
                        self.smooth_angle = 0.7 * self.smooth_angle + 0.3 * raw_angle

                        if abs(self.smooth_angle - self.last_pub_angle) >= 2.0:
                            msg = Float64()
                            msg.data = self.smooth_angle
                            self.pub.publish(msg)
                            self.last_pub_angle = self.smooth_angle
            except Exception as e:
                self.get_logger().warn(f'视觉端连接断开: {e}')
            finally:
                conn.close()


def main(args=None):
    rclpy.init(args=args)
    node = VisionBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
