import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class FakeTTSNode(Node):
    def __init__(self):
        super().__init__('fake_tts_node')
        self.subscription = self.create_subscription(String, 'tts/text', self.listener_callback, 10)

    def listener_callback(self, msg):
        self.get_logger().info(f"🔊 (Simulado) TTS diría: {msg.data}")

def main(args=None):
    rclpy.init(args=args)
    node = FakeTTSNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
