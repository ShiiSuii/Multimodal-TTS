import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class FakeLLMNode(Node):
    def __init__(self):
        super().__init__('fake_llm_node')
        self.subscription = self.create_subscription(String, 'stt/text', self.listener_callback, 10)
        self.publisher_ = self.create_publisher(String, 'tts/text', 10)

    def listener_callback(self, msg):
        self.get_logger().info(f"🤖 Fake LLM recibió: {msg.data}")
        response = f"Entendido: {msg.data}"
        out = String()
        out.data = response
        self.publisher_.publish(out)
        self.get_logger().info(f"🧠 Fake LLM publicó: {response}")

def main(args=None):
    rclpy.init(args=args)
    node = FakeLLMNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
