#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class FakeLLMNode(Node):
    def __init__(self):
        super().__init__('fake_llm')
        self.subscription = self.create_subscription(
            String,
            'audio/text',
            self.listener_callback,
            10)
        self.publisher_ = self.create_publisher(String, 'audio/response', 10)
        self.get_logger().info("🤖 FakeLLMNode listo, esperando 'audio/text'")

    def listener_callback(self, msg: String):
        self.get_logger().info(f"📩 Texto recibido: {msg.data}")
        response = f"Respuesta simulada a: {msg.data}"
        out = String()
        out.data = response
        self.publisher_.publish(out)
        self.get_logger().info(f"📤 Enviado: {response}")

def main(args=None):
    rclpy.init(args=args)
    node = FakeLLMNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
