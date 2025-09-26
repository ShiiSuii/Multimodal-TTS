import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import subprocess

VOICE_MODEL = "/home/jetson/llm/es_ES-davefx-medium.onnx"

class TTSNode(Node):
    def __init__(self):
        super().__init__('tts_node')
        self.subscription = self.create_subscription(String, 'tts/text', self.listener_callback, 10)

    def listener_callback(self, msg):
        text = msg.data
        self.get_logger().info(f"🔊 TTS: {text}")
        cmd = ["piper", "--model", VOICE_MODEL, "--output-file", "out.wav"]
        subprocess.run(cmd, input=text, text=True)
        subprocess.run(["aplay", "out.wav"])

def main(args=None):
    rclpy.init(args=args)
    node = TTSNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
