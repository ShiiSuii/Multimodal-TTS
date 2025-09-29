import rclpy
from rclpy.node import Node
from audio_common_msgs.msg import AudioData
from std_msgs.msg import String
import whisper
import numpy as np
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

class STTNode(Node):
    def __init__(self):
        super().__init__('stt_node')
        self.subscription = self.create_subscription(AudioData, 'nano/audio', self.listener_callback, 10)
        self.publisher_ = self.create_publisher(String, 'stt/text', 10)
        self.model = whisper.load_model("small", device=device)

    def listener_callback(self, msg):
        self.get_logger().info("📝 Recibido audio, procesando...")
        audio_np = np.frombuffer(msg.data, dtype=np.int16).astype(np.float32) / 32768.0
        result = self.model.transcribe(audio_np, language="es")
        text = result.get("text", "").strip()
        self.get_logger().info(f"Texto: {text}")
        out = String()
        out.data = text
        self.publisher_.publish(out)

def main(args=None):
    rclpy.init(args=args)
    node = STTNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
