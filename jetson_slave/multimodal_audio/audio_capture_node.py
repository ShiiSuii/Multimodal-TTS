import rclpy
from rclpy.node import Node
from audio_common_msgs.msg import AudioData
import sounddevice as sd
import numpy as np

class AudioCaptureNode(Node):
    def __init__(self):
        super().__init__('audio_capture_node')
        self.publisher_ = self.create_publisher(AudioData, 'nano/audio', 10)
        self.timer = self.create_timer(5.0, self.capture_callback)  # cada 5s

    def capture_callback(self):
        self.get_logger().info("🎙️ Grabando 5s de audio...")
        rec = sd.rec(int(5 * 16000), samplerate=16000, channels=1, dtype=np.int16)
        sd.wait()
        msg = AudioData()
        msg.data = rec.tobytes()
        self.publisher_.publish(msg)
        self.get_logger().info("📤 Audio publicado en /nano/audio")

def main(args=None):
    rclpy.init(args=args)
    node = AudioCaptureNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
