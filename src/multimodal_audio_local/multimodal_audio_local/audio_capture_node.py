#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from audio_common_msgs.msg import AudioData
import sounddevice as sd
import numpy as np

class AudioCaptureNode(Node):
    def __init__(self):
        super().__init__('audio_capture')
        self.publisher_ = self.create_publisher(AudioData, 'audio/raw', 10)

        # Configuración
        self.samplerate = 16000
        self.blocksize = 1024
        self.channels = 1

        # Callback de stream de audio
        self.stream = sd.InputStream(
            channels=self.channels,
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            dtype="int16",
            callback=self.audio_callback
        )
        self.stream.start()
        self.get_logger().info("🎙️ AudioCaptureNode inicializado, publicando en 'audio/raw'")

    def audio_callback(self, indata, frames, time, status):
        if status:
            self.get_logger().warn(f"Audio status: {status}")
        msg = AudioData()
        msg.data = indata.tobytes()  # PCM16
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = AudioCaptureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
