#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import subprocess
import os
import uuid

# Ajusta las rutas de tus modelos de voz
VOICE_MODELS = {
    "es_male": "/home/pablo/Sistema/llm/es_ES-davefx-medium.onnx",
    "en_female": os.path.expanduser("~/.local/share/piper/voices/en_US/en_US-amy-medium.onnx"),
    "en_male": os.path.expanduser("~/.local/share/piper/voices/en_US/ryan/medium/en_US-ryan-medium.onnx"),
}

class FakeTTSNode(Node):
    def __init__(self):
        super().__init__('fake_tts')
        self.subscription = self.create_subscription(
            String,
            'audio/response',
            self.listener_callback,
            10)
        self.subscription  # evitar warning unused
        self.get_logger().info("🔊 FakeTTSNode inicializado, esperando en 'audio/response'")

        # Por defecto voz en español masculino
        self.voice_path = VOICE_MODELS["es_male"]

    def listener_callback(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        self.get_logger().info(f"📢 Sintetizando: {text}")

        try:
            tmpfile = f"/tmp/tts_{uuid.uuid4().hex[:8]}.wav"
            cmd = ["piper", "--model", self.voice_path, "--output-file", tmpfile]
            subprocess.run(cmd, input=text, text=True, check=False)
            subprocess.run(["aplay", tmpfile], check=False)
            os.remove(tmpfile)
        except Exception as e:
            self.get_logger().error(f"⚠️ Error en TTS: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = FakeTTSNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
