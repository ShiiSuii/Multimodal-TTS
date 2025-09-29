#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from audio_common_msgs.msg import AudioData
from std_msgs.msg import String
import wave
import whisper
import time
import os

AUDIO_TMP = "/tmp/audio_chunk.wav"

class AudioTranscriberNode(Node):
    def __init__(self):
        super().__init__('audio_transcriber')
        self.subscription = self.create_subscription(
            AudioData,
            'audio/raw',
            self.listener_callback,
            10)
        self.publisher_ = self.create_publisher(String, 'audio/text', 10)

        self.get_logger().info("📝 AudioTranscriberNode inicializado, escuchando 'audio/raw'")

        self.model = whisper.load_model("tiny")
        self.buffer = bytearray()
        self.last_time = time.time()

    def listener_callback(self, msg: AudioData):
        self.buffer.extend(msg.data)

        if time.time() - self.last_time > 5.0:  # cada 5 segundos
            self.save_and_transcribe()
            self.buffer = bytearray()
            self.last_time = time.time()

    def save_and_transcribe(self):
        if not self.buffer:
            return

        # Guardar WAV
        with wave.open(AUDIO_TMP, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)      
            wf.setframerate(16000)  
            wf.writeframes(self.buffer)

        self.get_logger().info("🎧 Transcribiendo...")
        try:
            result = self.model.transcribe(AUDIO_TMP, fp16=False, language="es")
            text = result.get("text", "").strip()
            if text:
                self.get_logger().info(f"🗣️ Texto: {text}")
                msg = String()
                msg.data = text
                self.publisher_.publish(msg)
        except Exception as e:
            self.get_logger().error(f"⚠️ Error en Whisper: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = AudioTranscriberNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
