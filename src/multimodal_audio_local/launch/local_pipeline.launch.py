from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package="multimodal_audio_local",
            executable="audio_capture",
            name="audio_capture",
            output="screen"
        ),
        Node(
            package="multimodal_audio_local",
            executable="audio_transcriber",
            name="audio_transcriber",
            output="screen"
        ),
        Node(
            package="multimodal_audio_local",
            executable="fake_llm",
            name="fake_llm",
            output="screen"
        ),
        Node(
            package="multimodal_audio_local",
            executable="fake_tts",
            name="fake_tts",
            output="screen"
        ),
    ])

