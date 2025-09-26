from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package='multimodal_audio', executable='audio_capture_node', output='screen'),
        Node(package='multimodal_audio', executable='tts_node', output='screen'),
    ])
