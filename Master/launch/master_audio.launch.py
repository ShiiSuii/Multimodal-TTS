from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package='multimodal_audio', executable='stt_node', output='screen'),
    ])
