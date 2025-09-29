cmake_minimum_required(VERSION 3.5)
project(multimodal_audio)

# Dependencias
find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)

# Instalar scripts de Python
install(
  PROGRAMS
    multimodal_audio/stt_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
