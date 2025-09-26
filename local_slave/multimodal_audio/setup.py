from setuptools import setup

package_name = 'multimodal_audio'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/local_sim.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pablo',
    maintainer_email='pablo@example.com',
    description='Simulación local del pipeline de audio en PC.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'audio_capture_node = multimodal_audio.audio_capture_node:main',
            'fake_tts_node = multimodal_audio.fake_tts_node:main',
            'fake_llm_node = multimodal_audio.fake_llm_node:main',
        ],
    },
)
