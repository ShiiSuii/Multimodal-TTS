from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'multimodal_audio_local'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(include=[package_name]),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/local_sim.launch.py',
            'launch/local_pipeline.launch.py'
        ]),
        (os.path.join('lib', package_name), [
            'scripts/audio_capture',
            'scripts/audio_transcriber',
            'scripts/fake_llm',
            'scripts/fake_tts'
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pablo',
    maintainer_email='paezemo@gmail.com',
    description='Local fake slave for multimodal audio (simulation)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'audio_capture = multimodal_audio_local.audio_capture_node:main',
            'audio_transcriber = multimodal_audio_local.audio_transcriber_node:main',
            'fake_llm = multimodal_audio_local.fake_llm_node:main',
            'fake_tts = multimodal_audio_local.fake_tts_node:main',
        ],
    },
)

