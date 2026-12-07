import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'duck_servo'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='asus',
    maintainer_email='asus@todo.todo',
    description='Feetech HD-1910 ROS2 joint node',
    license='MIT',
    entry_points={
        'console_scripts': [
            'servo_node = duck_servo.servo_node:main',
            'vision_bridge = duck_servo.vision_bridge_node:main',
        ],
    },
)
