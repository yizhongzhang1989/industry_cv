from glob import glob

from setuptools import find_packages, setup

setup(
    name="industry_cv_ros",
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/industry_cv_ros"]),
        ("share/industry_cv_ros", ["package.xml", "README.md"]),
        ("share/industry_cv_ros/launch", glob("launch/*.launch.py")),
    ],
    install_requires=[
        "setuptools",
        "industry-cv>=0.2.0",
        "robot-runtime-common>=0.1.0",
        "robot-status-redis>=0.1.0",
    ],
    python_requires=">=3.10",
    zip_safe=False,
    maintainer="Industry CV contributors",
    maintainer_email="yizhongzhang1989@users.noreply.github.com",
    description="Reusable RTSP and USB camera ROS nodes",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "camera_node_rtsp = industry_cv_ros.cameras.rtsp:main",
            "camera_node_usb = industry_cv_ros.cameras.usb:main",
        ]
    },
)
