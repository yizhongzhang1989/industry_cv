from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("config_file", default_value=""),
            DeclareLaunchArgument("config_key", default_value=""),
            DeclareLaunchArgument("namespace", default_value=""),
            DeclareLaunchArgument("name", default_value="camera_node_rtsp"),
            DeclareLaunchArgument("python", default_value="python3"),
            Node(
                package="industry_cv_ros",
                executable="camera_node_rtsp",
                name=LaunchConfiguration("name"),
                namespace=LaunchConfiguration("namespace"),
                prefix=[LaunchConfiguration("python")],
                output="screen",
                parameters=[
                    {
                        "config_file": LaunchConfiguration("config_file"),
                        "config_key": LaunchConfiguration("config_key"),
                    }
                ],
            ),
        ]
    )
