from glob import glob

from setuptools import find_packages, setup

package_name = "g1_robot"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/urdf", glob("urdf/*.urdf")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="vamsi",
    maintainer_email="vamsiatkrishna@gmail.com",
    description="G1 URDF, joint states and odometry for the TF tree",
    license="TODO",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "joint_state_node = g1_robot.joint_state_node:main",
            "odometry_node = g1_robot.odometry_node:main",
            "lidar_restamp_node = g1_robot.lidar_restamp_node:main",
        ],
    },
)
