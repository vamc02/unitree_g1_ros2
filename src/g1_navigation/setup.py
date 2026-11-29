from setuptools import find_packages, setup

package_name = "g1_navigation"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="vamsi",
    maintainer_email="vamsiatkrishna@gmail.com",
    description="Walk the G1 to a stand-off pose in front of the box",
    license="TODO",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "walk_to_box_node = g1_navigation.walk_to_box_node:main",
            "loco_sender_node = g1_navigation.loco_sender_node:main",
            "sim_robot_node = g1_navigation.sim_robot_node:main",
            "walk_desk_test = g1_navigation.desk_test:main",
        ],
    },
)
