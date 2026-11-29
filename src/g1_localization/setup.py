from setuptools import find_packages, setup

package_name = "g1_localization"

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
    description="ArUco table markers and robot localization in the table frame",
    license="TODO",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "aruco_node = g1_localization.aruco_node:main",
            "localizer_node = g1_localization.localizer_node:main",
            "box_marker_node = g1_localization.box_marker_node:main",
            "synthetic_camera = g1_localization.synthetic_camera_node:main",
        ],
    },
)
