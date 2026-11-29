from setuptools import find_packages, setup

package_name = "g1_cameras"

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
    description="Tripod USB webcam publisher",
    license="TODO",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "tripod_camera_node = g1_cameras.tripod_camera_node:main",
            "camera_align = g1_cameras.camera_align:main",
        ]
    },
)
