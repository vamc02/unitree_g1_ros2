from setuptools import find_packages, setup

package_name = "g1_object_detection"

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
    description="Object detection (YOLO26s-seg) node: wool batt and box opening, box and batt poses",
    license="TODO",
    tests_require=["pytest"],
    extras_require={"test": ["pytest"]},     # newer setuptools ignore tests_require; colcon reads this
    entry_points={"console_scripts": ["object_detector_node = g1_object_detection.object_detector_node:main"]},
)
