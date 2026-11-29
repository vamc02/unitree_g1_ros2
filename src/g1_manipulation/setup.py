from setuptools import find_packages, setup

package_name = "g1_manipulation"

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
    description="Move the G1's hands to an approach pose above the batt",
    license="TODO",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "hands_above_batt_node = g1_manipulation.hands_above_batt_node:main",
            "sim_arm_node = g1_manipulation.sim_arm_node:main",
            "arm_desk_test = g1_manipulation.desk_test:main",
        ],
    },
)
