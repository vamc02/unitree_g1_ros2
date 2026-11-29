from glob import glob

from setuptools import find_packages, setup

package_name = "g1_wbc"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/models", glob("models/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="vamsi",
    maintainer_email="vamsiatkrishna@gmail.com",
    description="GR00T Decoupled-WBC walking controller of the Isaac Sim pipeline, for the real G1",
    license="Apache-2.0 (code), NVIDIA Open Model License (models/*.onnx)",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["wbc_node = g1_wbc.wbc_node:main"]},
)
