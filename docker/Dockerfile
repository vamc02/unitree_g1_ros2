# syntax=docker/dockerfile:1
# Two targets:
#   runtime    every node except object detection (ROS 2 Humble, CycloneDDS, OpenCV contrib, Unitree msgs)
#   detection  runtime + the detector's Python packages (torch via ultralytics); needs the NVIDIA runtime
# Built by compose.yaml; by hand:  docker build -f docker/Dockerfile --target runtime -t unitree_g1_ros2 .

FROM ros:humble-ros-base-jammy AS runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-rmw-cyclonedds-cpp \
        ros-humble-rosidl-generator-dds-idl \
        ros-humble-robot-state-publisher \
        ros-humble-tf2-ros \
        ros-humble-tf2-ros-py \
        ros-humble-vision-msgs \
        ros-humble-diagnostic-msgs \
        ros-humble-visualization-msgs \
        ros-humble-nav-msgs \
        ros-humble-camera-info-manager \
        ros-humble-cv-bridge \
        ros-humble-diagnostic-updater \
        ros-humble-image-publisher \
        ros-humble-image-transport \
        ros-humble-pcl-conversions \
        ros-humble-rclcpp-components \
        ros-humble-tf2-eigen \
        ros-humble-tf2-geometry-msgs \
        ros-humble-tf2-sensor-msgs \
        libeigen3-dev \
        python3-pip \
        python3-yaml \
        python3-pytest \
    && rm -rf /var/lib/apt/lists/*

# OpenCV >= 4.7 with contrib for cv2.aruco.ArucoDetector (Jammy's python3-opencv is 4.5).
# numpy stays on 1.x: rclpy and the ROS message packages on Humble are built against it.
# onnxruntime: the GR00T walking policy of g1_wbc.
RUN pip3 install --no-cache-dir "numpy==1.26.4" "opencv-contrib-python-headless==4.10.0.84" "onnxruntime==1.19.2"

WORKDIR /ws
# Unitree message packages first: they change rarely and take the longest to build.
COPY src/third_party src/third_party
RUN source /opt/ros/humble/setup.bash \
    && colcon build --packages-select unitree_api unitree_go unitree_hg \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    && rm -rf log

COPY src src
RUN source /opt/ros/humble/setup.bash \
    && colcon build --packages-skip unitree_api unitree_go unitree_hg \
    && rm -rf log

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]


FROM runtime AS detection
# ultralytics pulls torch (CUDA wheels) and opencv-python; the latter would shadow the contrib build above,
# so it is removed and the contrib build reinstalled afterwards.
COPY src/g1_object_detection/requirements.txt /tmp/detection-requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/detection-requirements.txt "numpy==1.26.4" \
    && pip3 uninstall -y opencv-python opencv-python-headless opencv-contrib-python || true \
    && pip3 install --no-cache-dir --force-reinstall --no-deps "opencv-contrib-python-headless==4.10.0.84"
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
