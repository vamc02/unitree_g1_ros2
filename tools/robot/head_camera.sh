#!/bin/bash
# Head RealSense D435i -> ROS, run from the laptop. Starts realsense2_camera (ROS 2 Foxy, installed on
# PC2) on the robot's PC2 over ssh, colour only:
#   /camera/color/image_raw, /camera/color/camera_info   (what aruco_head and driver.rviz read)
#
#   tools/robot/head_camera.sh start [WxHxFPS]   default 1280x720x15 (~41 MB/s over DDS)
#   tools/robot/head_camera.sh stop | status | log
#
# PC2_HOST overrides the target (default unitree@192.168.123.164). The camera has one owner: stop
# ~/pc2_cam_server.py and teleimager on PC2 first. The node's log (/tmp/head_camera.log on PC2) fills
# with rmw_cyclonedds "string data is not null-terminated" errors: Foxy cannot parse the Jazzy/Humble
# nodes' discovery info. Images still arrive.
set -euo pipefail
HOST="${PC2_HOST:-unitree@192.168.123.164}"
PROFILE="${2:-1280x720x15}"

pc2() { ssh -o ConnectTimeout=5 "${HOST}" "$@"; }

case "${1:-}" in
start)
    pc2 bash -s -- "${PROFILE}" <<'EOF'
set -e
if pgrep -f '[r]ealsense2_camera_node' >/dev/null; then echo "already running"; exit 0; fi
if pgrep -f pc2_cam_server.py >/dev/null || pgrep -f teleimager >/dev/null; then
    echo "pc2_cam_server.py or teleimager holds the camera: stop it first" >&2; exit 1
fi
# The same DDS set-up as ~/.bashrc on PC2: Unitree's CycloneDDS build on eth0.
source ~/cyclonedds_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=$HOME/cyclonedds_ws/cyclonedds.xml
source /opt/ros/foxy/setup.bash
nohup setsid ros2 launch realsense2_camera rs_launch.py enable_depth:=false "rgb_camera.profile:=$1" \
    > /tmp/head_camera.log 2>&1 < /dev/null &
for _ in $(seq 20); do
    sleep 0.5
    if grep -q "RealSense Node Is Up" /tmp/head_camera.log; then echo "started ($1)"; exit 0; fi
done
echo "not up after 10 s:" >&2; grep -E "ERROR|No RealSense" /tmp/head_camera.log | head -5 >&2; exit 1
EOF
    ;;
stop)
    # The [r] keeps the pattern from matching the remote shell's own command line.
    pc2 bash -s <<'EOF'
pat='[r]ealsense2_camera(_node| rs_launch.py)'
pgrep -f "$pat" >/dev/null || { echo "not running"; exit 0; }
for sig in INT TERM KILL; do
    pkill -"$sig" -f "$pat" || true
    for _ in $(seq 10); do
        sleep 0.5
        pgrep -f "$pat" >/dev/null || { echo "stopped"; exit 0; }
    done
done
echo "still running:" >&2; pgrep -af "$pat" >&2; exit 1
EOF
    ;;
status)
    pc2 'pgrep -af "[r]ealsense2_camera_node" || echo "not running"'
    ;;
log)
    pc2 'grep -v -e rcutils -e "error state" -e "null-terminated" -e "invalid data size" -e "^\[realsense2_camera_node-1\] *$" -e "<<<" /tmp/head_camera.log | tail -40'
    ;;
*)
    sed -n '2,12p' "$0"; exit 2
    ;;
esac
