#!/bin/bash
# The Humble entrypoint (entrypoint.sh) for the existing avatar-moveit:jazzy image, used by
# compose.jazzy.yaml instead of building docker/Dockerfile. Nothing is installed into the image:
# everything the image lacks lives in this checkout, bind-mounted at /ws:
#   /ws/.deps/root     rmw_cyclonedds_cpp, cyclonedds, iceoryx, rosidl_generator_dds_idl (Jazzy
#                      debs unpacked with dpkg -x)
#   /ws/.deps/python   opencv-contrib-python-headless 4.10 (cv2.aruco.ArucoDetector; the image's
#                      cv2 is 4.6)
#   /ws/install        this workspace, built in the same image (see compose.jazzy.yaml)
# DDS_INTERFACE / DDS_PEERS / CYCLONEDDS_URI work as in entrypoint.sh.
set -e
DEPS=/ws/.deps/root/opt/ros/jazzy
source /opt/ros/jazzy/setup.bash
export AMENT_PREFIX_PATH="${DEPS}:${AMENT_PREFIX_PATH}"
export CMAKE_PREFIX_PATH="${DEPS}:${CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="${DEPS}/lib:${DEPS}/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"
export PYTHONPATH="/ws/.deps/python:${DEPS}/lib/python3.12/site-packages:${PYTHONPATH}"
if [ -f /ws/install/setup.bash ]; then
    source /ws/install/setup.bash
fi
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"

if [ -z "${CYCLONEDDS_URI}" ]; then
    iface="${DDS_INTERFACE:-192.168.123.99}"
    if [[ "${iface}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        sel="address=\"${iface}\""
    else
        sel="name=\"${iface}\""
    fi
    discovery=""
    if [ -n "${DDS_PEERS}" ]; then
        peers=""
        IFS=',' read -ra addrs <<< "${DDS_PEERS}"
        for a in "${addrs[@]}"; do
            a="${a// /}"
            [ -n "${a}" ] && peers+="<Peer address=\"${a}\"/>"
        done
        discovery="<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>50</MaxAutoParticipantIndex><Peers>${peers}</Peers></Discovery>"
    fi
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface ${sel} priority=\"default\" multicast=\"default\"/></Interfaces></General>${discovery}</Domain></CycloneDDS>"
fi

exec "$@"
