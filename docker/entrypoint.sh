#!/bin/bash
# Sources ROS + the workspace and points CycloneDDS at the right network interface, then runs the command.
#
#   DDS_INTERFACE   an IP address (bind by address, like setup_g1.sh) or an interface name.
#                   192.168.123.99 = the laptop's address on the G1 network (default)
#                   lo             = desk tests on this computer only
#   CYCLONEDDS_URI  if set, used as is (DDS_INTERFACE is then ignored)
set -e
source /opt/ros/humble/setup.bash
source /ws/install/setup.bash
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"

if [ -z "${CYCLONEDDS_URI}" ]; then
    iface="${DDS_INTERFACE:-192.168.123.99}"
    if [[ "${iface}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        sel="address=\"${iface}\""
    else
        sel="name=\"${iface}\""
    fi
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface ${sel} priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
fi

exec "$@"
