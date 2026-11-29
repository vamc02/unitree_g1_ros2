#!/bin/bash
# Sources ROS + the workspace and points CycloneDDS at the right network interface, then runs the command.
#
#   DDS_INTERFACE   an IP address (bind by address, like setup_g1.sh) or an interface name.
#                   192.168.123.99 = the laptop's address on the G1 network (default)
#                   lo             = desk tests on this computer only
#   DDS_PEERS       optional, comma-separated addresses that discovery also contacts by unicast,
#                   e.g. 192.168.123.161,192.168.123.164 (fallback when multicast discovery does not work)
#   CYCLONEDDS_URI  if set, used as is (DDS_INTERFACE and DDS_PEERS are then ignored)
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
