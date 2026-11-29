#!/bin/bash
# One-run check of the robot connection from WSL (cable plugged in, robot on, enable-robot-network.ps1 done).
# From the repo directory:
#   Windows PowerShell:  wsl -d Ubuntu-22.04 bash docker/windows/check-robot.sh
#   Ubuntu shell:        bash docker/windows/check-robot.sh
# Each step prints PASS / FAIL / WARN; the last lines say what to do next.
set -uo pipefail
cd "$(dirname "$0")/../.."

ADDR="${DDS_INTERFACE:-$(sed -n 's/\r$//; s/^DDS_INTERFACE=//p' .env | tail -1)}"
ADDR="${ADDR:-192.168.123.99}"
DOMAIN="${ROS_DOMAIN_ID:-0}"
ROBOT_IPS="${ROBOT_IPS:-192.168.123.161 192.168.123.164}"   # motion computer (PC1), development computer (PC2)
PEERS="$(echo ${ROBOT_IPS} | tr ' ' ',')"
DOCKER="${DOCKER:-wsl-docker}"
fails=0
addr_ok=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; fails=$((fails + 1)); }
warn() { echo "WARN  $*"; }

echo "== 1. WSL networking"
mode="$(wslinfo --networking-mode 2>/dev/null || echo unknown)"
[[ "${mode}" == "mirrored" ]] && pass "WSL networking mode: mirrored" \
    || fail "WSL networking mode: ${mode} (run enable-robot-network.ps1 as admin, then wsl --shutdown)"

if line="$(ip -4 -o addr show | grep -F " ${ADDR}/")"; then
    dev="$(awk '{print $2}' <<< "${line}")"
    pass "${ADDR} is on ${dev} in WSL"
    addr_ok=1
    ip link show "${dev}" | grep -q MULTICAST && pass "${dev} has the MULTICAST flag" || warn "${dev} has no MULTICAST flag"
else
    fail "${ADDR} is not on any WSL interface (cable plugged in? adapter address set in Windows?)"
    ip -4 -br addr | sed 's/^/        /'
fi

echo "== 2. Robot reachable"
for ip in ${ROBOT_IPS}; do
    if ping -c 2 -W 1 "${ip}" >/dev/null 2>&1; then pass "ping ${ip}"; else fail "ping ${ip}"; fi
done

echo "== 3. Docker Engine in WSL"
if ${DOCKER} info >/dev/null 2>&1; then pass "${DOCKER} engine running"; else
    fail "${DOCKER} engine not reachable (sudo systemctl start docker)"; echo "${fails} check(s) failed"; exit 1; fi
${DOCKER} image inspect unitree_g1_ros2:latest >/dev/null 2>&1 && pass "image unitree_g1_ros2:latest present" \
    || { fail "image missing: ${DOCKER} compose build"; exit 1; }

run() {  # run a command in the shell service on the host network (domain/interface from the environment)
    ${DOCKER} compose run --rm --no-deps -e ROS_DOMAIN_ID="${DOMAIN}" -e DDS_INTERFACE="${ADDR}" "$@"
}
if run shell hostname -I 2>/dev/null | grep -qwF "${ADDR}"; then
    pass "a network_mode:host container sees ${ADDR}"
else
    fail "a network_mode:host container does not see ${ADDR}"
fi

if [[ ${addr_ok} -eq 0 ]]; then
    echo "== 4. ROS 2 over DDS: skipped (CycloneDDS cannot bind to ${ADDR} while it is not on an interface)"
    echo; echo "${fails} check(s) failed. See docker/windows/WINDOWS.md, section 'If the check fails'."; exit 1
fi
echo "== 4. ROS 2 over DDS (domain ${DOMAIN}, interface ${ADDR})"
probe='
  topics=$(ros2 topic list --no-daemon --spin-time 8 2>/dev/null | sort)
  echo "topics: $(echo "$topics" | grep -c .)"
  echo "$topics" | grep -E "^/(lowstate|sportmodestate|odommodestate|lf/lowstate|camera/)" | head -12 | sed "s/^/   /"
  if echo "$topics" | grep -qx /lowstate; then
    n=$(timeout 6 ros2 topic echo /lowstate --qos-reliability best_effort --field tick 2>/dev/null | grep -c "^[0-9]")
    echo "lowstate_msgs_in_6s: ${n}"
  fi'
out="$(run -e DDS_PEERS= shell bash -c "${probe}" 2>&1)"
echo "${out}" | sed 's/^/        /'
n_multi="$(sed -n 's/^lowstate_msgs_in_6s: //p' <<< "${out}")"
if [[ "${n_multi:-0}" -gt 0 ]]; then
    pass "/lowstate arrives with multicast discovery (${n_multi} messages in 6 s)"
else
    fail "/lowstate not received with multicast discovery"
    echo "== 5. Fallback: unicast discovery peers ${PEERS}"
    out="$(run -e DDS_PEERS="${PEERS}" shell bash -c "${probe}" 2>&1)"
    echo "${out}" | sed 's/^/        /'
    n_uni="$(sed -n 's/^lowstate_msgs_in_6s: //p' <<< "${out}")"
    if [[ "${n_uni:-0}" -gt 0 ]]; then
        fails=$((fails - 1))   # the multicast failure above has a working fallback
        pass "/lowstate arrives with DDS_PEERS=${PEERS} (${n_uni} messages in 6 s)"
        echo "=> Multicast discovery does not work here, unicast does. Add to .env (or export before compose):"
        echo "     DDS_PEERS=${PEERS}"
    else
        fail "/lowstate not received with unicast peers either"
    fi
fi

echo
if [[ ${fails} -eq 0 ]]; then
    echo "All checks passed: start the pipeline with  ${DOCKER} compose up -d"
else
    echo "${fails} check(s) failed. See docker/windows/WINDOWS.md, section 'If the check fails'."
fi
exit $(( fails > 0 ))
