#!/usr/bin/env bash
# One-command pipeline for the real G1 from the MASTER laptop (no dry-run mode).
#
#   tools/robot/real_pipeline.sh          # bring up cameras/markers/checks automatically, then prompt before each motion step
#   tools/robot/real_pipeline.sh --plan   # print the steps without running anything
#
# Stages 0-3 (preflight, head camera, tripod camera + JPEG compressor + markers + localiser, topic check)
# do not move the robot and run automatically. Motion steps (gantry stand, balance activate, walk, arms)
# each ask you to type `yes` (or `s` to skip, `q` to quit).
#
# .env on displacement_master already sets COMPOSE_FILE=compose.yaml:compose.jazzy.yaml and WALK_KEEPOUT_M=0.15,
# so plain `docker compose` works everywhere. COMPOSE=... overrides if needed.
set -u

COMPOSE=${COMPOSE:-"docker compose"}
PLAN=0
for a in "$@"; do
    case "$a" in
        --plan) PLAN=1 ;;
        --go|--motion) ;;   # accepted as no-ops (live motion is now the default)
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown option: $a (see --help)"; exit 2 ;;
    esac
done

if [ ! -f compose.yaml ] || [ ! -d tools/robot ]; then
    echo "Run this from the repo root (compose.yaml not found here)."
    exit 2
fi

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
note() { printf '    %s\n' "$*"; }

# run "command line": prints it; executes unless --plan
run() {
    printf '    $ %s\n' "$*"
    if [ "$PLAN" = 0 ]; then
        bash -c "$*"
        local rc=$?
        [ $rc -ne 0 ] && note "(exit code $rc)"
        return $rc
    fi
}

# ask_go "question": returns 0 only if user types yes; q quits; anything else skips.
ask_go() {
    if [ "$PLAN" = 1 ]; then note "(asks: $1 -> yes)"; return 0; fi
    local k
    read -r -p "    $1 [yes / s=skip / q=quit]: " k
    case "$k" in
        yes|YES) return 0 ;;
        q|Q) echo "stopped."; exit 0 ;;
        *) note "skipped"; return 1 ;;
    esac
}

# ask_continue "reason": on non-fatal setup warnings, Enter continues or q quits.
ask_continue() {
    if [ "$PLAN" = 1 ]; then return 0; fi
    local k
    read -r -p "    $1 — Enter = continue anyway, q = quit: " k
    case "$k" in
        q|Q) echo "stopped."; exit 0 ;;
    esac
}

ros() { run "$COMPOSE run --rm shell $*"; }

wbc_cid() { $COMPOSE --profile wbc ps -q --status running wbc 2>/dev/null | head -1; }
wbc_motion_on() {
    local cid; cid=$(wbc_cid)
    [ -n "$cid" ] && docker inspect --format '{{join .Config.Cmd " "}}' "$cid" 2>/dev/null | grep -q 'enable_motion:=true'
}

check_topics() {
    if [ "$PLAN" = 1 ]; then
        note "check in parallel (10 s): /tripod_camera/image_raw, .../compressed, /camera/color/image_raw, /localizer/robot_pose, /box_markers/box_pose, /object_detector/batt_pose"
        return 0
    fi
    $COMPOSE run --rm shell bash -c '
        topics=(
            "/tripod_camera/image_raw|tripod camera: TRIPOD_DEVICE_NAME in .env"
            "/tripod_camera/image_raw/compressed|tripod_compress service (stage 2)"
            "/camera/color/image_raw|head camera on PC2 (stage 1)"
            "/localizer/robot_pose|localizer: head camera must see floor marker 6"
            "/box_markers/box_pose|rim stickers: 2 readable from tripod camera"
            "/object_detector/batt_pose|second laptop: object_detector running, same ROS_DOMAIN_ID?"
        )
        tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
        for i in "${!topics[@]}"; do
            t=${topics[$i]%%|*}
            ( timeout 10 ros2 topic echo "$t" --once >/dev/null 2>&1 && echo ok > "$tmp/$i" || echo miss > "$tmp/$i" ) &
        done
        wait
        miss=0
        for i in "${!topics[@]}"; do
            t=${topics[$i]%%|*}; hint=${topics[$i]#*|}
            if [ "$(cat "$tmp/$i" 2>/dev/null)" = ok ]; then
                printf "    ok       %s\n" "$t"
            else
                printf "    MISSING  %s   (%s)\n" "$t" "$hint"
                miss=1
            fi
        done
        exit $miss
    '
}

say "Real-robot pipeline (compose: $COMPOSE)"
[ "$PLAN" = 1 ] && note "mode: PLAN ONLY (nothing executed)" || note "mode: LIVE (prompts before every physical motion step)"

# ---------------------------------------------------------------------------------------------- 0
say "0  Preflight"
addr=$(grep -E '^DDS_INTERFACE=' .env 2>/dev/null | tail -1 | cut -d= -f2)
note ".env DDS_INTERFACE = ${addr:-<not set>}"
if [ "$PLAN" = 0 ] && [ -n "${addr:-}" ] && command -v ip >/dev/null; then
    if ip -4 addr | grep -q "inet ${addr}/"; then note "ok: this computer has ${addr}"
    else note "WARNING: this computer has no address ${addr}: every node will fail at start"; fi
fi
note "Only ONE program may publish /lowcmd. Second laptop runs ONLY object_detector."

# ---------------------------------------------------------------------------------------------- 1
say "1  Head camera on PC2 (unitree@192.168.123.164)"
if ! run "tools/robot/head_camera.sh start"; then
    ask_continue "Head camera did not report started"
fi

# ---------------------------------------------------------------------------------------------- 2
say "2  Cameras, JPEG compressor, markers, localiser, box from rim stickers"
note "Services are named explicitly with --no-deps so a running wbc is never recreated."
if [ "$PLAN" = 0 ]; then
    # Clean up any leftover ad-hoc tripod_compress container from older runs.
    docker rm -f tripod_compress >/dev/null 2>&1 || true
fi
run "$COMPOSE --profile tripod --profile box_markers up -d --no-deps robot_description joint_states odometry lidar_restamp tripod_camera tripod_compress aruco_tripod aruco_head localizer box_markers"

# ---------------------------------------------------------------------------------------------- 3
say "3  Check topics (parallel, up to 10 s)"
if ! check_topics; then
    ask_continue "One or more topics are missing"
fi

# ---------------------------------------------------------------------------------------------- 4
say "4  Walking controller (wbc): stand and balance"
if [ "$PLAN" = 0 ] && [ -n "$(wbc_cid)" ]; then
    if wbc_motion_on; then
        note "wbc is already running with motion ON (left alone so the robot stays standing)."
        if ask_go "Call /wbc/activate? (skip if already balancing)"; then
            ros "ros2 service call /wbc/activate std_srvs/srv/Trigger"
        fi
    else
        note "WARNING: wbc is running in DRY-RUN mode (enable_motion=false) and cannot move the robot."
        if ask_go "Robot safe/hanging? Stop dry-run wbc, recreate with motion ON, and ramp to stance (/wbc/start)?"; then
            ros "ros2 service call /wbc/stop std_srvs/srv/Trigger"
            run "WBC_ENABLE_MOTION=true $COMPOSE --profile wbc up -d --no-deps --force-recreate wbc"
            sleep 3
            ros "ros2 service call /wbc/start std_srvs/srv/Trigger"
            note "Lower the gantry until both feet are flat (harness stays on)."
            if ask_go "Feet flat on the floor — activate balance policy (/wbc/activate)?"; then
                ros "ros2 service call /wbc/activate std_srvs/srv/Trigger"
            fi
        fi
    fi
else
    note "Before: stop any other /lowcmd controller; release Unitree built-in controller (L2+R2)."
    note "Robot HANGING on the gantry, feet off the ground."
    if ask_go "Start wbc (motion ON) and ramp to stance (/wbc/start)?"; then
        run "WBC_ENABLE_MOTION=true $COMPOSE --profile wbc up -d --no-deps wbc"
        [ "$PLAN" = 0 ] && sleep 3
        ros "ros2 service call /wbc/start std_srvs/srv/Trigger"
        note "Lower the gantry until both feet are flat (harness stays on)."
        if ask_go "Feet flat on the floor — activate balance policy (/wbc/activate)?"; then
            ros "ros2 service call /wbc/activate std_srvs/srv/Trigger"
        fi
    fi
fi
note "Keyboard teleop in another terminal:  $COMPOSE run --rm teleop"
note "Emergency damping:                    $COMPOSE run --rm shell ros2 service call /wbc/stop std_srvs/srv/Trigger"

# ---------------------------------------------------------------------------------------------- 5
say "5  Walk to the batt (floor marker 6, then square in front of nearest batt edge)"
run "WALK_ENABLE_MOTION=true $COMPOSE --profile walk up -d --no-deps walk_to_box"
note "Computing batt edge goal (no motion yet):"
ros "python3 /ws/tools/robot/go_to_batt.py --no-floor --dry-goal"
if ask_go "Goal looks right, 2 m around the robot is clear — walk now?"; then
    ros "python3 /ws/tools/robot/go_to_batt.py"
fi

# ---------------------------------------------------------------------------------------------- 6
say "6  Hands above the batt (Enter moves, Enter returns, Ctrl-C releases)"
note "First time: keep max_joint_speed 0.2 and gravity_ff_scale 0.0 in params.yaml."
note "Refuses if the batt centre is beyond reach (0.50 m ahead of torso)."
if ask_go "Nobody within arm reach — launch hands_above_batt?"; then
    run "ARM_ENABLE_MOTION=true $COMPOSE --profile arm run --rm hands_above_batt"
fi

# ---------------------------------------------------------------------------------------------- 7
say "7  Pick, carry, turn, place"
note "NOT PORTED yet (sim/isaac/pick_place.py; brief in TASK_displacement.md)."

say "Done."
note "Stop walking:   $COMPOSE run --rm shell ros2 service call /walk_to_box/stop std_srvs/srv/Trigger"
note "Damping:        $COMPOSE run --rm shell ros2 service call /wbc/stop std_srvs/srv/Trigger"
note "Stop walk node: $COMPOSE --profile walk stop walk_to_box   (do NOT stop wbc while the robot stands)"
