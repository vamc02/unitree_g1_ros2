#!/usr/bin/env bash
# The Isaac Sim pipeline on the real G1, stage by stage, from the MASTER laptop (the one without PyTorch).
#
#   tools/robot/real_pipeline.sh                 # print the plan, run nothing
#   tools/robot/real_pipeline.sh --go            # run stage by stage as a DRY RUN: nothing moves the robot
#   tools/robot/real_pipeline.sh --go --motion   # the same with the motion switches on (walking, arms)
#
# At every stage: Enter = run it, s = skip it, q = quit. Run from the repo root.
#
# What it covers (the sequence of sim/isaac/pipeline.py --place):
#   1 head camera   2 cameras, markers, localiser, box from the rim stickers   3 check the topics
#   4 walking controller (wbc): stand, balance   5 walk to the batt   6 hands above the batt
#   7 pick, carry, turn, place: NOT PORTED to the real robot yet (TASK_displacement.md)
#
# The batt pose comes from the second laptop (branch displacement_slave, object_detector on its GPU).
#
# Never tested as a whole. Stages 1-4 ran on the robot on 2026-11-29 by hand; the walk of stage 5 and
# stage 6 have not been watched on the robot. First run of anything that moves: robot on the gantry, one
# person at the remote, nobody within arm's reach.
#
# COMPOSE overrides how compose is called (default: the Jazzy image, as on the master laptop).
set -u

COMPOSE=${COMPOSE:-"docker compose -f compose.yaml -f compose.jazzy.yaml"}
GO=0
MOTION=false
for a in "$@"; do
    case "$a" in
        --go) GO=1 ;;
        --motion) MOTION=true ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "unknown option: $a (see --help)"; exit 2 ;;
    esac
done

if [ ! -f compose.yaml ] || [ ! -d tools/robot ]; then
    echo "Run this from the repo root (compose.yaml not found here)."
    exit 2
fi

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
note() { printf '    %s\n' "$*"; }

# run "command line": prints it; with --go also executes it
run() {
    printf '    $ %s\n' "$*"
    if [ "$GO" = 1 ]; then
        bash -c "$*"
        local rc=$?
        [ $rc -ne 0 ] && note "(exit code $rc)"
        return $rc
    fi
}

# stage "title": returns 0 to run the stage, 1 to skip it
stage() {
    say "$1"
    [ "$GO" = 1 ] || return 0
    local k
    read -r -p "    Enter = run, s = skip, q = quit: " k
    case "$k" in
        q|Q) echo "stopped."; exit 0 ;;
        s|S) note "skipped"; return 1 ;;
    esac
    return 0
}

# confirm "question": must type yes. Only asked with --go.
confirm() {
    [ "$GO" = 1 ] || { note "(asks: $1 -> type yes)"; return 0; }
    local k
    read -r -p "    $1 Type yes: " k
    [ "$k" = "yes" ]
}

ros() { run "$COMPOSE run --rm shell $*"; }

# topic "name": one message within 10 s?
topic() {
    if [ "$GO" != 1 ]; then note "check: one message on $1 within 10 s"; return 0; fi
    if $COMPOSE run --rm shell timeout 10 ros2 topic echo "$1" --once >/dev/null 2>&1; then
        note "ok       $1"
    else
        note "MISSING  $1   ($2)"
    fi
}

wbc_running() { $COMPOSE ps --status running --services 2>/dev/null | grep -qx wbc; }

say "Real-robot pipeline. compose: $COMPOSE"
if [ "$GO" = 1 ]; then
    note "mode: RUN, motion switches: $MOTION"
    [ "$MOTION" = true ] || note "dry run: walk_to_box and hands_above_batt only publish what they WOULD send"
else
    note "mode: PLAN ONLY, nothing is executed. Add --go to run."
fi

# ---------------------------------------------------------------------------------------------- 0
if stage "0  Preflight"; then
    addr=$(grep -E '^DDS_INTERFACE=' .env 2>/dev/null | tail -1 | cut -d= -f2)
    note ".env DDS_INTERFACE = ${addr:-<not set>}"
    if [ "$GO" = 1 ] && [ -n "${addr:-}" ] && command -v ip >/dev/null; then
        if ip -4 addr | grep -q "inet ${addr}/"; then note "ok: this computer has that address"
        else note "WARNING: this computer has no address ${addr}: every node will fail at start"; fi
    fi
    note "Only ONE program may publish /lowcmd. The other laptop must run ONLY object_detector."
    note "Robot on the gantry for the first run. One person at the remote."
fi

# ---------------------------------------------------------------------------------------------- 1
if stage "1  Head camera on the robot's PC2 (ssh to unitree@192.168.123.164)"; then
    run "tools/robot/head_camera.sh start"
fi

# ---------------------------------------------------------------------------------------------- 2
if stage "2  Robot model, odometry, tripod camera, ArUco, localiser, box from the rim stickers"; then
    note "Services are named one by one: a plain 'up' would recreate wbc and the robot would go limp."
    run "$COMPOSE --profile tripod --profile box_markers up -d --no-deps robot_description joint_states odometry lidar_restamp tripod_camera aruco_tripod aruco_head localizer box_markers"
    note "JPEG copy of the tripod image for the second laptop (raw 6 MB frames do not get through the network):"
    run "$COMPOSE run -d --rm --name tripod_compress shell python3 /ws/tools/robot/image_compress.py"
    note "(if it says the name tripod_compress is in use, it is already running)"
fi

# ---------------------------------------------------------------------------------------------- 3
if stage "3  Check the topics (10 s each)"; then
    topic /tripod_camera/image_raw      "tripod camera: TRIPOD_DEVICE_NAME in .env"
    topic /tripod_camera/image_raw/compressed "image_compress.py of stage 2: the second laptop reads this one"
    topic /camera/color/image_raw       "head camera: stage 1"
    topic /localizer/robot_pose         "localiser: head camera must see floor marker 6"
    topic /box_markers/box_pose         "rim stickers: two must be readable, camera 1.3-1.5 m from the box, looking down"
    topic /object_detector/batt_pose    "from the OTHER laptop: is object_detector running there, same ROS_DOMAIN_ID?"
    note "Without /object_detector/batt_pose stage 5 cannot find the batt."
fi

# ---------------------------------------------------------------------------------------------- 4
if stage "4  Walking controller (wbc): stand and balance"; then
    if [ "$GO" = 1 ] && wbc_running; then
        note "wbc is already running: left alone (restarting it puts the robot in damping)."
    else
        note "Before: stop any other controller; release Unitree's built-in one (debug mode, L2+R2)."
        note "Robot HANGING on the gantry, feet off the ground."
        if confirm "Robot hangs, nothing else publishes /lowcmd, start wbc (enable_motion=$MOTION)?"; then
            run "WBC_ENABLE_MOTION=$MOTION $COMPOSE --profile wbc up -d --no-deps wbc"
            [ "$GO" = 1 ] && sleep 3
            if confirm "Ramp to the stance and HOLD (/wbc/start)?"; then
                ros "ros2 service call /wbc/start std_srvs/srv/Trigger"
            fi
        else
            note "not started"
        fi
    fi
    note "Then lower the gantry until both feet are flat (harness stays on)."
    if confirm "Feet flat on the floor, policy on (/wbc/activate)?"; then
        ros "ros2 service call /wbc/activate std_srvs/srv/Trigger"
    else
        note "not activated (if wbc already balances, that is fine)"
    fi
    note "Keyboard walking at any time, from another terminal:  $COMPOSE run --rm teleop"
    note "Any teleop key stops walk_to_box. Damping:  ros2 service call /wbc/stop std_srvs/srv/Trigger"
fi

# ---------------------------------------------------------------------------------------------- 5
if stage "5  Walk to the batt (floor marker 6, then square in front of the nearest batt edge)"; then
    run "WALK_ENABLE_MOTION=$MOTION $COMPOSE --profile walk up -d --no-deps walk_to_box"
    note "Goal only, nothing walks:"
    ros "python3 /ws/tools/robot/go_to_batt.py --no-floor --dry-goal"
    if [ "$MOTION" = true ]; then
        if confirm "Goal looks right, 2 m around the robot is clear, walk now?"; then
            ros "python3 /ws/tools/robot/go_to_batt.py"
        else
            note "not walked"
        fi
    else
        note "dry run: no walk. With --motion the script asks, then runs go_to_batt.py."
        note "walk_to_box publishes /walk_to_box/cmd_vel_dry_run instead of /cmd_vel."
    fi
fi

# ---------------------------------------------------------------------------------------------- 6
if stage "6  Hands above the batt (Enter moves, Enter returns, Ctrl-C releases)"; then
    note "Never run on the robot. First time: max_joint_speed 0.2 and gravity_ff_scale 0.0 in params.yaml."
    note "The node refuses if the batt centre is further than its reach (0.50 m ahead of the torso)."
    if [ "$MOTION" = true ]; then
        if confirm "Nobody within arm reach, move the arms?"; then
            run "ARM_ENABLE_MOTION=true $COMPOSE --profile arm run --rm hands_above_batt"
        else
            note "not moved"
        fi
    else
        run "$COMPOSE --profile arm run --rm hands_above_batt"
    fi
fi

# ---------------------------------------------------------------------------------------------- 7
say "7  Pick, carry, turn, place"
note "NOT PORTED. The simulation's sequence is sim/isaac/pick_place.py; there is no real-robot node yet."
note "The grip is planned as 5 cm keyboard steps: TASK_displacement.md (branch displacement)."
note "A force-limited grip is briefed on branch force: TASK_force.md."

say "Done."
note "Stop walking:        $COMPOSE run --rm shell ros2 service call /walk_to_box/stop std_srvs/srv/Trigger"
note "Robot to damping:    $COMPOSE run --rm shell ros2 service call /wbc/stop std_srvs/srv/Trigger"
note "Stop the nodes:      $COMPOSE --profile walk stop walk_to_box   (do NOT stop wbc while the robot stands)"
