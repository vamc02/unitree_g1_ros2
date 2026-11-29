# Running this repo on a Windows 11 laptop

The repo is written for a Linux laptop: every container uses `network_mode: host`, and CycloneDDS binds to
the laptop's address on the G1 network (`192.168.123.99`). On Windows that only works with **Docker Engine
installed inside a WSL 2 distribution** (not Docker Desktop's engine) plus **WSL mirrored networking**:

| | Docker Desktop's engine | Docker Engine in WSL (this guide) |
|---|---|---|
| Where it runs | its own VM namespace in the `docker-desktop` distribution | the Ubuntu distribution itself |
| `network_mode: host` is | Docker Desktop's VM network, not the laptop's | the WSL network; with mirrored mode = the Windows adapters |
| Reaches the robot | no | yes (after the one-time switch-over below) |

Both engines live side by side. `docker` (in Windows and in Ubuntu) stays Docker Desktop; **`wsl-docker`**
(in Ubuntu) is the engine for this repo. Images are separate: build them with `wsl-docker`.

## 1. Install the engine (once, no admin rights on Windows, no WSL restart)

Needs a WSL 2 Ubuntu distribution with systemd (`/etc/wsl.conf`: `[boot]` `systemd=true`). In Ubuntu, from the repo:

```bash
sudo bash docker/windows/install-docker-engine.sh --gpu     # --gpu adds the NVIDIA container toolkit
```

What it does, and why it does not disturb Docker Desktop's WSL integration (which owns `/usr/bin/docker` and
`/var/run/docker.sock` in the distribution):

| Item | Value |
|---|---|
| Packages | `docker-ce`, `docker-ce-cli`, `containerd.io`, `docker-buildx-plugin`, `docker-compose-plugin` (Docker's apt repo); with `--gpu` `nvidia-container-toolkit` (NVIDIA's apt repo) |
| Socket | `/run/docker-ce.sock` (systemd drop-in `/etc/systemd/system/docker.socket.d/wsl-engine.conf`) |
| Engine state | `/etc/docker/daemon.json` (`exec-root /run/docker-ce`, `pidfile /run/docker-ce.pid`, nvidia runtime), data in `/var/lib/docker` |
| CLI | `/usr/libexec/docker-ce/docker` via `dpkg-divert`, so `/usr/bin/docker` stays Docker Desktop's symlink |
| `wsl-docker` | `/usr/local/bin/wsl-docker` = that CLI with `DOCKER_HOST=unix:///run/docker-ce.sock` and its own config dir `~/.docker-wsl-engine` (own compose/buildx plugins, no Docker Desktop credential helper) |
| Services | `containerd`, `docker.socket`, `docker.service` enabled: the engine starts with the distribution |

Undo: `sudo bash docker/windows/uninstall-docker-engine.sh` (`--purge` also deletes images).

Alternative to `wsl-docker`: `DOCKER_HOST=unix:///run/docker-ce.sock docker ...` (Docker Desktop's CLI, same engine).

## 2. Build and desk test (works now, no robot needed)

Open Ubuntu (`wsl -d Ubuntu-22.04`) and go to the Windows checkout:

```bash
cd /mnt/c/Users/<you>/Repositories/unitree_g1_ros2
wsl-docker compose build                                    # runtime image, ~4 min the first time
wsl-docker compose --profile detection build object_detector   # GPU image (PyTorch, several GB download)

wsl-docker compose --env-file sim.env up -d
wsl-docker compose --env-file sim.env run --rm shell ros2 topic echo /localizer/robot_pose --once
wsl-docker compose --env-file sim.env run --rm shell \
    ros2 param set /synthetic_camera torso_in_table "[0.9, 2.3, -0.05, -95.0]"
wsl-docker compose --env-file sim.env down

wsl-docker compose run --rm shell bash -c "cd /ws && colcon test --packages-select g1_localization g1_robot && colcon test-result --verbose"
```

Every command in the main [README](../../README.md) works the same with `docker` replaced by `wsl-docker`.
Building straight from `/mnt/c` is fine (the build context is small); the config mount
`./src/g1_bringup/config:/config` also works from there.

GPU check: `wsl-docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L`.

**Line endings.** `.gitattributes` makes every text file LF in every checkout (Windows `core.autocrlf=true`
would otherwise give CRLF, and a CRLF `docker/entrypoint.sh` fails in the container). Files checked out before
`.gitattributes` existed may still be CRLF in your working tree; the images build anyway, but to convert them
(only when you have no uncommitted changes): `git rm -r --cached -q . && git reset --hard`.

## 3. Robot connection: one-time switch-over

Mirrored networking is a global WSL setting. Switching it on needs `wsl --shutdown`, which **stops Docker
Desktop and every WSL distribution** (and anything running in them). Pick a moment when that is fine.

1. Plug in the Ethernet adapter (Windows currently lists no wired adapter on this laptop, so probably a USB adapter or dock) and find its name:
   `Get-NetAdapter -Physical`.
2. PowerShell **as administrator**, in the repo directory:
   ```powershell
   powershell -ExecutionPolicy Bypass -File docker\windows\enable-robot-network.ps1 -AdapterName "Ethernet 5"
   ```
   - writes `%USERPROFILE%\.wslconfig` `[wsl2] networkingMode=mirrored` (an existing file is backed up to `.wslconfig.g1-backup`),
   - allows inbound traffic from `192.168.123.0/24` in the Hyper-V firewall (which filters WSL traffic; WSL's VM creator id `{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}`) and in Windows Defender Firewall,
   - sets the adapter to `192.168.123.99/24`, no gateway (leave out `-AdapterName` to set it yourself).
3. `wsl --shutdown` (or run step 2 with `-RestartWsl`), then start Docker Desktop again and open Ubuntu.
4. Robot on, cable in, in Ubuntu from the repo: `bash docker/windows/check-robot.sh`.
5. Run as on Linux: `wsl-docker compose up -d` (see the main README, "Run on the robot").

Undo: `docker\windows\disable-robot-network.ps1` as administrator, then `wsl --shutdown`.

**Side effects of mirrored mode**
- Windows and WSL share `localhost` and the port space: a Linux program cannot bind a port Windows already
  uses (`[experimental] ignoredPorts` in `.wslconfig` lifts that per port). The DDS ports (7400+) are normally free.
- WSL sees all Windows adapters (Wi-Fi, VPN). The robot nodes bind to `192.168.123.99` only, so ROS traffic
  stays on the cable; the desk test stays on `lo`.
- Docker Desktop keeps working, but Docker Desktop's own containers still do not get host networking.
  One report: Docker Desktop 4.40–4.41 could not pull images with mirrored mode **and** a Windows system proxy
  (forums.docker.com, thread 148344). This laptop has no system proxy set.
- Reports exist of WSL VM instability and of interfaces disappearing in mirrored mode (microsoft/WSL issues
  #11002, #40363). If that happens, `disable-robot-network.ps1` returns to NAT mode.

### Expected output of `check-robot.sh`

```
== 1. WSL networking
PASS  WSL networking mode: mirrored
PASS  192.168.123.99 is on eth1 in WSL
PASS  eth1 has the MULTICAST flag
== 2. Robot reachable
PASS  ping 192.168.123.161
PASS  ping 192.168.123.164
== 3. Docker Engine in WSL
PASS  wsl-docker engine running
PASS  image unitree_g1_ros2:latest present
PASS  a network_mode:host container sees 192.168.123.99
== 4. ROS 2 over DDS (domain 0, interface 192.168.123.99)
        topics: 40
           /lowstate
           ...
        lowstate_msgs_in_6s: 2900          (any number > 0 passes)
PASS  /lowstate arrives with multicast discovery (2900 messages in 6 s)

All checks passed: start the pipeline with  wsl-docker compose up -d
```

(`.161` may not answer ping on every firmware; `/lowstate` is the check that matters.)

### If the check fails

| Failing step | Meaning | What to do |
|---|---|---|
| networking mode `nat` | switch-over not done or WSL not restarted | step 2 and 3 above |
| `192.168.123.99` not in WSL | adapter unplugged, address not set, or not mirrored | `Get-NetIPAddress -IPAddress 192.168.123.99` in Windows; `ip -br addr` in Ubuntu |
| ping fails | cable/robot, or firewall | robot booted? Same subnet? Rules `G1-robot-network-WSL-in` present (`Get-NetFirewallHyperVRule -Name G1*`)? |
| container does not see the address | engine is not the WSL one | use `wsl-docker`, not `docker` |
| no `/lowstate` with multicast, but with peers | multicast does not cross the Windows/WSL boundary | add `DDS_PEERS=192.168.123.161,192.168.123.164` to `.env` (or export it before `wsl-docker compose up`) |
| no `/lowstate` at all | discovery blocked both ways | see "Fallback" below |

**Fallback: pass the USB Ethernet adapter straight into WSL.** Instead of mirrored mode, give the adapter to
Linux with usbipd-win (section 4). WSL then owns it as a native interface (`ip link`), multicast behaves as on
a Linux laptop, and Windows firewalls are out of the path. Set the address in Ubuntu:
`sudo ip addr add 192.168.123.99/24 dev <iface> && sudo ip link set <iface> up`. The WSL kernel
(6.6.87.2) has drivers for ASIX AX88179 and CDC-Ethernet adapters, **not** for Realtek RTL8152/8153
(`r8152`), the chip in many cheap USB adapters; check with `lsusb` after attaching. This works in NAT mode
too, so mirrored mode is not needed for it.

`DDS_PEERS` adds CycloneDDS unicast discovery peers (`docker/entrypoint.sh`). It helps when our multicast does
not reach the robot; it cannot fix inbound traffic blocked by a firewall. The G1's addresses: development
computer (PC2, Jetson) `192.168.123.164` (Unitree's `xr_teleoperate` README), motion-control computer
`192.168.123.161` (Unitree's G1 developer docs as quoted by community guides; not open to users). `/lowstate` comes from the motion computer.

## 4. Tripod webcam (USB) in WSL

WSL has no direct USB access; [usbipd-win](https://github.com/dorssel/usbipd-win) forwards a USB device to it.

1. Once, PowerShell as administrator: `winget install --exact dorssel.usbipd-win`, then
   `usbipd list` (note the webcam's BUSID, e.g. `2-1`) and `usbipd bind --busid 2-1`.
2. Each time (normal PowerShell): `usbipd attach --wsl --busid 2-1` (`--auto-attach` re-attaches after re-plugging).
   While attached, Windows cannot use the camera.
3. In Ubuntu: `sudo modprobe uvcvideo` (the module ships with the WSL kernel), then `ls /dev/video*`.
4. `.env` names the camera by its Linux by-path, which differs here. Override it for the session:
   `TRIPOD_DEVICE=/dev/video0 wsl-docker compose up -d` (or `ls -l /dev/v4l/by-path/` for a stable name).

USB/IP adds latency and bandwidth limits: if 1080p frames drop, lower `tripod_camera.fps` or the resolution in
`src/g1_bringup/config/params.yaml`.
