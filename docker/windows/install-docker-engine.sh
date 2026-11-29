#!/bin/bash
# Installs Docker Engine (docker-ce) inside a WSL 2 Ubuntu distribution, next to Docker Desktop, without
# touching Docker Desktop. Run inside the distribution as root:
#
#   sudo bash docker/windows/install-docker-engine.sh          # engine + compose + buildx
#   sudo bash docker/windows/install-docker-engine.sh --gpu    # ... + NVIDIA container toolkit (--gpus / compose GPU)
#
# Why a second engine: Docker Desktop's engine runs in its own network namespace, so `network_mode: host`
# there is not the laptop's network. This engine runs in the distribution itself; with WSL's mirrored
# networking its host network is the Windows adapters, including the Ethernet cable to the G1.
#
# How it coexists with Docker Desktop's WSL integration (which owns /usr/bin/docker and /var/run/docker.sock):
#   socket       /run/docker-ce.sock              (Desktop keeps /var/run/docker.sock)
#   exec-root    /run/docker-ce, pidfile /run/docker-ce.pid
#   CLI          /usr/libexec/docker-ce/docker   (dpkg-divert; /usr/bin/docker stays Desktop's symlink)
#   CLI config   ~/.docker-wsl-engine            (own plugins and credentials; ~/.docker stays Desktop's)
#   command      wsl-docker                      (/usr/local/bin; = docker pointed at this engine)
# Undo with docker/windows/uninstall-docker-engine.sh.
set -euo pipefail

GPU=0
[[ "${1:-}" == "--gpu" ]] && GPU=1
[[ $EUID -eq 0 ]] || { echo "run as root (sudo)"; exit 1; }
[[ "$(ps -p 1 -o comm=)" == "systemd" ]] || { echo "systemd is not PID 1: add [boot] systemd=true to /etc/wsl.conf and restart WSL"; exit 1; }

SOCK=/run/docker-ce.sock
CLI_DIR=/usr/libexec/docker-ce
. /etc/os-release

echo "== Docker apt repository"
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list

echo "== keep /usr/bin/docker for Docker Desktop (divert the docker-ce CLI)"
mkdir -p "${CLI_DIR}"
dpkg-divert --local --divert "${CLI_DIR}/docker" --add /usr/bin/docker >/dev/null

echo "== engine configuration (before the packages, so the engine never starts on Desktop's socket)"
mkdir -p /etc/docker /etc/systemd/system/docker.socket.d
[[ -f /etc/docker/daemon.json ]] || cat > /etc/docker/daemon.json <<'EOF'
{
  "exec-root": "/run/docker-ce",
  "pidfile": "/run/docker-ce.pid"
}
EOF
cat > /etc/systemd/system/docker.socket.d/wsl-engine.conf <<EOF
# Docker Desktop's WSL integration owns /var/run/docker.sock; this engine listens here instead.
[Socket]
ListenStream=
ListenStream=${SOCK}
SocketGroup=docker
EOF
systemctl daemon-reload

echo "== packages"
printf '#!/bin/sh\nexit 101\n' > /usr/sbin/policy-rc.d && chmod +x /usr/sbin/policy-rc.d   # no auto-start during install
trap 'rm -f /usr/sbin/policy-rc.d' EXIT
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y \
    docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
rm -f /usr/sbin/policy-rc.d

if [[ $GPU -eq 1 ]]; then
    echo "== NVIDIA container toolkit"
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker --config=/etc/docker/daemon.json
fi

echo "== start"
systemctl daemon-reload
systemctl enable containerd.service docker.socket docker.service >/dev/null 2>&1
systemctl restart containerd.service
systemctl restart docker.socket docker.service

echo "== wsl-docker command"
cat > /usr/local/bin/wsl-docker <<EOF
#!/bin/sh
# docker CLI for the Docker Engine inside this WSL distribution (not Docker Desktop).
# Same commands as docker:  wsl-docker compose --env-file sim.env up
export DOCKER_HOST=unix://${SOCK}
export DOCKER_CONFIG="\${WSL_DOCKER_CONFIG:-\${HOME}/.docker-wsl-engine}"
if [ ! -d "\${DOCKER_CONFIG}/cli-plugins" ]; then
    mkdir -p "\${DOCKER_CONFIG}/cli-plugins"
    for p in /usr/libexec/docker/cli-plugins/docker-*; do ln -sf "\$p" "\${DOCKER_CONFIG}/cli-plugins/"; done
    [ -f "\${DOCKER_CONFIG}/config.json" ] || echo '{}' > "\${DOCKER_CONFIG}/config.json"
fi
exec ${CLI_DIR}/docker "\$@"
EOF
chmod 0755 /usr/local/bin/wsl-docker

echo "== check"
wsl-docker version --format 'engine {{.Server.Version}} on {{.Server.Os}}, client {{.Client.Version}}'
wsl-docker compose version
wsl-docker info --format 'runtimes: {{range $k, $v := .Runtimes}}{{$k}} {{end}}'
if [[ -L /usr/bin/docker ]]; then
    echo "Docker Desktop CLI untouched: /usr/bin/docker -> $(readlink /usr/bin/docker)"
fi
echo "Done. Use 'wsl-docker' (or DOCKER_HOST=unix://${SOCK} docker) for this engine; 'docker' stays Docker Desktop."
