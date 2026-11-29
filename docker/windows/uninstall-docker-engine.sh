#!/bin/bash
# Removes what install-docker-engine.sh added. Docker Desktop's integration (/usr/bin/docker,
# /var/run/docker.sock, ~/.docker) is not touched. Run inside the WSL distribution as root:
#
#   sudo bash docker/windows/uninstall-docker-engine.sh            # keeps images and volumes (/var/lib/docker)
#   sudo bash docker/windows/uninstall-docker-engine.sh --purge    # also deletes them
set -uo pipefail
[[ $EUID -eq 0 ]] || { echo "run as root (sudo)"; exit 1; }

systemctl disable --now docker.service docker.socket containerd.service 2>/dev/null
DEBIAN_FRONTEND=noninteractive apt-get purge -y \
    docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin docker-ce-rootless-extras \
    nvidia-container-toolkit nvidia-container-toolkit-base libnvidia-container-tools libnvidia-container1
apt-get autoremove -y

# Only removes the diversion; Docker Desktop's /usr/bin/docker symlink stays where it is.
dpkg-divert --local --remove /usr/bin/docker 2>/dev/null
rmdir /usr/libexec/docker-ce 2>/dev/null

rm -f /usr/local/bin/wsl-docker \
      /etc/systemd/system/docker.socket.d/wsl-engine.conf \
      /etc/apt/sources.list.d/docker.list /etc/apt/keyrings/docker.asc \
      /etc/apt/sources.list.d/nvidia-container-toolkit.list /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
      /etc/docker/daemon.json
rmdir /etc/systemd/system/docker.socket.d /etc/docker 2>/dev/null
systemctl daemon-reload
rm -rf "${HOME}/.docker-wsl-engine"

if [[ "${1:-}" == "--purge" ]]; then
    rm -rf /var/lib/docker /var/lib/containerd
fi
echo "Docker Engine removed. 'docker' (Docker Desktop) is unchanged."
