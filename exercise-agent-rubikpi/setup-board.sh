#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
[[ $(uname -m) == aarch64 ]] || { echo 'Run on the destination Rubik Pi.'; exit 1; }
source /etc/os-release
[[ "$VERSION_ID" == 24.04 ]] || { echo 'Ubuntu 24.04 required.'; exit 1; }
if ! command -v docker >/dev/null || ! sudo docker compose version >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends docker.io docker-compose-v2
fi
sudo systemctl enable --now docker
python3 prepare_host.py
mkdir -p state/runtime state/data state/logs
if [[ ! -f state/.initialized ]]; then
  cp -a seed-runtime/. state/runtime/
  touch state/.initialized
fi
installed=$(sudo docker image inspect -f '{{.Id}}' exercise-agent:rubikpi-20261129 2>/dev/null || true)
expected=$(cat image-id.txt 2>/dev/null || true)
if [[ -z "$installed" || ( -n "$expected" && "$installed" != "$expected" ) ]]; then
  if [[ -f image.tar ]]; then sudo docker load -i image.tar
  else sudo docker build -t exercise-agent:rubikpi-20261129 .
  fi
fi
if [[ -n "$expected" ]]; then
  [[ $(sudo docker image inspect -f '{{.Id}}' exercise-agent:rubikpi-20261129) == "$expected" ]] || {
    echo 'Image ID differs from the validated release.'; exit 1;
  }
fi
echo 'Prepared. Next: sudo python3 install_camera.py, then ./run.sh up -d'
echo 'The saved stereo calibration is retained. The old floor plane is archived, not activated.'
