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
# Docker's containerd store reports the manifest digest, the classic store the config digest.
tag=exercise-agent:rubikpi-20261129
manifest_id=$(cat image-id.txt)
config_id=$(cat image-config-id.txt)
matches_image() {
  local current
  current=$(sudo docker image inspect -f '{{.Id}}' "$tag" 2>/dev/null) || return 1
  [[ "$current" == "$manifest_id" || "$current" == "$config_id" ]]
}
if ! matches_image; then
  sudo docker load -i image.tar
  if ! matches_image; then
    echo 'Loaded image ID differs from both release digests.' >&2
    exit 1
  fi
fi
echo 'Prepared. Next: install the host camera, then start the session as described in the manual.'
