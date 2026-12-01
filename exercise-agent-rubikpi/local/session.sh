#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

case "${1:-}" in
    start)
        sudo -v
        sudo systemctl start exercise-camera.service
        ./run.sh up -d --wait
        systemctl --user start exercise-agent-tailscale.socket
        ;;
    stop)
        sudo -v
        systemctl --user stop exercise-agent-tailscale.socket
        ./run.sh stop --timeout 30 app llm
        sudo systemctl disable --now exercise-camera.service
        ;;
    *)
        printf 'Usage: bash %s {start|stop}\n' "$0" >&2
        exit 2
        ;;
esac
