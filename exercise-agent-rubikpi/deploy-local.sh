#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

if (( EUID == 0 )); then
    echo 'Run this script as ubuntu. It requests sudo where needed.' >&2
    exit 1
fi
sudo -v

app_listeners=$(sudo ss -H -ltnp '( sport = :8081 or sport = :8090 )')
if [[ -n "$app_listeners" ]]; then
    printf 'Ports 8081 or 8090 are in use:\n%s\n' "$app_listeners" >&2
    exit 1
fi

./setup-board.sh

if ! systemctl is-active --quiet exercise-camera; then
    camera_listener=$(sudo ss -H -ltnp 'sport = :8080')
    if [[ -n "$camera_listener" ]]; then
        printf 'Port 8080 is in use:\n%s\n' "$camera_listener" >&2
        exit 1
    fi

    cam_server_pid=$(systemctl show cam-server --property=MainPID --value)
    camera_pids=$(sudo lsof -t -- /dev/video0 /dev/video1 /dev/media1 /dev/media2 || [[ $? == 1 ]])
    while IFS= read -r pid; do
        if [[ -n "$pid" && "$pid" != "$cam_server_pid" ]]; then
            ps -p "$pid" -o pid,user,comm >&2
            echo 'An existing process is using the camera. Camera installation stopped.' >&2
            exit 1
        fi
    done <<< "$camera_pids"
    camera_connections=$(sudo ss -H -xapn state established)
    if grep -E '/run/cam_server/|le_cam_(socket|client)' <<< "$camera_connections"; then
        echo 'An existing client is connected to cam-server. Camera installation stopped.' >&2
        exit 1
    fi

    sudo python3 install_camera.py
fi

python3 - <<'PY'
import json
import time
from urllib.error import URLError
from urllib.request import urlopen

previous = None
deadline = time.monotonic() + 45
while time.monotonic() < deadline:
    try:
        with urlopen('http://127.0.0.1:8080/status.json', timeout=2) as response:
            status = json.load(response)
        if status.get('standby'):
            with urlopen('http://127.0.0.1:8080/photo.jpg', timeout=3) as response:
                response.read()
    except (OSError, URLError, ValueError):
        previous = None
    else:
        live = {camera['id']: camera['sequence'] for camera in status['cameras'] if camera['live']}
        if set(live) == {0, 1} and (status['width'], status['height']) == (1280, 720):
            if previous and all(live[channel] > previous[channel] for channel in live):
                print(json.dumps(status))
                break
            previous = live
        else:
            previous = None
    time.sleep(1)
else:
    raise SystemExit('Both 1280x720 camera streams did not produce advancing frames within 45 seconds.')
PY

./run.sh run --rm --no-deps app .venv/bin/python deployment/smoke.py 2>&1 | tee -a state/logs/board-smoke.log
./run.sh up -d
./run.sh ps
