#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

case "${1:-}" in
    start)
        sudo -v
        app_was_running=false
        if curl -fsS --max-time 2 http://127.0.0.1:8090/health >/dev/null 2>&1; then
            app_was_running=true
        fi
        systemctl --user link "$PWD/local/exercise-agent-voice.socket" \
            "$PWD/local/exercise-agent-voice@.service" "$PWD/local/exercise-agent-lcd.service" \
            "$PWD/local/exercise-agent-music.service" "$PWD/local/exercise-agent-consult-prefill.service"
        if systemctl --user is-active --quiet exercise-agent-headset.service; then
            systemctl --user stop exercise-agent-headset.service
        fi
        camera_program=/opt/exercise-agent-camera/camera.py
        camera_dropin=/etc/systemd/system/exercise-camera.service.d/95-standby.conf
        if ! cmp -s camera/camera.py "$camera_program" ||
            ! cmp -s local/exercise-camera-standby.conf "$camera_dropin"; then
            sudo install -D -m 0644 camera/camera.py "$camera_program"
            sudo install -D -m 0644 local/exercise-camera-standby.conf "$camera_dropin"
            sudo systemctl daemon-reload
            sudo systemctl restart exercise-camera.service
        else
            sudo systemctl start exercise-camera.service
        fi
        ./run.sh up -d --wait
        if ! systemctl --user start exercise-agent-lcd.service; then
            systemctl --user stop exercise-agent-lcd.service || true
            if [[ "$app_was_running" == false ]]; then
                ./run.sh stop --timeout 30 app llm || true
                sudo systemctl stop exercise-camera.service || true
            fi
            echo 'LCD startup failed. See journalctl --user -u exercise-agent-lcd.service.' >&2
            exit 1
        fi
        systemctl --user start exercise-agent-voice.socket exercise-agent-tailscale.socket exercise-agent-music.service \
            exercise-agent-consult-prefill.service
        echo 'Exercise app and LCD ready. Hold Space in the browser to speak.'
        ;;
    stop)
        sudo -v
        if systemctl --user cat exercise-agent-lcd.service >/dev/null 2>&1; then
            systemctl --user stop exercise-agent-lcd.service
        fi
        if systemctl --user is-active --quiet exercise-agent-music.service; then
            systemctl --user stop exercise-agent-music.service
        fi
        systemctl --user stop exercise-agent-tailscale.socket
        if systemctl --user is-active --quiet exercise-agent-voice.socket; then
            systemctl --user stop exercise-agent-voice.socket
        fi
        systemctl --user stop 'exercise-agent-voice@*.service'
        ./run.sh stop --timeout 30 app llm
        sudo systemctl disable --now exercise-camera.service
        ;;
    *)
        printf 'Usage: bash %s {start|stop}\n' "$0" >&2
        exit 2
        ;;
esac
