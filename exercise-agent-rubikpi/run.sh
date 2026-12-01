#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec sudo --preserve-env=APP_HOST,APP_PORT docker compose -f compose.yaml -f compose.hardware.json "$@"
