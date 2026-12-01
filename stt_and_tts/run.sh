#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${PACKAGE_DIR}")"
PYTHON_DEPS="${PACKAGE_DIR}/.runtime/python"
if [[ ! -d "${PYTHON_DEPS}/edge_tts" ]]; then
    echo "Runtime is not installed. Run ${PACKAGE_DIR}/setup.sh first." >&2
    exit 1
fi
export PYTHONPATH="${PYTHON_DEPS}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_DIR}"
exec python3 -m stt_and_tts "$@"
