#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${PACKAGE_DIR}/.runtime"
PYTHON_DEPS="${RUNTIME_DIR}/python"
WHISPER_DIR="${RUNTIME_DIR}/whisper.cpp"
MODEL_NAME="${STT_MODEL_NAME:-base.en}"
FAST_MODEL_NAME="${STT_FAST_MODEL_NAME:-base.en-q5_1}"
JOBS="${BUILD_JOBS:-4}"
WHISPER_COMMIT="${WHISPER_COMMIT:-c1a24047871444999b79f5e8612828f45881ae12}"

for command in git python3 ffmpeg gcc g++; do
    if ! command -v "${command}" >/dev/null 2>&1; then
        echo "Missing required command: ${command}" >&2
        exit 1
    fi
done

mkdir -p "${PYTHON_DEPS}"
python3 -m pip install --upgrade --target "${PYTHON_DEPS}" -r "${PACKAGE_DIR}/requirements.txt"
export PYTHONPATH="${PYTHON_DEPS}${PYTHONPATH:+:${PYTHONPATH}}"
if command -v cmake >/dev/null 2>&1; then
    CMAKE_COMMAND=("$(command -v cmake)")
else
    python3 -m pip install --upgrade --target "${PYTHON_DEPS}" "cmake>=3.20,<5"
    CMAKE_COMMAND=(python3 -m cmake)
fi

mkdir -p "${RUNTIME_DIR}/models"
if [[ ! -d "${WHISPER_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "${WHISPER_DIR}"
fi
if ! git -C "${WHISPER_DIR}" cat-file -e "${WHISPER_COMMIT}^{commit}" 2>/dev/null; then
    git -C "${WHISPER_DIR}" fetch --depth 1 origin "${WHISPER_COMMIT}"
fi
git -C "${WHISPER_DIR}" checkout --detach "${WHISPER_COMMIT}"

"${CMAKE_COMMAND[@]}" -S "${WHISPER_DIR}" -B "${WHISPER_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DWHISPER_BUILD_TESTS=OFF \
    -DWHISPER_BUILD_SERVER=ON \
    -DGGML_NATIVE=ON
"${CMAKE_COMMAND[@]}" --build "${WHISPER_DIR}/build" --config Release \
    --target whisper-cli whisper-server -j "${JOBS}"

MODEL_PATH="${RUNTIME_DIR}/models/ggml-${MODEL_NAME}.bin"
if [[ ! -s "${MODEL_PATH}" ]]; then
    bash "${WHISPER_DIR}/models/download-ggml-model.sh" "${MODEL_NAME}" "${RUNTIME_DIR}/models"
fi

FAST_MODEL_PATH="${RUNTIME_DIR}/models/ggml-${FAST_MODEL_NAME}.bin"
if [[ ! -s "${FAST_MODEL_PATH}" ]]; then
    bash "${WHISPER_DIR}/models/download-ggml-model.sh" "${FAST_MODEL_NAME}" "${RUNTIME_DIR}/models"
fi

# Rubik Pi 3 exposes ARMv8.2 FP16 and dot-product instructions. The generic
# native probe misses them on this image, so keep a separate tuned server.
"${CMAKE_COMMAND[@]}" -S "${WHISPER_DIR}" -B "${WHISPER_DIR}/build-fast" \
    -DCMAKE_BUILD_TYPE=Release \
    -DWHISPER_BUILD_TESTS=OFF \
    -DWHISPER_BUILD_SERVER=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
"${CMAKE_COMMAND[@]}" --build "${WHISPER_DIR}/build-fast" --config Release \
    --target whisper-server -j "${JOBS}"

echo
echo "Setup complete. Run:"
echo "  cd $(dirname "${PACKAGE_DIR}")"
echo "  ${PACKAGE_DIR}/run.sh doctor"
