FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 \
    LD_LIBRARY_PATH=/host-gpu:/home/ubuntu/exercise_agent/runtime/qnn/lib \
    ADSP_LIBRARY_PATH=/home/ubuntu/exercise_agent/runtime/qnn/dsp
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv libgomp1 libglib2.0-0t64 libegl1 libgles2 libgbm1 \
    libdrm2 libexpat1 libssl3t64 libstdc++6 ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /home/ubuntu/exercise_agent
COPY payload/ ./
COPY licenses/ ./licenses/
COPY container_app.py smoke.py ./deployment/
RUN apt-get update && apt-get install -y --no-install-recommends ocl-icd-libopencl1 \
    && rm -rf /var/lib/apt/lists/*
CMD [".venv/bin/python", "deployment/container_app.py"]
