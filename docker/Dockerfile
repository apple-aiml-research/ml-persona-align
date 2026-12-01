#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# GPU image for the benchmark: the package with its pinned model stack (vLLM, torch,
# transformers, peft), and the benchmark data unzipped into /app/data.
#
# Requires the NVIDIA Container Toolkit at runtime (`docker run --gpus all ...`). The same image
# runs the benchmark and serves the simulated user and the judge with `vllm serve`. See
# docker/README.md.
#
#   docker build -f docker/Dockerfile -t persona-align .
FROM nvidia/cuda:13.0.3-runtime-ubuntu24.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv python3-dev build-essential git unzip \
    && rm -rf /var/lib/apt/lists/*

# A venv avoids conflicts with the distro-managed Python packages.
RUN python3 -m venv /opt/venv

COPY . /app

RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install -e . \
    && unzip -o persona_align_data.zip

CMD ["bash"]
