# ctranslate2 >= 4.5 (pulled in by faster-whisper) needs cuDNN 9
# see https://github.com/runpod-workers/worker-faster_whisper/pull/44
# CUDA 12.8+ is required to run on Blackwell GPUs (RTX 5090, RTX PRO 4500/6000, B200).
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

# Remove any third-party apt sources to avoid issues with expiring keys.
RUN rm -f /etc/apt/sources.list.d/*.list

# Set shell and noninteractive environment variables
SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
ENV SHELL=/bin/bash

# Set working directory
WORKDIR /

# Update and upgrade the system packages
RUN apt-get update -y && \
    apt-get upgrade -y && \
    apt-get install --yes --no-install-recommends sudo ca-certificates git wget curl bash libgl1 libx11-6 software-properties-common ffmpeg build-essential -y &&\
    apt-get autoremove -y && \
    apt-get clean -y && \
    rm -rf /var/lib/apt/lists/*

# Install Python 3.10
RUN apt-get update -y && \
    apt-get install python3.10 python3.10-dev python3.10-venv python3-pip -y --no-install-recommends && \
    ln -s /usr/bin/python3.10 /usr/bin/python && \
    rm -f /usr/bin/python3 && \
    ln -s /usr/bin/python3.10 /usr/bin/python3 && \
    apt-get autoremove -y && \
    apt-get clean -y && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies. The speech filter on the GPU (vad_device: cuda) needs onnxruntime's
# GPU build in place of the CPU one faster-whisper pulls in. 1.23.2 is the last release for
# Python 3.10 (the CPU package resolves to the same version here).
COPY builder/requirements.txt /requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install huggingface_hub[hf_xet] && \
    pip install -r /requirements.txt --no-cache-dir && \
    pip uninstall -y onnxruntime && \
    pip install onnxruntime-gpu==1.23.2 --no-cache-dir

# Keep pyannote from sending usage telemetry.
ENV PYANNOTE_METRICS_ENABLED=0

# Copy and run script to fetch models
COPY builder/fetch_models.py /fetch_models.py
RUN python /fetch_models.py && \
    rm /fetch_models.py

# Speaker diarization model, vendored in the repo (see models/README.md)
COPY models /models

# Models are baked into the image above; never contact the Hugging Face Hub at runtime
# (skips the per-load revision lookup and prevents any surprise re-download).
ENV HF_HUB_OFFLINE=1

# Copy handler and other code
COPY src .

# test input that will be used when the container runs outside of runpod
COPY test_input.json .

# Set default command
CMD python -u /rp_handler.py
