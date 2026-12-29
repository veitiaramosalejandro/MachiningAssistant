# The repository pins NumPy < 2; Python 3.11 has compatible binary wheels for
# that dependency and avoids compiling NumPy inside the production image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install --no-install-recommends -y ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system machining \
    && useradd --system --gid machining --create-home --home-dir /home/machining machining

WORKDIR /app

# Copy dependency manifests first so source changes do not invalidate the
# expensive PyTorch dependency layer.
COPY requirements.txt ./
COPY CNN1D-VAE ./CNN1D-VAE
COPY LSTM-VAE ./LSTM-VAE
# The CUDA wheel also supports explicit CPU execution. The runtime device is
# selected later with MACHINING_DEVICE/TRAINING_DEVICE (auto, cuda, cpu).
# cu121 is compatible with the installed NVIDIA driver (CUDA 13.x).
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu121 "torch==2.2.2+cu121" \
    && python -m pip install -r requirements.txt

COPY --chown=machining:machining . .
RUN chmod 0555 /app/docker/entrypoint.sh \
    && mkdir -p /app/runs /app/models /app/certs \
    && chown -R machining:machining /app/runs /app/models /app/certs

USER machining
EXPOSE 7444

ENTRYPOINT ["/app/docker/entrypoint.sh"]
