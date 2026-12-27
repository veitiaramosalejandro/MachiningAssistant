#!/bin/sh
set -eu

case "${SERVICE_ROLE:-combined}" in
  receiver|trainer|inference)
    exec python -m Integration.docker_services "${SERVICE_ROLE}"
    ;;
  combined)
    ;;
  *)
    echo "Unknown SERVICE_ROLE: ${SERVICE_ROLE}" >&2
    exit 64
    ;;
esac

set -- \
  --mode monitor-socket \
  --device "${MACHINING_DEVICE:-cpu}" \
  --host "${ANALYZER_HOST:-0.0.0.0}" \
  --port "${ANALYZER_CONTAINER_PORT:-7444}" \
  --certificate "${ANALYZER_CERTIFICATE:-/app/certs/machining-assistant-analyzer.crt}" \
  --private-key "${ANALYZER_PRIVATE_KEY:-/app/certs/machining-assistant-analyzer.key}" \
  --ffmpeg "${FFMPEG_BINARY:-ffmpeg}" \
  --audio-transport "${AUDIO_TRANSPORT:-tcp}" \
  --audio-chunk-ms "${AUDIO_CHUNK_MS:-20}" \
  --threads "${PYTORCH_THREADS:-1}" \
  --training-root "${TRAINING_ROOT:-/app/runs/rtsp/web_sessions}" \
  --training-data-root "${TRAINING_DATA_ROOT:-/app/runs/rtsp/training_data}" \
  --training-split "${TRAINING_SPLIT:-train}" \
  --training-epochs "${TRAINING_EPOCHS:-1}" \
  --training-device "${TRAINING_DEVICE:-cpu}" \
  --training-min-labeled-windows "${TRAINING_MIN_LABELED_WINDOWS:-120}" \
  --training-with-context \
  --no-auto-promote

if [ -n "${MODEL_CHECKPOINT:-}" ]; then
  set -- "$@" --model "${MODEL_NAME:-cnn}" --checkpoint "${MODEL_CHECKPOINT}"
fi

if [ -z "${MODEL_CHECKPOINT:-}" ]; then
  # Capture-only mode is valid for aiMode=1, but the current Analyzer needs a
  # selected CNN/checkpoint before it can enable automatic training on stop.
  set -- "$@" --no-auto-train-on-stop
elif [ "${AUTO_TRAIN_ON_STOP:-true}" = "false" ]; then
  set -- "$@" --no-auto-train-on-stop
else
  set -- "$@" --auto-train-on-stop
fi

if [ "${TRAINING_PREDICT_OVERRIDES:-false}" = "true" ]; then
  set -- "$@" --training-predict-overrides
else
  set -- "$@" --no-training-predict-overrides
fi

exec python /app/main.py "$@"
