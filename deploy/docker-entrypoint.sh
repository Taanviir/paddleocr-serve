#!/usr/bin/env bash
set -euo pipefail

APP_MODULE="${APP_MODULE:-main:app}"
PORT="${PORT:-8000}"
ACCESS_LOG_ARGS=()

if [[ "${UVICORN_ACCESS_LOG:-false}" == "false" || "${UVICORN_ACCESS_LOG:-false}" == "0" ]]; then
  ACCESS_LOG_ARGS+=(--no-access-log)
fi

python - <<'PY'
import paddle

count = paddle.device.cuda.device_count()
if count > 0:
    print(f"[paddleocr-serve] GPU ready: {count} device(s) found.")
else:
    print("[paddleocr-serve] No GPU detected; running on CPU.")
PY

exec uvicorn "$APP_MODULE" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --workers 1 \
  --log-level "${LOG_LEVEL:-info}" \
  --timeout-keep-alive 120 \
  "${ACCESS_LOG_ARGS[@]}"
