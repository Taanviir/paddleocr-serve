#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
BASE="http://127.0.0.1:${PORT}"

echo "========================================"
echo "  PaddleOCR Service Smoke Test"
echo "========================================"
echo "Target: ${BASE}"
echo ""

health=$(curl -fsS "${BASE}/api/v1/health" 2>/dev/null || true)
if [[ -z "$health" ]]; then
    echo "❌ Service is not responding at ${BASE}"
    echo "   Make sure the server is running: make start"
    exit 1
fi

echo "✓ Health check passed"
echo "$health" | python -m json.tool 2>/dev/null || echo "$health"

echo ""
echo -n "→ Warming up OCR engine... "
warmup=$(curl -fsS -X POST "${BASE}/api/v1/ocr/warmup" -F 'languages=["en"]' 2>/dev/null || true)
if [[ -n "$warmup" ]]; then
    echo "OK"
    echo "$warmup" | python -m json.tool 2>/dev/null || echo "$warmup"
else
    echo "WARN (non-fatal)"
fi

echo ""
echo "========================================"
echo "  All checks passed!"
echo "  Open http://127.0.0.1:${PORT} in your browser."
echo "========================================"
