# Standalone PaddleOCR

Minimal FastAPI backend for running PaddleOCR as a reusable OCR engine. It is intentionally separate from the other MOEI OCR apps and contains no LLM, DB, frontend, or service-specific rules.

## What It Does

- Runs PaddleOCR over uploaded PDFs and images.
- Supports configurable language order, defaulting to English then Arabic.
- Returns raw text, per-page text, token bounding boxes, confidence scores, and runtime metadata.
- Auto-detects GPU when the installed Paddle runtime exposes CUDA, otherwise runs CPU.
- Applies PDF render guards to avoid oversized page rasterization.

## Local Run

```bash
make setup
make start
```

Health check:

```bash
curl http://127.0.0.1:8000/api/v1/health
```

Extract OCR:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ocr/extract \
  -F 'file=@/path/to/document.pdf' \
  -F 'languages=["en","ar"]' \
  -F 'include_tokens=true'
```

Warm OCR models:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ocr/warmup \
  -F 'languages=["en","ar"]'
```

## Docker

```bash
cp .env.example .env
make docker-up
```

The CPU image is the default because it is the most portable. It uses `paddlepaddle==3.2.2` from `backend/pyproject.toml`.

## API

### `GET /api/v1/health`

Returns service status, device, CUDA device count, and loaded OCR languages.

### `POST /api/v1/ocr/warmup`

Form fields:

- `languages`: JSON array of PaddleOCR language codes. Empty array uses `OCR_PRIMARY_LANGUAGE` and `OCR_FALLBACK_LANGUAGE`.

### `POST /api/v1/ocr/extract`

Form fields:

- `file`: PDF or image.
- `languages`: JSON array of PaddleOCR language codes. Default is `[]`.
- `fallback_token_threshold`: optional integer. If the first language returns at least this many tokens, later fallback languages are skipped.
- `include_tokens`: boolean. Default is `true`.

Response fields include:

- `status`
- `device`
- `cuda_device_count`
- `languages_requested`
- `languages_used`
- `page_count`
- `token_count`
- `elapsed_ms`
- `raw_text`
- `pages`
- `tokens`

## Configuration

Copy `.env.example` to `.env` and adjust values as needed.

Important settings:

- `PDF_RENDER_DPI`: PDF render resolution before OCR.
- `OCR_MAX_IMAGE_SIDE_PX`: maximum rendered page side.
- `OCR_MAX_IMAGE_PIXELS`: maximum rendered page pixels.
- `OCR_PRIMARY_LANGUAGE`: first OCR language.
- `OCR_FALLBACK_LANGUAGE`: fallback OCR language.
- `OCR_FALLBACK_TOKEN_THRESHOLD`: token count threshold for skipping fallback OCR.
- `OCR_MAX_CONCURRENT_REQUESTS`: OCR requests allowed concurrently. Keep this low for CPU.
- `OCR_CPU_THREADS`: PaddleOCR CPU threads.

## Notes

- The first request can be slow because PaddleOCR downloads and initializes models.
- Docker persists downloaded PaddleOCR models in the `paddleocr-models` volume.
- For a dedicated GPU image, use the existing maritime `deploy/docker/Dockerfile.paddleocr` as the reference because CUDA/Paddle image tags should match the target server.
