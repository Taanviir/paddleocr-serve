# paddleocr-serve

A minimal FastAPI service for running [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) on Arabic and English documents. No LLM, no database, no frontend logic.

## What It Does

- Accepts PDFs and images, returns extracted text and per-token bounding boxes.
- Runs English first, falls back to Arabic if the token count is below the threshold.
- Auto-detects GPU via Paddle, falls back to CPU.
- Applies render guards on PDFs to avoid oversized page rasterization.
- Serves a Gradio UI at `/` for interactive use.
- Models are warmed up on startup — first request is fast.

## Quick Start

```bash
make setup
make start
```

Open `http://127.0.0.1:8000` in your browser.

## Using a Coding Agent

If you are using a coding agent (Claude, Cursor, Copilot, etc.), paste this prompt:

```
Set up and start the PaddleOCR service in this repository:

1. Run `make setup` — installs uv if missing, creates .env, installs all Python dependencies.
2. Run `make start` — starts the FastAPI + Gradio server on port 8000.
3. Run `make demo` — hits the health endpoint to confirm the service is up.
4. If anything fails, check the error output and fix it, then retry from the failed step.
```

## Docker

```bash
make docker-up
```

## API

### `GET /api/v1/health`

```json
{
  "status": "ok",
  "device": "cpu",
  "cuda_device_count": 0,
  "loaded_languages": ["ar", "en"]
}
```

### `POST /api/v1/ocr/extract`

Form fields:

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | file | required | PDF or image |
| `languages` | JSON array | `[]` | Language codes. Empty uses `OCR_PRIMARY_LANGUAGE` + `OCR_FALLBACK_LANGUAGE`. |
| `fallback_token_threshold` | int | null | Skip fallback language if primary yields at least this many tokens. |
| `include_tokens` | bool | `true` | Include per-token detail in the response. |

Response:

```json
{
  "status": "success",
  "device": "cpu",
  "cuda_device_count": 0,
  "languages_requested": ["en", "ar"],
  "languages_used": ["en"],
  "page_count": 1,
  "token_count": 42,
  "elapsed_ms": 1234.56,
  "raw_text": "...",
  "pages": [
    { "page_index": 0, "token_count": 42, "raw_text": "..." }
  ],
  "tokens": [
    { "text": "Hello", "box": [x1, y1, x2, y2], "page": 0, "score": 0.98, "engine": "en" }
  ]
}
```

## Configuration

Copy `.env.example` to `.env` and adjust as needed.

| Setting | Default | Description |
|---|---|---|
| `PDF_RENDER_DPI` | `120` | Resolution for PDF page rasterization. |
| `OCR_MAX_IMAGE_SIDE_PX` | `2200` | Maximum pixel length of any rendered page side. |
| `OCR_MAX_IMAGE_PIXELS` | `4000000` | Maximum total pixels per rendered page. |
| `OCR_PRIMARY_LANGUAGE` | `en` | First OCR language. |
| `OCR_FALLBACK_LANGUAGE` | `ar` | Fallback OCR language. |
| `OCR_FALLBACK_TOKEN_THRESHOLD` | `8` | Min tokens from primary before skipping fallback. |
| `OCR_CPU_THREADS` | `4` | CPU threads for PaddleOCR. |
| `OCR_MAX_CONCURRENT_REQUESTS` | `1` | Max simultaneous OCR requests. Keep low on CPU. |

## Notes

- First run downloads PaddleOCR models (~500 MB). Docker persists them in the `paddleocr-serve-models` volume.
- The default image uses CPU. For GPU, match the CUDA version to your server and use the appropriate `paddlepaddle-gpu` package.
