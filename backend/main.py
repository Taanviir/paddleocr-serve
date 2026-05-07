from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from config import get_logger, settings
from ocr import run_ocr_on_document
from runtime import get_ocr_runtime_info, resolve_ocr_languages, warm_ocr_engines


logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = get_logger("app")
_ocr_semaphore = asyncio.Semaphore(max(1, int(settings.OCR_MAX_CONCURRENT_REQUESTS)))


def _parse_languages(value: str) -> list[str]:
    try:
        parsed = json.loads(value)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail="languages must be a valid JSON array"
        ) from exc

    if not isinstance(parsed, list) or any(
        not isinstance(lang, str) for lang in parsed
    ):
        raise HTTPException(
            status_code=400, detail="languages must be a JSON array of strings"
        )
    return [lang.strip() for lang in parsed if lang.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = get_ocr_runtime_info()
    logger.info(
        "PaddleOCR service ready: cuda_device_count=%s device=%s",
        runtime["cuda_device_count"],
        runtime["device"],
    )
    if not settings.SKIP_AUTO_WARMUP:
        default_langs = resolve_ocr_languages(None)
        logger.info("Auto-warming OCR engines: %s", default_langs)
        try:
            await asyncio.to_thread(warm_ocr_engines, default_langs)
            logger.info("Warmup complete")
        except Exception:
            logger.exception("Warmup failed, continuing anyway")
    yield


app = FastAPI(title="Standalone PaddleOCR API", lifespan=lifespan)

static_dir = Path(__file__).parent / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
async def root() -> RedirectResponse:
    return RedirectResponse(url="/static/index.html")


@app.get("/api/v1/health")
def healthcheck() -> dict[str, Any]:
    return {"status": "ok", **get_ocr_runtime_info()}


@app.post("/api/v1/ocr/warmup")
async def warmup(languages: str = Form(default="[]")) -> dict[str, Any]:
    parsed_languages = _parse_languages(languages)
    async with _ocr_semaphore:
        return await asyncio.to_thread(warm_ocr_engines, parsed_languages)


@app.post("/api/v1/ocr/extract")
async def extract_ocr(
    file: UploadFile = File(...),
    languages: str = Form(default="[]"),
    fallback_token_threshold: int | None = Form(default=None),
    include_tokens: bool = Form(default=True),
) -> dict[str, Any]:
    parsed_languages = _parse_languages(languages)
    resolved_languages = resolve_ocr_languages(parsed_languages)
    if not resolved_languages:
        raise HTTPException(
            status_code=400, detail="At least one OCR language is required"
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    async with _ocr_semaphore:
        result = await asyncio.to_thread(
            run_ocr_on_document,
            filename=file.filename or "document.pdf",
            content=content,
            content_type=file.content_type,
            languages=parsed_languages,
            fallback_token_threshold=fallback_token_threshold,
            include_tokens=include_tokens,
        )

    return result
