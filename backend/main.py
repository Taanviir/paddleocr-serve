import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from typing import Any

import gradio as gr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from config import settings
from ocr import run_ocr_on_document
from runtime import get_ocr_runtime_info, warm_ocr_engines
from ui import demo


logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
_ocr_semaphore = asyncio.Semaphore(max(1, int(settings.OCR_MAX_CONCURRENT_REQUESTS)))


def _parse_languages(value: str) -> list[str]:
    try:
        parsed = json.loads(value)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="languages must be a valid JSON array") from exc
    if not isinstance(parsed, list) or any(not isinstance(lang, str) for lang in parsed):
        raise HTTPException(status_code=400, detail="languages must be a JSON array of strings")
    return [lang.strip() for lang in parsed if lang.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = get_ocr_runtime_info()
    logger.info("Starting: device=%s", runtime["device"])
    try:
        info = await asyncio.to_thread(warm_ocr_engines, None)
        logger.info("Models ready: %s", info["languages"])
    except Exception:
        logger.exception("Warmup failed")
    yield


app = FastAPI(title="PaddleOCR API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
async def root() -> RedirectResponse:
    return RedirectResponse(url="/ui")


@app.get("/api/v1/health")
def healthcheck() -> dict[str, Any]:
    return {"status": "ok", **get_ocr_runtime_info()}


@app.post("/api/v1/ocr/extract")
async def extract_ocr(
    file: UploadFile = File(...),
    languages: str = Form(default="[]"),
    fallback_token_threshold: int | None = Form(default=None),
    include_tokens: bool = Form(default=True),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    async with _ocr_semaphore:
        return await asyncio.to_thread(
            run_ocr_on_document,
            filename=file.filename or "upload",
            content=content,
            content_type=file.content_type,
            languages=_parse_languages(languages),
            fallback_token_threshold=fallback_token_threshold,
            include_tokens=include_tokens,
        )


gr.mount_gradio_app(app, demo, path="/ui")
