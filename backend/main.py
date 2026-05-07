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

from config import settings
from ocr import run_ocr_on_document
from runtime import get_ocr_runtime_info, warm_ocr_engines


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
    logger.info("PaddleOCR service ready: device=%s cuda_device_count=%s", runtime["device"], runtime["cuda_device_count"])
    if not settings.SKIP_AUTO_WARMUP:
        logger.info("Auto-warming OCR engines")
        try:
            info = await asyncio.to_thread(warm_ocr_engines, None)
            logger.info("Warmup complete: languages=%s", info["languages"])
        except Exception:
            logger.exception("Warmup failed, continuing anyway")
    yield


app = FastAPI(title="PaddleOCR API", lifespan=lifespan)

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
    async with _ocr_semaphore:
        return await asyncio.to_thread(warm_ocr_engines, _parse_languages(languages))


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
