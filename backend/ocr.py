import logging
import tempfile
import time
from collections import defaultdict
from typing import Any

try:
    import fitz
except ModuleNotFoundError:
    import pymupdf as fitz

from config import settings
from runtime import extract_spatial_data, get_ocr_runtime_info, resolve_ocr_languages


logger = logging.getLogger(__name__)


def _pdf_to_pages(pdf_bytes: bytes, temp_dir: str) -> list[dict[str, Any]]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[dict[str, Any]] = []
    try:
        base_scale = max(72, int(settings.PDF_RENDER_DPI)) / 72.0
        max_side_px = int(settings.OCR_MAX_IMAGE_SIDE_PX or 0)
        max_pixels = int(settings.OCR_MAX_IMAGE_PIXELS or 0)

        for page_index, page in enumerate(doc):
            rect = page.rect
            width, height = float(rect.width or 0.0), float(rect.height or 0.0)
            scale = max(base_scale, 0.05)

            if width > 0 and height > 0:
                factor = 1.0
                sw, sh = width * scale, height * scale
                if max_side_px > 0 and max(sw, sh) > max_side_px:
                    factor = min(factor, max_side_px / max(sw, sh))
                if max_pixels > 0 and sw * sh > max_pixels:
                    factor = min(factor, (max_pixels / (sw * sh)) ** 0.5)
                scale = max(scale * factor, 0.05)

            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            except Exception:
                pix = page.get_pixmap(matrix=fitz.Matrix(max(scale * 0.5, 0.05), max(scale * 0.5, 0.05)), alpha=False)

            tmp_path = f"{temp_dir}/page_{page_index}.jpg"
            with open(tmp_path, "wb") as fp:
                fp.write(pix.tobytes("jpeg"))
            pages.append({"path": tmp_path, "page_index": page_index})
    finally:
        doc.close()
    return pages


def _build_page_payloads(tokens: list[dict[str, Any]], page_count: int) -> list[dict[str, Any]]:
    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for token in tokens:
        by_page[token["page"]].append(token)

    return [
        {
            "page_index": i,
            "token_count": len(by_page[i]),
            "raw_text": " ".join(t["text"] for t in by_page[i] if t["text"]).strip(),
        }
        for i in range(page_count)
    ]


def run_ocr_on_document(
    *,
    filename: str,
    content: bytes,
    content_type: str | None = None,
    languages: list[str] | None = None,
    fallback_token_threshold: int | None = None,
    include_tokens: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    requested_languages = resolve_ocr_languages(languages)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    is_pdf = ext == "pdf" or str(content_type or "").lower() == "application/pdf"

    with tempfile.TemporaryDirectory(prefix="paddleocr-") as temp_dir:
        try:
            tokens: list[dict[str, Any]] = []
            if is_pdf:
                pages = _pdf_to_pages(content, temp_dir)
                for page in pages:
                    tokens.extend(
                        extract_spatial_data(
                            page["path"],
                            page_index=page["page_index"],
                            languages=requested_languages,
                            fallback_token_threshold=fallback_token_threshold,
                        )
                    )
                page_count = len(pages)
            else:
                tmp_path = f"{temp_dir}/input"
                with open(tmp_path, "wb") as fp:
                    fp.write(content)
                tokens = extract_spatial_data(
                    tmp_path,
                    page_index=0,
                    languages=requested_languages,
                    fallback_token_threshold=fallback_token_threshold,
                )
                page_count = 1

            tokens.sort(key=lambda t: (t["page"], t["box"][1], t["box"][0]))
            raw_text = " ".join(t["text"] for t in tokens if t["text"]).strip()
            languages_used = sorted({t["engine"] for t in tokens if t["engine"]})
            runtime = get_ocr_runtime_info()
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

            payload: dict[str, Any] = {
                "status": "success" if raw_text else "failed",
                "error_code": None if raw_text else "ocr_empty_text",
                "error_message": None if raw_text else "OCR produced no text",
                "device": runtime["device"],
                "cuda_device_count": runtime["cuda_device_count"],
                "languages_requested": requested_languages,
                "languages_used": languages_used or requested_languages,
                "page_count": page_count,
                "token_count": len(tokens),
                "elapsed_ms": elapsed_ms,
                "raw_text": raw_text,
                "pages": _build_page_payloads(tokens, page_count),
            }
            if include_tokens:
                payload["tokens"] = tokens
            return payload

        except Exception as exc:
            logger.exception("OCR failed for %s", filename)
            runtime = get_ocr_runtime_info()
            return {
                "status": "failed",
                "error_code": "ocr_engine_error",
                "error_message": str(exc),
                "device": runtime["device"],
                "cuda_device_count": runtime["cuda_device_count"],
                "languages_requested": requested_languages,
                "languages_used": [],
                "page_count": 0,
                "token_count": 0,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "raw_text": "",
                "pages": [],
                **({"tokens": []} if include_tokens else {}),
            }
