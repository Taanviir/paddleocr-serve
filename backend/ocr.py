from __future__ import annotations

import tempfile
import time
from collections import defaultdict
from typing import Any

try:
    import fitz
except ModuleNotFoundError:
    import pymupdf as fitz

from config import get_logger, settings
from runtime import extract_spatial_data, get_ocr_runtime_info, resolve_ocr_languages


logger = get_logger("ocr")


def _pdf_to_pages(
    pdf_bytes: bytes, temp_dir: str, start_index: int = 0
) -> list[dict[str, Any]]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[dict[str, Any]] = []
    try:
        render_dpi = max(72, int(settings.PDF_RENDER_DPI))
        base_scale = render_dpi / 72.0
        max_side_px = int(settings.OCR_MAX_IMAGE_SIDE_PX or 0)
        max_pixels = int(settings.OCR_MAX_IMAGE_PIXELS or 0)

        for index, page in enumerate(doc):
            page_index = start_index + index
            rect = page.rect
            width = float(rect.width or 0.0)
            height = float(rect.height or 0.0)

            scale = max(base_scale, 0.05)
            if width > 0 and height > 0:
                scaled_width = width * scale
                scaled_height = height * scale
                factor = 1.0

                if max_side_px > 0:
                    largest_side = max(scaled_width, scaled_height)
                    if largest_side > max_side_px:
                        factor = min(factor, max_side_px / largest_side)

                if max_pixels > 0:
                    pixel_count = scaled_width * scaled_height
                    if pixel_count > max_pixels:
                        factor = min(factor, (max_pixels / pixel_count) ** 0.5)

                scale = max(scale * factor, 0.05)

            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            except Exception:
                fallback_scale = max(scale * 0.5, 0.05)
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(fallback_scale, fallback_scale), alpha=False
                )

            image_data = pix.tobytes("jpeg")
            tmp_path = f"{temp_dir}/page_{page_index}.jpg"
            with open(tmp_path, "wb") as fp:
                fp.write(image_data)
            pages.append(
                {
                    "path": tmp_path,
                    "width": pix.width,
                    "height": pix.height,
                    "page_index": page_index,
                }
            )
    finally:
        doc.close()
    return pages


def _serialize_spatial_tokens(
    spatial_data: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for token in spatial_data:
        if not isinstance(token, dict):
            continue

        raw_box = token.get("box", [])
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            continue

        try:
            box = [float(value) for value in raw_box]
        except (TypeError, ValueError):
            continue

        serialized.append(
            {
                "text": str(token.get("text", "") or ""),
                "normalized_text": str(token.get("normalized_text", "") or ""),
                "digits_text": str(token.get("digits_text", "") or ""),
                "box": box,
                "page": int(token.get("page", 0) or 0),
                "score": float(token.get("score", 0.0) or 0.0),
                "engine": str(token.get("engine", "") or ""),
            }
        )

    serialized.sort(key=lambda item: (item["page"], item["box"][1], item["box"][0]))
    return serialized


def _build_page_payloads(
    tokens: list[dict[str, Any]], page_count: int
) -> list[dict[str, Any]]:
    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for token in tokens:
        by_page[int(token.get("page", 0) or 0)].append(token)

    pages: list[dict[str, Any]] = []
    for page_index in range(page_count):
        page_tokens = by_page.get(page_index, [])
        page_text = " ".join(
            token["text"] for token in page_tokens if token.get("text")
        ).strip()
        pages.append(
            {
                "page_index": page_index,
                "token_count": len(page_tokens),
                "raw_text": page_text,
                "raw_text_preview": page_text[:2000],
            }
        )
    return pages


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

    with tempfile.TemporaryDirectory(prefix="paddleocr-service-") as temp_dir:
        try:
            tokens: list[dict[str, Any]] = []
            if is_pdf:
                pages = _pdf_to_pages(content, temp_dir=temp_dir, start_index=0)
                for page in pages:
                    page_tokens = _serialize_spatial_tokens(
                        extract_spatial_data(
                            page["path"],
                            page_index=page["page_index"],
                            languages=requested_languages,
                            fallback_token_threshold=fallback_token_threshold,
                        )
                    )
                    tokens.extend(page_tokens)
                page_count = len(pages)
            else:
                tmp_path = f"{temp_dir}/input"
                with open(tmp_path, "wb") as fp:
                    fp.write(content)
                tokens = _serialize_spatial_tokens(
                    extract_spatial_data(
                        tmp_path,
                        page_index=0,
                        languages=requested_languages,
                        fallback_token_threshold=fallback_token_threshold,
                    )
                )
                page_count = 1

            raw_text = " ".join(
                token["text"] for token in tokens if token.get("text")
            ).strip()
            languages_used = sorted(
                {
                    str(token.get("engine", "") or "")
                    for token in tokens
                    if token.get("engine")
                }
            )
            runtime = get_ocr_runtime_info()
            elapsed_ms = (time.perf_counter() - started) * 1000
            status = "success" if raw_text else "failed"

            payload: dict[str, Any] = {
                "status": status,
                "error_code": None if raw_text else "ocr_empty_text",
                "error_message": None if raw_text else "OCR produced no text",
                "device": runtime["device"],
                "cuda_device_count": runtime["cuda_device_count"],
                "languages_requested": requested_languages,
                "languages_used": languages_used or requested_languages,
                "page_count": page_count,
                "token_count": len(tokens),
                "elapsed_ms": round(elapsed_ms, 2),
                "raw_text": raw_text,
                "raw_text_preview": raw_text[:2000],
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
                "raw_text_preview": "",
                "pages": [],
                "tokens": [] if include_tokens else None,
            }
