from __future__ import annotations

import logging
import os
import re
import unicodedata
from collections.abc import Iterable
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import paddle
from paddleocr import PaddleOCR

from config import get_logger, settings


logger = get_logger("runtime")
logging.getLogger("ppocr").setLevel(logging.ERROR)

ARABIC_DIGITS_TRANSLATION = str.maketrans(
    {
        "\u0660": "0",
        "\u0661": "1",
        "\u0662": "2",
        "\u0663": "3",
        "\u0664": "4",
        "\u0665": "5",
        "\u0666": "6",
        "\u0667": "7",
        "\u0668": "8",
        "\u0669": "9",
        "\u06f0": "0",
        "\u06f1": "1",
        "\u06f2": "2",
        "\u06f3": "3",
        "\u06f4": "4",
        "\u06f5": "5",
        "\u06f6": "6",
        "\u06f7": "7",
        "\u06f8": "8",
        "\u06f9": "9",
    }
)

_ocr_engines: dict[str, PaddleOCR] = {}
_ocr_device: str | None = None


def _resolve_ocr_device() -> str:
    global _ocr_device
    if _ocr_device is not None:
        return _ocr_device

    try:
        device_count = int(paddle.device.cuda.device_count())
    except Exception:
        device_count = 0
    _ocr_device = "gpu:0" if device_count > 0 else "cpu"
    return _ocr_device


def get_ocr_runtime_info() -> dict[str, Any]:
    try:
        cuda_device_count = int(paddle.device.cuda.device_count())
    except Exception:
        cuda_device_count = 0
    device = _resolve_ocr_device()
    return {
        "device": device,
        "cuda_device_count": cuda_device_count,
        "gpu_available": cuda_device_count > 0,
        "loaded_languages": sorted(_ocr_engines.keys()),
    }


def resolve_ocr_languages(languages: Iterable[str] | None = None) -> list[str]:
    requested = [str(lang).strip() for lang in (languages or []) if str(lang).strip()]
    if requested:
        seen: set[str] = set()
        ordered: list[str] = []
        for lang in requested:
            if lang not in seen:
                seen.add(lang)
                ordered.append(lang)
        return ordered

    ordered = [
        settings.OCR_PRIMARY_LANGUAGE.strip(),
        settings.OCR_FALLBACK_LANGUAGE.strip(),
    ]
    return [
        lang
        for index, lang in enumerate(ordered)
        if lang and lang not in ordered[:index]
    ]


def warm_ocr_engines(languages: Iterable[str] | None = None) -> dict[str, Any]:
    warmed_languages = resolve_ocr_languages(languages)
    for lang in warmed_languages:
        _get_ocr_engine(lang)
    runtime = get_ocr_runtime_info()
    return {
        "device": runtime["device"],
        "cuda_device_count": runtime["cuda_device_count"],
        "languages": warmed_languages,
    }


def _build_ocr_engine(lang: str) -> PaddleOCR:
    device = _resolve_ocr_device()
    cpu_threads = max(1, int(settings.OCR_CPU_THREADS))
    det_limit_type = str(settings.OCR_DET_LIMIT_TYPE or "max").strip().lower()
    if det_limit_type not in {"max", "min"}:
        det_limit_type = "max"

    logger.info("Creating PaddleOCR engine for language '%s' on %s", lang, device)
    return PaddleOCR(
        use_textline_orientation=True,
        lang=lang,
        device=device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=device == "cpu",
        cpu_threads=cpu_threads,
        text_det_limit_side_len=max(256, int(settings.OCR_DET_LIMIT_SIDE_LEN)),
        text_det_limit_type=det_limit_type,
        text_recognition_batch_size=max(1, int(settings.OCR_REC_BATCH_SIZE)),
        textline_orientation_batch_size=max(
            1, int(settings.OCR_TEXTLINE_ORIENTATION_BATCH_SIZE)
        ),
    )


def _get_ocr_engine(lang: str) -> PaddleOCR:
    engine = _ocr_engines.get(lang)
    if engine is None:
        engine = _build_ocr_engine(lang)
        _ocr_engines[lang] = engine
    return engine


def normalize_text(text: str) -> str:
    if not text:
        return ""
    normalized = str(text).translate(ARABIC_DIGITS_TRANSLATION)
    normalized = normalized.replace("\u0640", "")
    normalized = normalized.replace("\u0623", "\u0627").replace("\u0625", "\u0627")
    normalized = normalized.replace("\u0622", "\u0627").replace("\u0629", "\u0647")
    normalized = normalized.replace("\u064a", "\u0649")
    normalized = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", normalized)
        if not unicodedata.combining(ch)
    )
    normalized = normalized.lower()
    normalized = re.sub(r"[^\w\u0600-\u06FF]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def digits_only(text: str) -> str:
    if not text:
        return ""
    normalized = str(text).translate(ARABIC_DIGITS_TRANSLATION)
    return "".join(ch for ch in normalized if ch.isdigit())


def _box_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    if denom <= 0:
        return 0.0
    return inter_area / denom


def extract_spatial_data(
    image_path: str,
    page_index: int = 0,
    languages: Iterable[str] | None = None,
    fallback_token_threshold: int | None = None,
) -> list[dict[str, Any]]:
    all_tokens: list[dict[str, Any]] = []
    requested_languages = resolve_ocr_languages(languages)
    threshold = max(
        0,
        int(
            settings.OCR_FALLBACK_TOKEN_THRESHOLD
            if fallback_token_threshold is None
            else fallback_token_threshold
        ),
    )

    for language_index, engine_name in enumerate(requested_languages):
        engine = _get_ocr_engine(engine_name)
        result = engine.predict(image_path)
        for res in result:
            if "rec_texts" not in res or "rec_polys" not in res:
                continue

            texts = res["rec_texts"]
            polys = res["rec_polys"]
            scores = res.get("rec_scores", [])

            for token_index, (text, box_poly) in enumerate(zip(texts, polys)):
                if not text or len(box_poly) == 0:
                    continue

                x_coords = [float(point[0]) for point in box_poly]
                y_coords = [float(point[1]) for point in box_poly]
                bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

                score = 0.0
                if isinstance(scores, list) and token_index < len(scores):
                    try:
                        score = float(scores[token_index])
                    except Exception:
                        score = 0.0

                all_tokens.append(
                    {
                        "text": str(text),
                        "normalized_text": normalize_text(str(text)),
                        "digits_text": digits_only(str(text)),
                        "box": bbox,
                        "page": page_index,
                        "score": score,
                        "engine": engine_name,
                    }
                )

        if language_index == 0 and threshold > 0 and len(all_tokens) >= threshold:
            break

    all_tokens.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    deduped: list[dict[str, Any]] = []
    for token in all_tokens:
        duplicate = False
        for existing in deduped:
            same_text = (
                token["normalized_text"]
                and token["normalized_text"] == existing["normalized_text"]
            )
            if same_text and _box_iou(token["box"], existing["box"]) >= 0.85:
                duplicate = True
                break
        if not duplicate:
            deduped.append(token)

    return deduped
