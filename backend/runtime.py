import logging
import os
from collections.abc import Iterable
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
_cpu_threads = os.environ.get("OCR_CPU_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", _cpu_threads)
os.environ.setdefault("MKL_NUM_THREADS", _cpu_threads)

import paddle  # noqa: E402
from paddleocr import PaddleOCR  # noqa: E402

from config import settings  # noqa: E402


logger = logging.getLogger(__name__)
logging.getLogger("ppocr").setLevel(logging.ERROR)

_ocr_engines: dict[str, PaddleOCR] = {}
_ocr_device: str | None = None
_cuda_device_count: int | None = None


def _resolve_device() -> tuple[str, int]:
    global _ocr_device, _cuda_device_count
    if _ocr_device is not None:
        return _ocr_device, _cuda_device_count  # type: ignore[return-value]
    try:
        count = int(paddle.device.cuda.device_count())
    except Exception:
        count = 0
    _cuda_device_count = count
    _ocr_device = "gpu:0" if count > 0 else "cpu"
    return _ocr_device, _cuda_device_count


def get_ocr_runtime_info() -> dict[str, Any]:
    device, cuda_device_count = _resolve_device()
    return {
        "device": device,
        "cuda_device_count": cuda_device_count,
        "loaded_languages": sorted(_ocr_engines.keys()),
    }


def resolve_ocr_languages(languages: Iterable[str] | None = None) -> list[str]:
    requested = [str(lang).strip() for lang in (languages or []) if str(lang).strip()]
    if requested:
        return list(dict.fromkeys(requested))
    return list(dict.fromkeys(
        lang for lang in [settings.OCR_PRIMARY_LANGUAGE.strip(), settings.OCR_FALLBACK_LANGUAGE.strip()]
        if lang
    ))


def warm_ocr_engines(languages: Iterable[str] | None = None) -> dict[str, Any]:
    warmed = resolve_ocr_languages(languages)
    for lang in warmed:
        _get_ocr_engine(lang)
    device, cuda_device_count = _resolve_device()
    return {"device": device, "cuda_device_count": cuda_device_count, "languages": warmed}


def _get_ocr_engine(lang: str) -> PaddleOCR:
    if lang not in _ocr_engines:
        _ocr_engines[lang] = _build_ocr_engine(lang)
    return _ocr_engines[lang]


def _build_ocr_engine(lang: str) -> PaddleOCR:
    device, _ = _resolve_device()
    logger.info("Creating PaddleOCR engine: lang=%s device=%s", lang, device)
    return PaddleOCR(
        use_textline_orientation=True,
        lang=lang,
        device=device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=device == "cpu",
        cpu_threads=max(1, int(settings.OCR_CPU_THREADS)),
        text_det_limit_side_len=1216,
        text_det_limit_type="max",
        text_recognition_batch_size=1,
        textline_orientation_batch_size=1,
    )


def _box_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def extract_spatial_data(
    image_path: str,
    page_index: int = 0,
    languages: Iterable[str] | None = None,
    fallback_token_threshold: int | None = None,
) -> list[dict[str, Any]]:
    requested_languages = resolve_ocr_languages(languages)
    threshold = max(0, int(fallback_token_threshold if fallback_token_threshold is not None else settings.OCR_FALLBACK_TOKEN_THRESHOLD))
    all_tokens: list[dict[str, Any]] = []

    for i, engine_name in enumerate(requested_languages):
        for res in _get_ocr_engine(engine_name).predict(image_path):
            if "rec_texts" not in res or "rec_polys" not in res:
                continue
            texts, polys = res["rec_texts"], res["rec_polys"]
            scores = res.get("rec_scores", [])

            for j, (text, poly) in enumerate(zip(texts, polys)):
                if not text or len(poly) == 0:
                    continue
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                score = 0.0
                if isinstance(scores, list) and j < len(scores):
                    try:
                        score = float(scores[j])
                    except Exception:
                        pass
                all_tokens.append({
                    "text": str(text),
                    "box": [min(xs), min(ys), max(xs), max(ys)],
                    "page": page_index,
                    "score": score,
                    "engine": engine_name,
                })

        if i == 0 and threshold > 0 and len(all_tokens) >= threshold:
            break

    all_tokens.sort(key=lambda t: t["score"], reverse=True)

    deduped: list[dict[str, Any]] = []
    for token in all_tokens:
        if not any(
            token["text"] and token["text"] == existing["text"]
            and _box_iou(token["box"], existing["box"]) >= 0.85
            for existing in deduped
        ):
            deduped.append(token)

    return deduped
