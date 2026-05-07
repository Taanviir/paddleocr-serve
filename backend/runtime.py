import logging
import os
import re
import unicodedata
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

ARABIC_DIGITS_TRANSLATION = str.maketrans(
    # Eastern Arabic-Indic (U+0660–U+0669) and Extended Arabic-Indic (U+06F0–U+06F9)
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
    "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9",
    "01234567890123456789",
)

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
        "gpu_available": cuda_device_count > 0,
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
    det_limit_type = str(settings.OCR_DET_LIMIT_TYPE or "max").strip().lower()
    if det_limit_type not in {"max", "min"}:
        det_limit_type = "max"

    logger.info("Creating PaddleOCR engine: lang=%s device=%s", lang, device)
    return PaddleOCR(
        use_textline_orientation=True,
        lang=lang,
        device=device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=device == "cpu",
        cpu_threads=max(1, int(settings.OCR_CPU_THREADS)),
        text_det_limit_side_len=max(256, int(settings.OCR_DET_LIMIT_SIDE_LEN)),
        text_det_limit_type=det_limit_type,
        text_recognition_batch_size=max(1, int(settings.OCR_REC_BATCH_SIZE)),
        textline_orientation_batch_size=max(1, int(settings.OCR_TEXTLINE_ORIENTATION_BATCH_SIZE)),
    )


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    t = str(text).translate(ARABIC_DIGITS_TRANSLATION)
    t = t.replace("\u0640", "")  # tatweel
    t = t.replace("\u0623", "\u0627").replace("\u0625", "\u0627")  # alef variants
    t = t.replace("\u0622", "\u0627").replace("\u0629", "\u0647")  # alef madda, taa marbuta
    t = t.replace("\u064a", "\u0649")  # ya
    t = "".join(ch for ch in unicodedata.normalize("NFKD", t) if not unicodedata.combining(ch))
    t = t.lower()
    t = re.sub(r"[^\w\u0600-\u06FF]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _digits_only(text: str) -> str:
    if not text:
        return ""
    return "".join(ch for ch in str(text).translate(ARABIC_DIGITS_TRANSLATION) if ch.isdigit())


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
                    "normalized_text": _normalize_text(str(text)),
                    "digits_text": _digits_only(str(text)),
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
            token["normalized_text"]
            and token["normalized_text"] == existing["normalized_text"]
            and _box_iou(token["box"], existing["box"]) >= 0.85
            for existing in deduped
        ):
            deduped.append(token)

    return deduped
