from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        enable_decoding=False,
    )

    LOG_LEVEL: str = "INFO"

    PDF_RENDER_DPI: int = 120
    OCR_MAX_IMAGE_SIDE_PX: int = 2200
    OCR_MAX_IMAGE_PIXELS: int = 4_000_000
    OCR_PRIMARY_LANGUAGE: str = "en"
    OCR_FALLBACK_LANGUAGE: str = "ar"
    OCR_FALLBACK_TOKEN_THRESHOLD: int = 8
    OCR_CPU_THREADS: int = 4
    OCR_MAX_CONCURRENT_REQUESTS: int = 1

    OCR_DET_LIMIT_SIDE_LEN: int = 1216
    OCR_DET_LIMIT_TYPE: str = "max"
    OCR_REC_BATCH_SIZE: int = 1
    OCR_TEXTLINE_ORIENTATION_BATCH_SIZE: int = 1

    SKIP_AUTO_WARMUP: bool = False
    ALLOWED_ORIGINS: list[str] = ["*"]

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_allowed_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [o.strip() for o in value.split(",") if o.strip()]
        return value


settings = Settings()
