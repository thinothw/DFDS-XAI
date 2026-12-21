from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parents[1]
_DEFAULT_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


def _resolve_path(env_value: Optional[str], default_path: Path) -> Path:
    if not env_value or not env_value.strip():
        return default_path
    candidate = Path(env_value.strip())
    if not candidate.is_absolute():
        return (BACKEND_DIR / candidate).resolve()
    return candidate


def _parse_origins(raw: Optional[str]) -> Tuple[str, ...]:
    if raw is None or not raw.strip():
        return _DEFAULT_ORIGINS
    parsed = tuple(item.strip() for item in raw.split(",") if item.strip())
    return parsed if parsed else _DEFAULT_ORIGINS


@dataclass(frozen=True)
class Settings:
    backend_dir: Path
    model_path: Path
    temp_dir: Path
    force_device: str
    allowed_origins: Tuple[str, ...]
    fake_threshold: float
    video_n_frames: int
    video_min_faces: int
    video_std_flag: float
    max_image_mb: int
    max_video_mb: int
    max_image_bytes: int
    max_video_bytes: int
    max_image_pixels: int
    upload_chunk_bytes: int
    log_level: str
    app_version: str = "2.0.0"


def load_settings() -> Settings:
    max_image_mb = int(os.getenv("MAX_IMAGE_MB", "50"))
    max_video_mb = int(os.getenv("MAX_VIDEO_MB", "500"))
    return Settings(
        backend_dir=BACKEND_DIR,
        model_path=_resolve_path(
            os.getenv("MODEL_PATH"),
            BACKEND_DIR / "models" / "best_effnetb2.pth",
        ),
        temp_dir=_resolve_path(
            os.getenv("TEMP_DIR"),
            BACKEND_DIR / "temp_uploads",
        ),
        force_device=os.getenv("FORCE_DEVICE", "auto").strip().lower() or "auto",
        allowed_origins=_parse_origins(os.getenv("ALLOWED_ORIGINS")),
        fake_threshold=float(os.getenv("FAKE_THRESHOLD", "0.5")),
        video_n_frames=int(os.getenv("VIDEO_N_FRAMES", "10")),
        video_min_faces=int(os.getenv("VIDEO_MIN_FACES", "3")),
        video_std_flag=float(os.getenv("VIDEO_STD_FLAG", "0.20")),
        max_image_mb=max_image_mb,
        max_video_mb=max_video_mb,
        max_image_bytes=max_image_mb * 1024 * 1024,
        max_video_bytes=max_video_mb * 1024 * 1024,
        max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "64000000")),
        upload_chunk_bytes=int(os.getenv("UPLOAD_CHUNK_BYTES", "1048576")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        app_version="2.0.0",
    )


settings = load_settings()
