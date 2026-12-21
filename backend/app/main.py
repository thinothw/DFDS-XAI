from contextlib import asynccontextmanager
import logging
from pathlib import Path
import re
import time
from typing import Any, List, Literal, Optional, Set, Tuple
import uuid

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.schemas import (
    ErrorResponse,
    FrameResult,
    HealthResponse,
    ImagePredictionResponse,
    InferenceLimits,
    ModelInfoResponse,
    ModelMetrics,
    VideoPredictionResponse,
)
from app.services.gradcam import generate_gradcam_b64, get_target_layer_name
from app.services.model import (
    INFERENCE_LOCK,
    INPUT_RESOLUTION,
    MODEL_ARCHITECTURE,
    MODEL_NAME,
    clear_device_cache,
    get_device,
    get_model,
    get_model_metadata,
    is_model_loaded,
    load_model,
    run_inference,
)
from app.services.preprocess import (
    ImageTooLargeError,
    detect_and_crop_face,
    encode_face_crop_b64,
    preprocess_face,
    validate_image_dimensions,
)
from app.services.video import extract_frames

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("dfds.api")

_ALLOWED_IMAGE_EXT: Set[str] = {".jpg", ".jpeg", ".png", ".webp"}
_ALLOWED_VIDEO_EXT: Set[str] = {".mp4", ".mov", ".avi", ".mkv"}
_MP4_MOV_ATOMS = (b"ftyp", b"moov", b"mdat", b"wide", b"free")
_MAGIC_HEADER_BYTES = 12

_OPENAPI_TAGS = [
    {
        "name": "System",
        "description": "Liveness, readiness, benchmark metadata, and active runtime configuration.",
    },
    {
        "name": "Inference",
        "description": "Single-image and multi-frame video deepfake detection with Grad-CAM attribution.",
    },
]


def _clamp01(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def _remove(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _sweep_temp_dir(temp_dir: Optional[Path] = None) -> int:
    target = temp_dir if temp_dir is not None else settings.temp_dir
    target.mkdir(parents=True, exist_ok=True)
    removed = 0
    for entry in target.iterdir():
        if entry.name == ".gitkeep":
            continue
        if entry.is_file() or entry.is_symlink():
            try:
                entry.unlink(missing_ok=True)
                removed += 1
            except OSError:
                logger.warning("Could not delete stale file from temporary upload directory.")
    if removed > 0:
        logger.info("Swept %d stale temporary upload file(s).", removed)
    return removed


def _parse_phase_int(raw_phase: Any) -> Optional[int]:
    if raw_phase is None:
        return None
    if isinstance(raw_phase, int):
        return raw_phase
    match = re.search(r"(\d+)", str(raw_phase))
    return int(match.group(1)) if match else None


def _get_request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    if existing:
        return str(existing)
    generated = uuid.uuid4().hex[:12]
    request.state.request_id = generated
    return generated


@asynccontextmanager
async def lifespan(app: FastAPI):
    _sweep_temp_dir(settings.temp_dir)
    try:
        load_model(settings.model_path)
    except Exception as exc:
        logger.error("Model failed to load at startup; running in degraded mode: %s", exc)
    yield
    _sweep_temp_dir(settings.temp_dir)
    clear_device_cache()


app = FastAPI(
    title="DFDS-XAI Deepfake Detection API",
    description=(
        "EfficientNet-B2 deepfake detection engine with Grad-CAM spatial interpretability "
        "for FinTech KYC identity verification."
    ),
    version=settings.app_version,
    openapi_tags=_OPENAPI_TAGS,
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    start_perf = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled server exception [request_id=%s]", request_id)
        response = JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail="Internal server error",
                request_id=request_id,
            ).model_dump(),
        )

    duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/predict/"):
        response.headers["Cache-Control"] = "no-store"

    logger.info(
        "request_id=%s method=%s path=%s status=%d duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


# Added LAST so CORSMiddleware wraps outermost and attaches CORS headers on 2xx/4xx/5xx responses.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "X-Request-ID"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    request_id = _get_request_id(request)
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(detail=str(exc.detail), request_id=request_id).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    request_id = _get_request_id(request)
    parts: List[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()))
        msg = err.get("msg", "Invalid input")
        parts.append(f"{loc}: {msg}" if loc else str(msg))
    summary = "; ".join(parts) if parts else "Request validation failed."
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(detail=summary, request_id=request_id).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = _get_request_id(request)
    logger.exception("Unhandled exception [request_id=%s]", request_id)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(detail="Internal server error", request_id=request_id).model_dump(),
    )


def _validate_magic_bytes(header: bytes, media_type: Literal["image", "video"]) -> bool:
    if media_type == "image":
        if header.startswith(b"\xff\xd8\xff"):
            return True
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            return True
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            return True
        return False

    if media_type == "video":
        if len(header) >= 8 and header[4:8] in _MP4_MOV_ATOMS:
            return True
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI ":
            return True
        if header.startswith(b"\x1a\x45\xdf\xa3"):
            return True
        return False

    return False


async def _save_upload_validated(
    upload: UploadFile,
    allowed_exts: Set[str],
    max_bytes: int,
    media_type: Literal["image", "video"],
) -> Path:
    raw_filename = (upload.filename or "").strip()
    ext = Path(raw_filename).suffix.lower()
    if not raw_filename or ext not in allowed_exts:
        await upload.close()
        allowed_list = ", ".join(sorted(allowed_exts))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file extension. Allowed: {allowed_list}.",
        )

    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.temp_dir / f"{uuid.uuid4().hex}{ext}"
    chunk_size = min(settings.upload_chunk_bytes, max(64, max_bytes + 1))
    total_bytes = 0
    header_buf = bytearray()
    checked_header = False

    try:
        with dest.open("wb") as fh:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    if total_bytes == 0:
                        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
                    if not checked_header:
                        if not _validate_magic_bytes(bytes(header_buf), media_type):
                            raise HTTPException(
                                status_code=415,
                                detail=f"File signature does not match an allowed {media_type} format.",
                            )
                        checked_header = True
                    break

                if not checked_header:
                    needed = _MAGIC_HEADER_BYTES - len(header_buf)
                    if needed > 0:
                        header_buf.extend(chunk[:needed])
                    if len(header_buf) >= _MAGIC_HEADER_BYTES:
                        if not _validate_magic_bytes(bytes(header_buf), media_type):
                            raise HTTPException(
                                status_code=415,
                                detail=f"File signature does not match an allowed {media_type} format.",
                            )
                        checked_header = True

                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    limit_label = (
                        f"{max_bytes // (1024 * 1024)} MB"
                        if max_bytes >= 1024 * 1024
                        else f"{max_bytes} bytes"
                    )
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {limit_label}.",
                    )

                fh.write(chunk)
    except Exception:
        _remove(dest)
        raise
    finally:
        await upload.close()

    return dest


def _require_model_loaded() -> None:
    if not is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model checkpoint is not loaded. Service is temporarily unavailable.",
        )


def _run_image_pipeline(tmp_path: Path) -> ImagePredictionResponse:
    start_perf = time.perf_counter()

    try:
        try:
            validate_image_dimensions(tmp_path, settings.max_image_pixels)
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        image_bgr = cv2.imread(str(tmp_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=422, detail="File could not be decoded as an image.")

        detected = detect_and_crop_face(image_bgr)
        if detected is None:
            raise HTTPException(
                status_code=400,
                detail="No face detected in the image. Ensure the image contains a clear, forward-facing face.",
            )
        pil_face, _face_conf = detected

        cropped_face_b64 = encode_face_crop_b64(pil_face)
        face_tensor = preprocess_face(pil_face)

        with INFERENCE_LOCK:
            fake_prob, real_prob, _predicted_class = run_inference(face_tensor)
            fake_p = round(_clamp01(fake_prob), 6)
            real_p = round(_clamp01(real_prob), 6)
            is_fake = fake_p >= settings.fake_threshold
            class_idx = 0 if is_fake else 1
            model, device = get_model()
            gradcam_b64 = generate_gradcam_b64(model, device, face_tensor, class_idx=class_idx)

        label: Literal["Fake", "Real"] = "Fake" if is_fake else "Real"
        confidence = fake_p if is_fake else real_p
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)

        return ImagePredictionResponse(
            prediction=label,
            confidence=confidence,
            fake_probability=fake_p,
            real_probability=real_p,
            inference_time_ms=elapsed_ms,
            cropped_face=cropped_face_b64,
            gradcam_heatmap=gradcam_b64,
        )
    finally:
        clear_device_cache()


def _run_video_pipeline(tmp_path: Path) -> VideoPredictionResponse:
    start_perf = time.perf_counter()

    try:
        try:
            frames = extract_frames(tmp_path, n_frames=settings.video_n_frames)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        model, device = get_model()

        per_frame: List[FrameResult] = []
        face_tensors: List[Tuple[int, Any]] = []

        for frame_idx, frame_bgr in enumerate(frames):
            detected = detect_and_crop_face(frame_bgr)
            if detected is None:
                continue

            pil_face, face_conf = detected
            tensor = preprocess_face(pil_face)
            fake_prob, _real_prob, _predicted = run_inference(tensor)

            per_frame.append(
                FrameResult(
                    frame_index=frame_idx,
                    fake_prob=round(_clamp01(fake_prob), 6),
                    face_detection_conf=round(_clamp01(face_conf), 6),
                )
            )
            face_tensors.append((frame_idx, tensor))

        if len(per_frame) < settings.video_min_faces:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Only {len(per_frame)} frame(s) had a detectable face; "
                    f"minimum {settings.video_min_faces} required for a reliable verdict."
                ),
            )

        fake_probs = np.array([item.fake_prob for item in per_frame], dtype=np.float64)
        face_confs = np.array([item.face_detection_conf for item in per_frame], dtype=np.float64)

        weight_sum = float(face_confs.sum())
        weighted_avg = (
            float(np.average(fake_probs, weights=face_confs))
            if weight_sum > 0.0
            else float(np.mean(fake_probs))
        )
        fake_p = round(_clamp01(weighted_avg), 6)
        real_p = round(_clamp01(1.0 - fake_p), 6)
        variance = round(_clamp01(float(np.std(fake_probs))), 6)

        is_fake = fake_p >= settings.fake_threshold
        label: Literal["Fake", "Real"] = "Fake" if is_fake else "Real"
        confidence = fake_p if is_fake else real_p
        class_idx = 0 if is_fake else 1

        distances = np.abs(fake_probs - weighted_avg)
        top3_indices = np.argsort(distances)[:3]

        gradcam_heatmaps: List[str] = []
        with INFERENCE_LOCK:
            for idx in top3_indices:
                _, tensor_for_cam = face_tensors[int(idx)]
                gradcam_heatmaps.append(
                    generate_gradcam_b64(model, device, tensor_for_cam, class_idx=class_idx)
                )

        risk_flag: Optional[Literal["high_variance"]] = (
            "high_variance" if variance > settings.video_std_flag else None
        )
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)

        return VideoPredictionResponse(
            prediction=label,
            confidence=confidence,
            fake_probability=fake_p,
            real_probability=real_p,
            variance=variance,
            frames_analyzed=len(per_frame),
            per_frame_results=per_frame,
            gradcam_heatmap=gradcam_heatmaps[0],
            gradcam_heatmaps=gradcam_heatmaps,
            risk_flag=risk_flag,
            inference_time_ms=elapsed_ms,
        )
    finally:
        clear_device_cache()


@app.get(
    "/",
    tags=["System"],
    summary="Root liveness probe",
    response_model=HealthResponse,
)
def root_status() -> HealthResponse:
    loaded = is_model_loaded()
    device_str = str(get_model()[1]) if loaded else str(get_device())
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model=MODEL_NAME,
        model_loaded=loaded,
        device=device_str,
        threshold=settings.fake_threshold,
        version=settings.app_version,
    )


@app.get(
    "/health",
    tags=["System"],
    summary="Strict readiness health check",
    response_model=HealthResponse,
    responses={503: {"model": ErrorResponse, "description": "Model checkpoint not loaded."}},
)
def health_check() -> HealthResponse:
    _require_model_loaded()
    _, device = get_model()
    return HealthResponse(
        status="ok",
        model=MODEL_NAME,
        model_loaded=True,
        device=str(device),
        threshold=settings.fake_threshold,
        version=settings.app_version,
    )


@app.get(
    "/model-info",
    tags=["System"],
    summary="Model architecture, Run 5 benchmarks, and active runtime limits",
    response_model=ModelInfoResponse,
    responses={503: {"model": ErrorResponse, "description": "Model checkpoint not loaded."}},
)
def model_info() -> ModelInfoResponse:
    _require_model_loaded()
    model, device = get_model()
    meta = get_model_metadata()

    raw_epoch = meta.get("epoch")
    checkpoint_epoch = int(raw_epoch) if isinstance(raw_epoch, (int, float)) else None
    checkpoint_phase = _parse_phase_int(meta.get("phase"))

    return ModelInfoResponse(
        model_name=MODEL_NAME,
        architecture=MODEL_ARCHITECTURE,
        input_resolution=INPUT_RESOLUTION,
        decision_threshold=settings.fake_threshold,
        device=str(device),
        gradcam_target_layer=get_target_layer_name(model),
        checkpoint_epoch=checkpoint_epoch,
        checkpoint_phase=checkpoint_phase,
        metrics=ModelMetrics(),
        limits=InferenceLimits(
            max_image_mb=settings.max_image_mb,
            max_video_mb=settings.max_video_mb,
            max_image_pixels=settings.max_image_pixels,
            video_frames_sampled=settings.video_n_frames,
            video_min_faces=settings.video_min_faces,
            variance_flag_threshold=settings.video_std_flag,
        ),
    )


@app.post(
    "/predict/image",
    tags=["Inference"],
    summary="Single-image deepfake detection with Grad-CAM attribution",
    response_model=ImagePredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "No qualifying face detected in image."},
        413: {"model": ErrorResponse, "description": "Uploaded file exceeds maximum allowed size."},
        415: {"model": ErrorResponse, "description": "Unsupported file extension or magic-byte header."},
        422: {"model": ErrorResponse, "description": "Empty, corrupt, or oversized-dimension image."},
        503: {"model": ErrorResponse, "description": "Model checkpoint not loaded."},
    },
)
async def predict_image(request: Request, file: UploadFile = File(...)) -> ImagePredictionResponse:
    _require_model_loaded()
    tmp_path = await _save_upload_validated(
        file,
        allowed_exts=_ALLOWED_IMAGE_EXT,
        max_bytes=settings.max_image_bytes,
        media_type="image",
    )
    try:
        result = await run_in_threadpool(_run_image_pipeline, tmp_path)
    finally:
        _remove(tmp_path)

    logger.info(
        "request_id=%s media=image prediction=%s confidence=%.4f inference_time_ms=%.2f",
        _get_request_id(request),
        result.prediction,
        result.confidence,
        result.inference_time_ms,
    )
    return result


@app.post(
    "/predict/video",
    tags=["Inference"],
    summary="Multi-frame video deepfake detection with weighted aggregation and Grad-CAM",
    response_model=VideoPredictionResponse,
    responses={
        413: {"model": ErrorResponse, "description": "Uploaded file exceeds maximum allowed size."},
        415: {"model": ErrorResponse, "description": "Unsupported file extension or magic-byte header."},
        422: {"model": ErrorResponse, "description": "Empty, undecodable video, or fewer than 3 valid faces."},
        503: {"model": ErrorResponse, "description": "Model checkpoint not loaded."},
    },
)
async def predict_video(request: Request, file: UploadFile = File(...)) -> VideoPredictionResponse:
    _require_model_loaded()
    tmp_path = await _save_upload_validated(
        file,
        allowed_exts=_ALLOWED_VIDEO_EXT,
        max_bytes=settings.max_video_bytes,
        media_type="video",
    )
    try:
        result = await run_in_threadpool(_run_video_pipeline, tmp_path)
    finally:
        _remove(tmp_path)

    logger.info(
        "request_id=%s media=video frames=%d prediction=%s confidence=%.4f variance=%.4f risk_flag=%s inference_time_ms=%.2f",
        _get_request_id(request),
        result.frames_analyzed,
        result.prediction,
        result.confidence,
        result.variance,
        result.risk_flag or "none",
        result.inference_time_ms,
    )
    return result
