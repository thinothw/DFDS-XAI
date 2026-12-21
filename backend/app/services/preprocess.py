import base64
import io
import os
from pathlib import Path
from typing import Any, Optional, Tuple, Union
import warnings

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import cv2
import numpy as np
from PIL import Image
from retinaface import RetinaFace
import torch
from torchvision import transforms

from app.services.model import INFERENCE_LOCK

_CONFIDENCE_THRESHOLD = 0.90
_MIN_FACE_PX = 50
_PADDING = 20
_INPUT_SIZE = 260
_MAX_DETECT_SIDE = 1600
_FALLBACK_MIN_PAD_PX = 64
_FALLBACK_PAD_RATIO = 0.25

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

_BICUBIC_PIL = getattr(Image, "Resampling", Image).BICUBIC

_transform = transforms.Compose([
    transforms.Resize(
        (_INPUT_SIZE, _INPUT_SIZE),
        interpolation=transforms.InterpolationMode.BICUBIC,
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


class ImageTooLargeError(ValueError):
    """Raised when an image's width * height exceeds the configured pixel cap."""


def validate_image_dimensions(image_path: Path, max_pixels: int) -> Tuple[int, int]:
    """
    Lazily reads image header metadata via Pillow before full raster decoding to
    reject decompression bombs and malformed image headers.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(image_path) as img:
                width, height = img.size
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("Image pixel dimensions exceed maximum allowed limit.") from exc
    except Exception as exc:
        raise ValueError("File could not be decoded as an image.") from exc

    if width <= 0 or height <= 0:
        raise ValueError("File contains invalid image dimensions.")

    if width * height > max_pixels:
        raise ImageTooLargeError(
            f"Image resolution ({width}x{height}) exceeds maximum allowed {max_pixels} pixels."
        )

    return width, height


def _run_retinaface(image_bgr: np.ndarray) -> Any:
    with INFERENCE_LOCK:
        return RetinaFace.detect_faces(image_bgr)


def _extract_best_box(
    detections: Any,
    pad: int,
    scale: float,
    orig_w: int,
    orig_h: int,
) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
    if not isinstance(detections, dict):
        return None

    best_conf = -1.0
    best_box: Optional[Tuple[int, int, int, int]] = None

    for face_data in detections.values():
        conf: float = float(face_data.get("score", 0.0))
        if conf < _CONFIDENCE_THRESHOLD:
            continue

        raw_x1, raw_y1, raw_x2, raw_y2 = face_data["facial_area"]
        ox1 = (float(raw_x1) - float(pad)) / scale
        oy1 = (float(raw_y1) - float(pad)) / scale
        ox2 = (float(raw_x2) - float(pad)) / scale
        oy2 = (float(raw_y2) - float(pad)) / scale

        x1 = max(0, min(orig_w, int(round(ox1))))
        y1 = max(0, min(orig_h, int(round(oy1))))
        x2 = max(0, min(orig_w, int(round(ox2))))
        y2 = max(0, min(orig_h, int(round(oy2))))

        if (x2 - x1) < _MIN_FACE_PX or (y2 - y1) < _MIN_FACE_PX:
            continue

        if conf > best_conf:
            best_conf = conf
            best_box = (x1, y1, x2, y2)

    if best_box is None:
        return None
    return best_box, best_conf


def detect_and_crop_face(image_bgr: np.ndarray) -> Optional[Tuple[Image.Image, float]]:
    """
    Runs RetinaFace on a BGR numpy array with pre-downscaling for >1600px inputs
    and a proportional border-padded fallback pass for tightly cropped faces.
    Returns (RGB PIL crop, detection confidence) cropped strictly from the
    original unpadded full-resolution image, or None if no qualifying face exists.
    """
    orig_h, orig_w = image_bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        return None

    max_orig_side = max(orig_h, orig_w)
    if max_orig_side > _MAX_DETECT_SIDE:
        scale = float(_MAX_DETECT_SIDE) / float(max_orig_side)
        det_w = max(1, int(round(orig_w * scale)))
        det_h = max(1, int(round(orig_h * scale)))
        detect_img = cv2.resize(image_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        det_h, det_w = orig_h, orig_w
        detect_img = image_bgr

    detections = _run_retinaface(detect_img)
    match = _extract_best_box(
        detections,
        pad=0,
        scale=scale,
        orig_w=orig_w,
        orig_h=orig_h,
    )

    if match is None:
        pad = max(_FALLBACK_MIN_PAD_PX, int(round(_FALLBACK_PAD_RATIO * max(det_h, det_w))))
        border_mode = cv2.BORDER_REFLECT_101 if min(det_h, det_w) > 1 else cv2.BORDER_CONSTANT
        padded_img = cv2.copyMakeBorder(
            detect_img,
            pad,
            pad,
            pad,
            pad,
            borderType=border_mode,
        )
        padded_detections = _run_retinaface(padded_img)
        match = _extract_best_box(
            padded_detections,
            pad=pad,
            scale=scale,
            orig_w=orig_w,
            orig_h=orig_h,
        )

    if match is None:
        return None

    best_box, best_conf = match
    x1, y1, x2, y2 = best_box
    x1 = max(0, x1 - _PADDING)
    y1 = max(0, y1 - _PADDING)
    x2 = min(orig_w, x2 + _PADDING)
    y2 = min(orig_h, y2 + _PADDING)

    crop_bgr = image_bgr[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb), best_conf


def preprocess_face(pil_face: Image.Image) -> torch.Tensor:
    """Returns ImageNet-normalized tensor of shape [1, 3, 260, 260]."""
    return _transform(pil_face).unsqueeze(0)


def encode_face_crop_b64(face_crop_rgb: Union[Image.Image, np.ndarray]) -> str:
    """
    Encodes the aligned 260x260 RGB face crop as a base64 PNG string.
    """
    if isinstance(face_crop_rgb, np.ndarray):
        pil_img = Image.fromarray(face_crop_rgb)
    else:
        pil_img = face_crop_rgb

    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    if pil_img.size != (_INPUT_SIZE, _INPUT_SIZE):
        pil_img = pil_img.resize((_INPUT_SIZE, _INPUT_SIZE), _BICUBIC_PIL)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
