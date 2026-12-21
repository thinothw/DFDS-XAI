import base64
import io
import os
from pathlib import Path
from typing import Optional, Tuple, Union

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


def detect_and_crop_face(image_bgr: np.ndarray) -> Optional[Tuple[Image.Image, float]]:
    """
    Runs RetinaFace on a BGR numpy array.
    Returns (RGB PIL crop, detection confidence) for the highest-confidence face
    that meets the thresholds, or None if no qualifying face is found.
    """
    with INFERENCE_LOCK:
        detections = RetinaFace.detect_faces(image_bgr)

    if not isinstance(detections, dict):
        return None

    best_conf = -1.0
    best_box: Optional[Tuple[int, int, int, int]] = None

    for face_data in detections.values():
        conf: float = float(face_data.get("score", 0.0))
        if conf < _CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = face_data["facial_area"]
        w, h = x2 - x1, y2 - y1
        if w < _MIN_FACE_PX or h < _MIN_FACE_PX:
            continue

        if conf > best_conf:
            best_conf = conf
            best_box = (int(x1), int(y1), int(x2), int(y2))

    if best_box is None:
        return None

    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = best_box
    x1 = max(0, x1 - _PADDING)
    y1 = max(0, y1 - _PADDING)
    x2 = min(img_w, x2 + _PADDING)
    y2 = min(img_h, y2 + _PADDING)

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
