import logging
from pathlib import Path
import threading
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models

from app.config import settings

logger = logging.getLogger(__name__)

MODEL_NAME = "EfficientNet-B2"
MODEL_ARCHITECTURE = "EfficientNet-B2 (Dropout p=0.3 -> Linear 1408->2)"
INPUT_RESOLUTION = "260x260 RGB"
_IN_FEATURES = 1408
_DROPOUT = 0.3
_NUM_CLASSES = 2
_METADATA_KEYS = (
    "epoch",
    "phase",
    "best_val_loss",
    "best_val_acc",
    "best_val_f1",
    "best_val_auc",
)

INFERENCE_LOCK = threading.RLock()

_model: Optional[nn.Module] = None
_device: Optional[torch.device] = None
_model_metadata: Dict[str, Any] = {}


def get_device() -> torch.device:
    forced = settings.force_device
    if forced in ("cuda", "mps", "cpu"):
        return torch.device(forced)
    if forced != "auto":
        logger.warning("Unrecognized FORCE_DEVICE='%s'; falling back to auto selection.", forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint_path: Optional[Path] = None) -> Tuple[nn.Module, torch.device]:
    global _model, _device, _model_metadata

    resolved_path = checkpoint_path if checkpoint_path is not None else settings.model_path
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at '{resolved_path}'.")

    with INFERENCE_LOCK:
        device = get_device()

        net = models.efficientnet_b2(weights=None)
        net.classifier = nn.Sequential(
            nn.Dropout(_DROPOUT),
            nn.Linear(_IN_FEATURES, _NUM_CLASSES),
        )

        checkpoint = torch.load(resolved_path, map_location=device, weights_only=True)
        metadata: Dict[str, Any] = {}
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            for key in _METADATA_KEYS:
                if key in checkpoint:
                    metadata[key] = checkpoint[key]
        else:
            state_dict = checkpoint

        net.load_state_dict(state_dict)

        # requires_grad=True on all params so Grad-CAM backward reaches model.features
        for param in net.parameters():
            param.requires_grad_(True)

        net.to(device)
        net.eval()

        _model = net
        _device = device
        _model_metadata = metadata

        logger.info(
            "Loaded %s checkpoint on device=%s (epoch=%s, phase=%s).",
            MODEL_NAME,
            device,
            metadata.get("epoch", "unknown"),
            metadata.get("phase", "unknown"),
        )
        return _model, _device


def is_model_loaded() -> bool:
    return _model is not None and _device is not None


def get_model() -> Tuple[nn.Module, torch.device]:
    if _model is None or _device is None:
        raise RuntimeError("Model is not loaded")
    return _model, _device


def get_model_metadata() -> Dict[str, Any]:
    return dict(_model_metadata)


def clear_device_cache() -> None:
    active_device = _device
    if active_device is None:
        return
    if active_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif active_device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def run_inference(tensor: torch.Tensor) -> Tuple[float, float, int]:
    """
    Returns (fake_prob, real_prob, predicted_class_idx).
    Uses torch.no_grad under INFERENCE_LOCK; Grad-CAM runs its own locked pass.
    """
    with INFERENCE_LOCK:
        model, device = get_model()
        tensor_on_device = tensor.to(device)
        with torch.no_grad():
            logits = model(tensor_on_device)
            probs = torch.softmax(logits, dim=1)[0]
        fake_prob = float(probs[0].item())
        real_prob = float(probs[1].item())
        predicted = int(torch.argmax(probs).item())
        return fake_prob, real_prob, predicted
