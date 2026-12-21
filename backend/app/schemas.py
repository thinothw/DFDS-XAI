from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Human-readable error message.")
    request_id: Optional[str] = Field(
        default=None,
        description="Unique correlation ID matching the X-Request-ID header.",
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(
        ...,
        description="Operational status ('ok' when model is loaded, 'degraded' otherwise).",
    )
    model: str = Field(..., description="Backbone model identifier.")
    model_loaded: bool = Field(..., description="Whether model weights are loaded in memory.")
    device: str = Field(..., description="Active PyTorch compute device (cuda, mps, or cpu).")
    threshold: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fake probability threshold used for binary classification.",
    )
    version: str = Field(..., description="Semantic API version.")


class ModelMetrics(BaseModel):
    in_domain_accuracy: float = Field(
        default=0.9600,
        ge=0.0,
        le=1.0,
        description="Held-out identity-isolated in-domain test accuracy.",
    )
    in_domain_roc_auc: float = Field(
        default=0.9930,
        ge=0.0,
        le=1.0,
        description="Held-out identity-isolated in-domain test ROC-AUC.",
    )
    in_domain_f1: float = Field(
        default=0.9597,
        ge=0.0,
        le=1.0,
        description="Held-out identity-isolated in-domain binary F1 score.",
    )
    in_domain_test_samples: int = Field(
        default=21324,
        ge=1,
        description="Held-out in-domain test set sample count.",
    )
    dataset_images: int = Field(
        default=142837,
        ge=1,
        description="Published identity-isolated training/evaluation dataset image count.",
    )
    cross_domain_fintech_auc: float = Field(
        default=0.8901,
        ge=0.0,
        le=1.0,
        description="Weighted ROC-AUC across unseen FinTech-relevant FS + EFS manipulation methods.",
    )


class InferenceLimits(BaseModel):
    max_image_mb: int = Field(..., ge=1, description="Maximum allowed image upload size in MB.")
    max_video_mb: int = Field(..., ge=1, description="Maximum allowed video upload size in MB.")
    max_image_pixels: int = Field(
        ...,
        ge=1,
        description="Maximum allowed decoded image pixel area (width * height, default 64 MP).",
    )
    video_frames_sampled: int = Field(
        ...,
        ge=1,
        description="Maximum uniformly spaced frames sampled per video.",
    )
    video_min_faces: int = Field(
        ...,
        ge=1,
        description="Minimum frames with a qualifying detected face required for a video verdict.",
    )
    variance_flag_threshold: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Standard deviation threshold above which risk_flag='high_variance' is set.",
    )


class ModelInfoResponse(BaseModel):
    model_name: str = Field(..., description="Model display name.")
    architecture: str = Field(..., description="Backbone and custom classification head architecture.")
    input_resolution: str = Field(..., description="Standardized RGB face input tensor dimensions.")
    decision_threshold: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fake classification probability threshold.",
    )
    device: str = Field(..., description="Active PyTorch compute device.")
    gradcam_target_layer: str = Field(
        ...,
        description="Target Conv2d module hooked for Grad-CAM spatial attribution.",
    )
    checkpoint_epoch: Optional[int] = Field(
        default=None,
        ge=1,
        description="Training epoch stored in the loaded checkpoint.",
    )
    checkpoint_phase: Optional[int] = Field(
        default=None,
        ge=1,
        description="Transfer-learning phase stored in the loaded checkpoint.",
    )
    metrics: ModelMetrics = Field(..., description="Validated Run 5 benchmark metrics.")
    limits: InferenceLimits = Field(..., description="Active server-side upload and inference limits.")


class ImagePredictionResponse(BaseModel):
    prediction: Literal["Fake", "Real"] = Field(..., description="Binary classification verdict.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Predicted class probability in [0, 1] matching prediction.",
    )
    fake_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Softmax probability for class 0 (Fake).",
    )
    real_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Softmax probability for class 1 (Real).",
    )
    inference_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Server-side inference pipeline execution time in milliseconds.",
    )
    cropped_face: str = Field(
        ...,
        min_length=1,
        description="Base64-encoded PNG of the aligned 260x260 RetinaFace face crop.",
    )
    gradcam_heatmap: str = Field(
        ...,
        min_length=1,
        description="Base64-encoded PNG of the Grad-CAM spatial attribution overlay.",
    )


class FrameResult(BaseModel):
    frame_index: int = Field(..., ge=0, description="Zero-based index among sampled video frames.")
    fake_prob: float = Field(..., ge=0.0, le=1.0, description="Per-frame Fake softmax probability.")
    face_detection_conf: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="RetinaFace face detection confidence score for this frame.",
    )


class VideoPredictionResponse(BaseModel):
    prediction: Literal["Fake", "Real"] = Field(..., description="Aggregate binary classification verdict.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Predicted class probability in [0, 1] matching prediction.",
    )
    fake_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Face-confidence-weighted average Fake probability across valid frames.",
    )
    real_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Complement Real probability (1.0 - fake_probability).",
    )
    variance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Population standard deviation (ddof=0) of per-frame Fake probabilities.",
    )
    frames_analyzed: int = Field(
        ...,
        ge=1,
        description="Number of sampled frames containing a qualifying face.",
    )
    per_frame_results: List[FrameResult] = Field(
        ...,
        description="Per-frame Fake probability and face detection confidence breakdown.",
    )
    gradcam_heatmap: str = Field(
        ...,
        min_length=1,
        description="Base64-encoded PNG of the single most representative Grad-CAM overlay.",
    )
    gradcam_heatmaps: List[str] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="Up to 3 representative Grad-CAM overlays closest to the weighted mean.",
    )
    risk_flag: Optional[Literal["high_variance"]] = Field(
        default=None,
        description="Set to 'high_variance' when per-frame standard deviation exceeds threshold.",
    )
    inference_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Server-side video inference pipeline execution time in milliseconds.",
    )
