import asyncio
from dataclasses import replace
import io
from pathlib import Path
import sys
from typing import List
from unittest.mock import MagicMock
import warnings

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import app.main as main_module
import app.services.preprocess as preprocess_module
import app.services.video as video_module


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 140, 160)).save(buf, format="PNG")
    return buf.getvalue()


def _make_mp4_header_bytes(extra_payload: bytes = b"\x00" * 64) -> bytes:
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + extra_payload


def _non_gitkeep_temp_files(temp_dir: Path) -> List[Path]:
    if not temp_dir.exists():
        return []
    return [p for p in temp_dir.iterdir() if p.name != ".gitkeep"]


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1))
        self.classifier = nn.Linear(8, 2)


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    dummy_model = _DummyModel()
    dummy_device = torch.device("cpu")

    monkeypatch.setattr(main_module, "load_model", lambda *_args, **_kwargs: (dummy_model, dummy_device))
    monkeypatch.setattr(main_module, "is_model_loaded", lambda: True)
    monkeypatch.setattr(main_module, "get_model", lambda: (dummy_model, dummy_device))
    monkeypatch.setattr(
        main_module,
        "get_model_metadata",
        lambda: {"epoch": 19, "phase": "phase2", "best_val_loss": 0.1344},
    )
    monkeypatch.setattr(main_module, "get_target_layer_name", lambda _m: "features.8.0")
    monkeypatch.setattr(main_module, "clear_device_cache", lambda: None)

    with TestClient(main_module.app) as test_client:
        yield test_client

    assert _non_gitkeep_temp_files(main_module.settings.temp_dir) == []


def _assert_common_security_headers(response) -> None:
    assert response.headers.get("X-Request-ID")
    assert float(response.headers["X-Process-Time-Ms"]) >= 0.0
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"
    assert response.headers.get("Referrer-Policy") == "no-referrer"


def test_system_endpoints_and_headers(client: TestClient) -> None:
    assert main_module.settings.backend_dir.name == "backend"
    assert main_module.settings.model_path.parent.name == "models"
    assert main_module.settings.temp_dir.parent.name == "backend"
    assert main_module.settings.max_image_pixels == 64_000_000

    for path in ("/", "/health"):
        resp = client.get(path, headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        _assert_common_security_headers(resp)
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model"] == "EfficientNet-B2"
        assert body["model_loaded"] is True
        assert body["threshold"] == 0.5
        assert body["version"] == "2.0.0"

    disallowed = client.get("/health", headers={"Origin": "https://untrusted.example"})
    assert disallowed.status_code == 200
    assert "access-control-allow-origin" not in disallowed.headers

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    _assert_common_security_headers(info_resp)
    info = info_resp.json()
    assert info["model_name"] == "EfficientNet-B2"
    assert info["input_resolution"] == "260x260 RGB"
    assert info["gradcam_target_layer"] == "features.8.0"
    assert info["checkpoint_epoch"] == 19
    assert info["checkpoint_phase"] == 2
    assert info["limits"]["max_image_pixels"] == 64_000_000

    metrics = info["metrics"]
    assert metrics["in_domain_accuracy"] == pytest.approx(0.9600)
    assert metrics["in_domain_roc_auc"] == pytest.approx(0.9930)
    assert metrics["in_domain_f1"] == pytest.approx(0.9597)
    assert metrics["in_domain_test_samples"] == 21324
    assert metrics["dataset_images"] == 142837
    assert metrics["cross_domain_fintech_auc"] == pytest.approx(0.8901)


def test_degraded_mode_returns_503_with_error_schema(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main_module, "is_model_loaded", lambda: False)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["status"] == "degraded"
    assert root_resp.json()["model_loaded"] is False
    _assert_common_security_headers(root_resp)

    for get_path in ("/health", "/model-info"):
        resp = client.get(get_path)
        assert resp.status_code == 503
        _assert_common_security_headers(resp)
        payload = resp.json()
        assert "not loaded" in payload["detail"].lower()
        assert payload["request_id"] == resp.headers["X-Request-ID"]

    img_resp = client.post(
        "/predict/image",
        files={"file": ("face.png", _make_png_bytes(), "image/png")},
    )
    assert img_resp.status_code == 503
    assert img_resp.headers.get("Cache-Control") == "no-store"
    assert img_resp.json()["request_id"] == img_resp.headers["X-Request-ID"]

    vid_resp = client.post(
        "/predict/video",
        files={"file": ("clip.mp4", _make_mp4_header_bytes(), "video/mp4")},
    )
    assert vid_resp.status_code == 503
    assert vid_resp.headers.get("Cache-Control") == "no-store"
    assert vid_resp.json()["request_id"] == vid_resp.headers["X-Request-ID"]


def test_predict_image_valid_and_validation_errors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_face = Image.new("RGB", (80, 80), color=(200, 150, 120))
    monkeypatch.setattr(main_module, "detect_and_crop_face", lambda _bgr: (sample_face, 0.98))
    monkeypatch.setattr(main_module, "run_inference", lambda _tensor: (0.88, 0.12, 0))
    monkeypatch.setattr(main_module, "generate_gradcam_b64", lambda *_a, **_kw: "ZHVtbXlfY2Ft")

    ok_resp = client.post(
        "/predict/image",
        files={"file": ("valid.png", _make_png_bytes(64, 64), "image/png")},
    )
    assert ok_resp.status_code == 200
    _assert_common_security_headers(ok_resp)
    assert ok_resp.headers.get("Cache-Control") == "no-store"
    data = ok_resp.json()
    assert set(data.keys()) == {
        "prediction",
        "confidence",
        "fake_probability",
        "real_probability",
        "inference_time_ms",
        "cropped_face",
        "gradcam_heatmap",
    }
    assert data["prediction"] == "Fake"
    assert data["confidence"] == pytest.approx(0.88)
    assert data["fake_probability"] == pytest.approx(0.88)
    assert data["real_probability"] == pytest.approx(0.12)
    assert data["inference_time_ms"] >= 0.0
    assert len(data["cropped_face"]) > 16
    assert data["gradcam_heatmap"] == "ZHVtbXlfY2Ft"

    # Bad extension -> 415
    bad_ext = client.post(
        "/predict/image",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert bad_ext.status_code == 415

    # Spoofed .jpg with plain text bytes -> 415
    spoof_jpg = client.post(
        "/predict/image",
        files={"file": ("spoofed.jpg", b"not a real jpeg header at all", "image/jpeg")},
    )
    assert spoof_jpg.status_code == 415

    # Empty 0-byte .png -> 422
    empty_png = client.post(
        "/predict/image",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_png.status_code == 422

    # Corrupt PNG (valid magic header + garbage body) -> 422
    corrupt_png = client.post(
        "/predict/image",
        files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\ngarbage_corrupt_body", "image/png")},
    )
    assert corrupt_png.status_code == 422
    assert "temp_uploads" not in corrupt_png.json()["detail"]

    # No face detected -> 400
    monkeypatch.setattr(main_module, "detect_and_crop_face", lambda _bgr: None)
    no_face = client.post(
        "/predict/image",
        files={"file": ("blank.png", _make_png_bytes(64, 64), "image/png")},
    )
    assert no_face.status_code == 400

    assert _non_gitkeep_temp_files(main_module.settings.temp_dir) == []


def test_predict_image_oversized_bytes_and_pixel_bomb(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Oversized byte payload -> 413
    monkeypatch.setattr(
        main_module,
        "settings",
        replace(main_module.settings, max_image_bytes=1024),
    )
    oversized_payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 2048)
    too_big = client.post(
        "/predict/image",
        files={"file": ("huge.png", oversized_payload, "image/png")},
    )
    assert too_big.status_code == 413
    assert _non_gitkeep_temp_files(main_module.settings.temp_dir) == []

    # Pixel-dimension bomb rejected before cv2.imread runs -> 422
    monkeypatch.setattr(
        main_module,
        "settings",
        replace(main_module.settings, max_image_bytes=50 * 1024 * 1024, max_image_pixels=100),
    )
    imread_spy = MagicMock(side_effect=AssertionError("cv2.imread should not be called"))
    monkeypatch.setattr(main_module.cv2, "imread", imread_spy)

    bomb_resp = client.post(
        "/predict/image",
        files={"file": ("bomb.png", _make_png_bytes(20, 20), "image/png")},
    )
    assert bomb_resp.status_code == 422
    imread_spy.assert_not_called()
    assert _non_gitkeep_temp_files(main_module.settings.temp_dir) == []


def test_predict_video_real_verdict_consistency_variance_and_errors(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(4)]
    sample_face = Image.new("RGB", (80, 80), color=(150, 150, 150))

    # Per-frame fake probabilities: mean = 0.275 (< 0.5 -> Real), std = 0.305164 (> 0.20 -> high_variance)
    frame_fake_probs = iter([0.05, 0.10, 0.15, 0.80])

    monkeypatch.setattr(main_module, "extract_frames", lambda *_a, **_kw: dummy_frames)
    monkeypatch.setattr(main_module, "detect_and_crop_face", lambda _bgr: (sample_face, 0.95))
    monkeypatch.setattr(
        main_module,
        "run_inference",
        lambda _tensor: (
            lambda fp: (fp, 1.0 - fp, 0 if fp >= 0.5 else 1)
        )(next(frame_fake_probs)),
    )
    monkeypatch.setattr(main_module, "generate_gradcam_b64", lambda *_a, **_kw: "dmlkZW9fY2Ft")

    ok_resp = client.post(
        "/predict/video",
        files={"file": ("kyc.mp4", _make_mp4_header_bytes(), "video/mp4")},
    )
    assert ok_resp.status_code == 200
    _assert_common_security_headers(ok_resp)
    assert ok_resp.headers.get("Cache-Control") == "no-store"
    body = ok_resp.json()

    assert body["prediction"] == "Real"
    assert body["fake_probability"] == pytest.approx(0.275)
    assert body["real_probability"] == pytest.approx(0.725)
    # Confidence MUST equal real_probability (0.725), NOT fake_probability (0.275)
    assert body["confidence"] == pytest.approx(body["real_probability"])
    assert body["risk_flag"] == "high_variance"
    assert body["variance"] > 0.20
    assert body["frames_analyzed"] == 4
    assert len(body["gradcam_heatmaps"]) == 3
    assert body["gradcam_heatmap"] == "dmlkZW9fY2Ft"

    # Unsupported extension -> 415
    bad_ext = client.post(
        "/predict/video",
        files={"file": ("clip.webm", b"bad", "video/webm")},
    )
    assert bad_ext.status_code == 415

    # Spoofed .mp4 with invalid magic bytes -> 415
    spoof_mp4 = client.post(
        "/predict/video",
        files={"file": ("spoof.mp4", b"plain text pretending to be mp4 video", "video/mp4")},
    )
    assert spoof_mp4.status_code == 415

    # Fewer than 3 detected faces -> 422
    detections_iter = iter([(sample_face, 0.96), None, (sample_face, 0.94), None])
    monkeypatch.setattr(main_module, "detect_and_crop_face", lambda _bgr: next(detections_iter))
    monkeypatch.setattr(main_module, "run_inference", lambda _tensor: (0.2, 0.8, 1))
    few_faces = client.post(
        "/predict/video",
        files={"file": ("few.mp4", _make_mp4_header_bytes(), "video/mp4")},
    )
    assert few_faces.status_code == 422
    assert "minimum 3" in few_faces.json()["detail"]

    # Oversized video -> 413
    monkeypatch.setattr(
        main_module,
        "settings",
        replace(main_module.settings, max_video_bytes=1024),
    )
    huge_mp4 = _make_mp4_header_bytes(b"\x00" * 2048)
    too_large = client.post(
        "/predict/video",
        files={"file": ("huge.mp4", huge_mp4, "video/mp4")},
    )
    assert too_large.status_code == 413
    assert _non_gitkeep_temp_files(main_module.settings.temp_dir) == []


def test_predict_video_undecodable_stream_sanitizes_internal_paths(
    client: TestClient,
) -> None:
    # Uses the real extract_frames implementation on an invalid MP4 body
    corrupt_mp4 = _make_mp4_header_bytes(b"corrupt_unreadable_stream_bytes")
    resp = client.post(
        "/predict/video",
        files={"file": ("broken.mp4", corrupt_mp4, "video/mp4")},
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "temp_uploads" not in detail
    assert str(main_module.settings.temp_dir) not in detail
    assert _non_gitkeep_temp_files(main_module.settings.temp_dir) == []


def test_video_extract_frames_deduplicates_short_videos_and_releases_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = False
    monkeypatch.setattr(video_module.cv2, "VideoCapture", lambda _p: fake_cap)

    with pytest.raises(ValueError) as exc_info:
        video_module.extract_frames("temp_uploads/secret_internal_name.mp4", n_frames=10)
    assert "temp_uploads" not in str(exc_info.value)
    assert "secret_internal_name" not in str(exc_info.value)
    fake_cap.release.assert_called_once()

    # Short 3-frame video with n_frames=10 should seek only 3 unique indices (0, 1, 2)
    short_cap = MagicMock()
    short_cap.isOpened.return_value = True
    short_cap.get.return_value = 3
    short_cap.read.return_value = (True, np.zeros((32, 32, 3), dtype=np.uint8))
    monkeypatch.setattr(video_module.cv2, "VideoCapture", lambda _p: short_cap)

    frames = video_module.extract_frames("dummy.mp4", n_frames=10)
    assert len(frames) == 3
    assert short_cap.read.call_count == 3
    short_cap.release.assert_called_once()


def test_startup_sweep_removes_seeded_stale_temp_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_dir = main_module.settings.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)
    stale_file = temp_dir / "stale_orphan_from_prior_crash.tmp"
    stale_file.write_bytes(b"orphan")
    assert stale_file.exists()

    monkeypatch.setattr(main_module, "load_model", lambda *_a, **_kw: None)
    with TestClient(main_module.app):
        assert not stale_file.exists()

    assert _non_gitkeep_temp_files(temp_dir) == []


def test_detect_and_crop_face_fallback_padding_and_highres_downscale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Tight 260x260 face: Pass 1 returns empty -> Pass 2 runs on padded 390x390 and clamps back to [0, 260]
    tight_bgr = np.full((260, 260, 3), (40, 90, 160), dtype=np.uint8)
    seen_shapes: List[tuple] = []

    def fake_detect_tight(img: np.ndarray):
        seen_shapes.append(img.shape)
        if len(seen_shapes) == 1:
            return {}
        # pad = max(64, round(0.25 * 260)) = 65 -> padded shape (390, 390, 3)
        # Box extends into top/bottom border: y1=50 (-15), y2=335 (270), x1=115 (50), x2=275 (210)
        return {"face_1": {"score": 0.9997, "facial_area": [115, 50, 275, 335]}}

    monkeypatch.setattr(preprocess_module.RetinaFace, "detect_faces", fake_detect_tight)
    res_tight = preprocess_module.detect_and_crop_face(tight_bgr)
    assert res_tight is not None
    crop_pil, conf = res_tight
    assert seen_shapes == [(260, 260, 3), (390, 390, 3)]
    assert conf == pytest.approx(0.9997)
    # Clamped box [50, 0, 210, 260] + 20px padding -> [30, 0, 230, 260] -> width 200, height 260
    assert crop_pil.size == (200, 260)
    # Verify crop comes strictly from original RGB pixels (160, 90, 40)
    assert crop_pil.getpixel((0, 0)) == (160, 90, 40)
    assert crop_pil.getpixel((199, 259)) == (160, 90, 40)

    # 2. High-res 3200x2400 portrait: pre-downscaled to 1600x1200 (scale=0.5), cropped from full-res original
    highres_bgr = np.zeros((2400, 3200, 3), dtype=np.uint8)
    highres_bgr[1000:1800, 1200:1800] = (15, 210, 45)  # BGR -> RGB (45, 210, 15)
    highres_shapes: List[tuple] = []

    def fake_detect_highres(img: np.ndarray):
        highres_shapes.append(img.shape)
        return {"face_1": {"score": 0.995, "facial_area": [600, 500, 900, 900]}}

    monkeypatch.setattr(preprocess_module.RetinaFace, "detect_faces", fake_detect_highres)
    res_highres = preprocess_module.detect_and_crop_face(highres_bgr)
    assert res_highres is not None
    hr_crop, hr_conf = res_highres
    assert highres_shapes == [(1200, 1600, 3)]
    assert hr_conf == pytest.approx(0.995)
    # Rescaled [1200, 1000, 1800, 1800] + 20px pad -> [1180, 980, 1820, 1820] -> (640, 840)
    assert hr_crop.size == (640, 840)
    assert hr_crop.getpixel((320, 420)) == (45, 210, 15)


def test_validate_image_dimensions_suppresses_pillow_bomb_warning_below_64mp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_file = tmp_path / "photo_48mp.jpg"
    dummy_file.write_bytes(b"\xff\xd8\xff\xd9")

    class _FakeImgCtx:
        size = (8064, 6048)  # 48,771,072 px (< 64,000,000)

        def __enter__(self):
            warnings.warn("48MP warning", Image.DecompressionBombWarning)
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(preprocess_module.Image, "open", lambda _p: _FakeImgCtx())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dims = preprocess_module.validate_image_dimensions(dummy_file, 64_000_000)

    assert dims == (8064, 6048)
    bomb_warnings = [w for w in caught if issubclass(w.category, Image.DecompressionBombWarning)]
    assert bomb_warnings == []

    with pytest.raises(preprocess_module.ImageTooLargeError):
        preprocess_module.validate_image_dimensions(dummy_file, 40_000_000)


def test_predict_image_honors_custom_fake_threshold(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_face = Image.new("RGB", (80, 80), color=(180, 140, 120))
    captured_class_idx: List[int] = []

    monkeypatch.setattr(
        main_module,
        "settings",
        replace(main_module.settings, fake_threshold=0.80),
    )
    monkeypatch.setattr(main_module, "detect_and_crop_face", lambda _bgr: (sample_face, 0.99))
    # argmax would return 0 ("Fake"), but fake_prob=0.65 < fake_threshold=0.80 -> must be "Real"
    monkeypatch.setattr(main_module, "run_inference", lambda _tensor: (0.65, 0.35, 0))

    def fake_gradcam(_model, _device, _tensor, class_idx: int) -> str:
        captured_class_idx.append(class_idx)
        return "ZHVtbXlfY2Ft"

    monkeypatch.setattr(main_module, "generate_gradcam_b64", fake_gradcam)

    resp = client.post(
        "/predict/image",
        files={"file": ("face.png", _make_png_bytes(64, 64), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] == "Real"
    assert body["fake_probability"] == pytest.approx(0.65)
    assert body["real_probability"] == pytest.approx(0.35)
    assert body["confidence"] == pytest.approx(0.35)
    assert captured_class_idx == [1]


def test_fragmented_upload_chunks_pass_magic_byte_validation(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Force 3-byte read chunks (< 12 bytes required for full magic-byte buffer)
    monkeypatch.setattr(
        main_module,
        "settings",
        replace(main_module.settings, upload_chunk_bytes=3),
    )
    sample_face = Image.new("RGB", (80, 80), color=(190, 150, 130))
    monkeypatch.setattr(main_module, "detect_and_crop_face", lambda _bgr: (sample_face, 0.97))
    monkeypatch.setattr(main_module, "run_inference", lambda _tensor: (0.10, 0.90, 1))
    monkeypatch.setattr(main_module, "generate_gradcam_b64", lambda *_a, **_kw: "ZHVtbXlfY2Ft")

    # 1. End-to-end /predict/image with 3-byte streaming chunks on a valid WEBP (12-byte RIFF....WEBP header)
    webp_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(webp_buf, format="WEBP")
    webp_bytes = webp_buf.getvalue()
    assert webp_bytes[:4] == b"RIFF" and webp_bytes[8:12] == b"WEBP"

    ok_resp = client.post(
        "/predict/image",
        files={"file": ("fragmented.webp", webp_bytes, "image/webp")},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["prediction"] == "Real"

    # 2. Direct _save_upload_validated check with custom 2-byte chunked async reader & spoofed short EOF
    class _FragmentedUpload:
        def __init__(self, filename: str, chunks: List[bytes]) -> None:
            self.filename = filename
            self._chunks = list(chunks)
            self.closed = False

        async def read(self, _size: int = -1) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

        async def close(self) -> None:
            self.closed = True

    valid_upload = _FragmentedUpload(
        "tiny.png",
        [b"\x89P", b"NG", b"\r\n", b"\x1a\n", b"payload"],
    )
    saved_path = asyncio.run(
        main_module._save_upload_validated(
            valid_upload,  # type: ignore[arg-type]
            allowed_exts={".png"},
            max_bytes=1024,
            media_type="image",
        )
    )
    assert saved_path.is_file()
    assert valid_upload.closed is True
    saved_path.unlink(missing_ok=True)

    short_invalid = _FragmentedUpload("bad.png", [b"ba", b"d!"])
    with pytest.raises(main_module.HTTPException) as exc_info:
        asyncio.run(
            main_module._save_upload_validated(
                short_invalid,  # type: ignore[arg-type]
                allowed_exts={".png"},
                max_bytes=1024,
                media_type="image",
            )
        )
    assert exc_info.value.status_code == 415
    assert short_invalid.closed is True
    assert _non_gitkeep_temp_files(main_module.settings.temp_dir) == []
