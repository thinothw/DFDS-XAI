# DFDS-XAI - Deepfake Detection System with Spatial Interpretability

**Deepfake Detection for FinTech Identity Verification: A Transfer Learning Approach with Spatial Interpretability**

An open-source deepfake detection system (`v2.0.0`) built for FinTech KYC (Know Your Customer) identity verification workflows. Powered by an EfficientNet-B2 Run 5 model trained via two-phase transfer learning on 142,837 graph-isolated face images, served through a hardened FastAPI v2 inference backend with Grad-CAM spatial attribution heatmaps and a dual-theme React verification workstation.

---

## Published Artifacts

Both the finalized Run 5 inference weights and the preprocessed identity-isolated dataset are publicly hosted on Hugging Face.

- **Model Weights (`pytorch_model.bin`):** [ThinothW/DFDS-EfficientNet-B2-Deepfake-Detection-Engine](https://huggingface.co/ThinothW/DFDS-EfficientNet-B2-Deepfake-Detection-Engine)
- **Dataset (142,837 Face Images):** [ThinothW/Deepfake-Identity-Isolated-Dataset-PreP](https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP)
- **HuggingFace Profile:** [ThinothW](https://huggingface.co/ThinothW)

---

## Interface

https://github.com/user-attachments/assets/8de7d044-a165-4911-bfe1-a96d2ae994f3

| Landing View and Swiss Grid Cover (Dark Mode) | Single-Image Verdict, RetinaFace Crop and Grad-CAM (Light Mode) |
| :---: | :---: |
| ![Landing View and Swiss Grid Cover (Dark Mode)](docs/assets/hero-dark.png) | ![Single-Image Verdict, RetinaFace Crop and Grad-CAM (Light Mode)](docs/assets/image-result-light.png) |
| **10-Frame Video Analysis and Top-3 Grad-CAM Overlays (Dark Mode)** | **Benchmarks and Telemetry (Light Mode)** |
| ![10-Frame Video Analysis and Top-3 Grad-CAM Overlays (Dark Mode)](docs/assets/video-result-dark.png) | ![Benchmarks and Telemetry (Light Mode)](docs/assets/light-mode.png) |

---

## Model Architecture and Data Pipeline

- **Backbone and Classification Head:** ImageNet-pretrained EfficientNet-B2 with a custom classification head (`Dropout(p=0.3)` + `Linear(1408, 2)`).
- **Training Protocol:** Two-phase transfer learning on AWS SageMaker AI (`CrossEntropyLoss`, `AdamW`). Best checkpoint selected at **Phase 2, Epoch 19/40** (`LR: 5.0e-06`, Train Loss: `0.0650`, Val Loss: `0.1344`, Val Acc: `95.72%`, Val AUC: `99.17%`).
- **Data Integrity and Leakage Prevention:** Built on **142,837** `260x260` RetinaFace crops (`conf >= 0.90`), Laplacian blur filtering (threshold `25.0`), BK-tree pHash deduplication, and undirected graph identity isolation to enforce zero cross-split and cross-method identity leakage.
- **Spatial Interpretability (XAI):** Grad-CAM hooks directly into the final `Conv2d` layer of `model.features` to return base64 attribution heatmaps highlighting the facial regions driving each prediction.

---

## Backend Engineering and Security Hardening

- **Safe Model Loading and Readiness:** Loads `best_effnetb2.pth` using `torch.load(..., weights_only=True)`, extracts checkpoint epoch and phase metadata, auto-selects `CUDA -> MPS -> CPU` (overridable via `FORCE_DEVICE`), and starts cleanly in `degraded` mode (`GET /health`, `GET /model-info`, and `/predict/*` return `503`) if weights are missing.
- **Thread-Safe Non-Blocking Inference:** Serializes RetinaFace, EfficientNet-B2, and Grad-CAM hook lifecycles under a shared `threading.RLock()` (`INFERENCE_LOCK`), offloads blocking compute via `run_in_threadpool`, clears gradients via `model.zero_grad(set_to_none=True)`, and releases accelerator memory with `clear_device_cache()` in `finally` blocks.
- **Upload Validation and Decode Guards:** Streams uploads in `1 MiB` chunks with hard `50 MB` image and `500 MB` video caps (`413`), buffers up to 12 header bytes across chunks for magic-byte verification (JPEG, PNG, WEBP, MP4, MOV, AVI, MKV -> `415`), enforces a lazy Pillow pre-decode `64 MP` (`64,000,000` pixels) limit (`422`), and deletes temporary files per request plus on startup and shutdown sweeps.
- **High-Resolution and Tight-Crop Resilience:** Pre-downscales images exceeding `1600px` on the longest side strictly for RetinaFace detection to avoid full-resolution RAM duplication while cropping from the original full-resolution image, and runs a proportional border-padding fallback (`>= 64px` or `25%`) clamped back to original unpadded coordinates when Pass 1 misses tightly cropped faces.
- **Typed Contracts and HTTP Hardening:** Enforces Pydantic response and error schemas (`HealthResponse`, `ModelInfoResponse`, `ImagePredictionResponse`, `VideoPredictionResponse`, `ErrorResponse`), attaches `X-Request-ID`, `X-Process-Time-Ms`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/predict/*`, and applies explicit CORS origin allowlists.

---

## Frontend Architecture

- **Grid System and Dual Theme:** Zero-radius Swiss/Bauhaus layout aligned on a `max-w-[1280px]` 4-column hairline grid with CSS custom-property tokens (`src/styles/tokens.css`) supporting Dark (`#09090B`) and Light (`#FFFFFF`) themes with `#0038FF` accents persisted in `localStorage`.
- **Offline Typography and Smooth Scroll:** Locally bundled `@fontsource/inter` and `@fontsource/roboto-mono` fonts (no external font CDN dependencies) paired with Lenis smooth scrolling (`useSmoothScroll.js`) and `IntersectionObserver` scroll reveals that respect `prefers-reduced-motion`.
- **Live Telemetry and Verification Workspace:** Pulls model metrics, active compute device, and server upload limits dynamically from `GET /model-info` (with automatic re-sync if the backend recovers after page load), displays side-by-side `260x260` RetinaFace crops and Grad-CAM overlays, 10-frame video breakdowns with `HIGH VARIANCE` flags, and amber `CAPTURE GUIDANCE` prompts for HTTP `400` face-framing checks.

---

## Performance Benchmarks

The finalized Run 5 model (`best_effnetb2.pth`) was evaluated on a strictly identity-isolated in-domain test set, followed by cross-dataset generalization testing across 8 entirely unseen manipulation methods from the DF40 benchmark.

### 1. In-Domain Test Results

Evaluated on the held-out in-domain test split using the best Phase 2 checkpoint (Epoch 19, Val Loss: `0.1344`).

| Scope | Accuracy | ROC-AUC | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fake (0)** | N/A | N/A | 0.9563 | 0.9644 | 0.9603 |
| **Real (1)** | N/A | N/A | 0.9638 | 0.9555 | 0.9597 |
| **Overall (Macro)** | **96.00%** | **99.30%** | **0.9601** | **0.9600** | **0.9600** |

### 2. Cross-Dataset Evaluation (Generalization)

Evaluated on `N = 6,216` images across 8 previously unseen manipulation methods to measure real-world generalization.

| Scope | Accuracy | ROC-AUC | Precision | Recall | F1 Score | Support |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Fake (0)** | N/A | N/A | 0.8345 | 0.4479 | 0.5829 | 3,108 |
| **Real (1)** | N/A | N/A | 0.6227 | 0.9112 | 0.7398 | 3,108 |
| **Pooled (Macro)** | **67.95%** | **71.50%** *(75.68% weighted)* | **0.7286** | **0.6795** | **0.6614** | **6,216** |

**Per-Method Breakdown:**

This table highlights strong generalization against unseen diffusion-based generation (MidJourney, CollabDiff) and the expected drop-off on out-of-distribution GAN and StyleGAN latent-editing methods (StarGAN-v2, StyleCLIP, whichfaceisreal).

| Method | Samples (N) | Accuracy | F1 Score | ROC-AUC | Fake Det% | Real Det% |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MidJourney** | 742 | 93.13% | 0.9266 | 0.9961 | 99.5% | 86.8% |
| **CollabDiff** | 800 | 83.13% | 0.8525 | 0.9709 | 68.8% | 97.5% |
| **HeyGen** | 800 | 70.50% | 0.7526 | 0.8172 | 51.2% | 89.8% |
| **StarGAN** | 794 | 74.81% | 0.7831 | 0.8545 | 58.7% | 90.9% |
| **DeepFaceLab** | 702 | 69.37% | 0.6805 | 0.7692 | 73.5% | 65.2% |
| **StarGAN-v2** | 800 | 52.75% | 0.6730 | 0.6200 | 8.2% | 97.2% |
| **StyleClip** | 778 | 51.54% | 0.6696 | 0.5650 | 4.9% | 98.2% |
| **whichfaceisreal** | 800 | 50.00% | 0.6667 | 0.4759 | 0.0% | 100.0% |

### Isolated Cross-Dataset Generalization by Manipulation Category (Run 5)

| Subset | Accuracy | Weighted AUC | Support (N) |
| :--- | :--- | :--- | :--- |
| **All 8 methods (weighted avg)** | 67.95% | 0.7568 | 6,216 |
| **EFS training-similar (CollabDiff + MidJourney)** | 87.93% | 0.9830 | 1,542 |
| **Face Swap (DeepFaceLab + HeyGen)** | 69.97% | 0.7948 | 1,502 |
| **FS + EFS combined (FinTech-relevant)** | 79.07% | 0.8901 | 3,044 |
| **GAN-based unseen (StarGAN family)** | 57.28% | 0.6289 | 3,172 |

---

## Project Structure

```text
DFDS-XAI/
├── backend/
│   ├── app/
│   │   ├── config.py                # Frozen environment settings and safety limits
│   │   ├── main.py                  # Hardened FastAPI v2 routes, middleware, and upload guards
│   │   ├── schemas.py               # Strict Pydantic v2 response and error contracts
│   │   └── services/
│   │       ├── model.py             # Thread-safe EfficientNet-B2 loader (CUDA / MPS / CPU)
│   │       ├── gradcam.py           # RLock-guarded Grad-CAM attribution heatmap generator
│   │       ├── preprocess.py        # 64 MP guard, RetinaFace detection, fallback pad, and crop
│   │       └── video.py             # Deduplicated uniform video frame extraction
│   ├── models/
│   │   └── best_effnetb2.pth        # Download from Hugging Face and place here (gitignored)
│   ├── tests/
│   │   └── test_api.py              # 12 automated API, security, and contract tests
│   ├── .env.example                 # Documented backend configuration defaults
│   ├── requirements.txt             # Production Python dependencies (headless OpenCV)
│   └── requirements-dev.txt         # Test suite dependencies (pytest, httpx)
├── frontend/
│   ├── public/
│   │   └── favicon.svg
│   ├── src/
│   │   ├── api/
│   │   │   └── client.js            # Axios v2 API client and error normalizer
│   │   ├── components/
│   │   │   ├── Header.jsx           # Sticky 4-column header, status readout, and theme toggle
│   │   │   ├── HeroTelemetry.jsx    # Full-viewport cover and live /model-info ledger
│   │   │   ├── UploadPanel.jsx      # Drag-and-drop media staging and eKYC capture notices
│   │   │   ├── ImageResultView.jsx  # Single-image verdict, 260x260 crop, and Grad-CAM view
│   │   │   ├── VideoResultView.jsx  # 10-frame temporal breakdown and top-3 Grad-CAM grid
│   │   │   ├── SpecSheet.jsx        # Live 4-stage pipeline matrix and Run 5 benchmark table
│   │   │   └── RevealBlock.jsx      # Reduced-motion-aware scroll reveal wrapper
│   │   ├── hooks/
│   │   │   └── useSmoothScroll.js   # Lenis inertial smooth-scroll hook
│   │   ├── styles/
│   │   │   └── tokens.css           # Dark and Light CSS custom-property design tokens
│   │   ├── App.jsx                  # Root verification workspace and state orchestration
│   │   ├── index.css                # Global 0px geometry, scan-bar, and grid utilities
│   │   └── main.jsx                 # Bundled Inter and Roboto Mono font imports and mount
│   ├── index.html
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.js
├── docs/
│   └── assets/                      # Interface screenshots referenced by README
├── pipeline/
│   ├── preprocess.py                        # Identity-graph split, frame extraction, and RetinaFace crop engine
│   ├── train_test.py                        # Run 5 two-phase EfficientNet-B2 training, eval, and Grad-CAM
│   ├── cross_domain_generalization_test.py  # Zero-shot evaluation across 8 unseen DF40 methods
│   └── requirements.txt                     # ML pipeline dependencies
├── notebooks/
│   ├── Preprocessing.ipynb                           # Primary dataset extraction and deduplication
│   ├── DF40-FS-Preprocessing.ipynb                   # Run 5 DF40 FF++ face-swap integration
│   ├── Training-Test-Run5.ipynb                      # Final Run 5 two-phase training and in-domain eval
│   ├── Cross-Domain-Generalization-Test.ipynb        # 8-method unseen DF40 generalization eval
│   └── archive/                                      # Earlier sandbox and Run 1-4 training notebooks
├── .gitattributes
├── .gitignore
├── LICENSE
└── README.md
```

---

## Reproducible ML Pipeline

The `pipeline/` directory contains the standalone Python implementation of the Run 5 pipeline, preserving exact algorithmic, preprocessing, and hyperparameter parity with the original SageMaker notebooks in `notebooks/` (which retain full execution logs and rendered charts).

| Script | Stage | Source Notebook(s) |
| :--- | :--- | :--- |
| `pipeline/preprocess.py` | Undirected identity-graph split, frame sampling, RetinaFace crop, blur filter and BK-tree pHash deduplication | `Preprocessing.ipynb` + `DF40-FS-Preprocessing.ipynb` |
| `pipeline/train_test.py` | Two-phase EfficientNet-B2 transfer learning, AMP, checkpointing, in-domain test and Grad-CAM | `Training-Test-Run5.ipynb` |
| `pipeline/cross_domain_generalization_test.py` | Zero-shot evaluation across 8 unseen DF40 manipulation methods | `Cross-Domain-Generalization-Test.ipynb` |

Install pipeline dependencies:

```bash
pip install -r pipeline/requirements.txt
```

### 1. Identity-Aware Preprocessing

```bash
# 1. Build undirected identity graph and export 70/15/15 split manifest
python3 pipeline/preprocess.py split \
  --real-dir data/raw_videos/real \
  --fake-dir data/raw_videos/fake \
  --output-manifest work/split_manifest.json

# 2. Sample video frames (30/real, 10/fake)
python3 pipeline/preprocess.py extract-frames \
  --manifest work/split_manifest.json \
  --output-dir work/raw_frames

# 3. Extract face crops (0.5x scale, conf >= 0.90, Laplacian >= 25.0, pHash <= 2, 260x260)
TF_USE_LEGACY_KERAS=1 python3 pipeline/preprocess.py crop-faces \
  --input-dir work/raw_frames \
  --output-dir work/final_faces
```

### 2. Two-Phase Training and In-Domain Evaluation

```bash
python3 pipeline/train_test.py \
  --data-dir data/training_data/extracted \
  --checkpoint-dir checkpoints \
  --results-dir results/in_domain
```

### 3. Cross-Domain Zero-Shot Evaluation

```bash
python3 pipeline/cross_domain_generalization_test.py \
  --checkpoint checkpoints/best_effnetb2.pth \
  --cropped-dir data/cross_dataset/cropped \
  --results-dir results/cross_domain
```

---

## System Requirements

- Python 3.9+ (developed and verified on Python 3.9.6)
- Node.js 18 or above
- Git
- Hardware acceleration: NVIDIA CUDA or Apple Silicon MPS is automatically selected when available; CPU-only execution is supported as a fallback.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/thinothw/DFDS-XAI.git
cd DFDS-XAI
```

### 2. Backend Setup

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

To install development dependencies for running the automated test suite:

```bash
pip install -r requirements-dev.txt
```

Download the finalized Run 5 weights (`pytorch_model.bin`) from the [Hugging Face Model Card](https://huggingface.co/ThinothW/DFDS-EfficientNet-B2-Deepfake-Detection-Engine), rename the file to `best_effnetb2.pth`, and place it at:

```text
backend/models/best_effnetb2.pth
```

### 3. Frontend Setup

From the repository root:

```bash
cd frontend
npm install
```

*(Optional)* To point the frontend at a non-default backend URL, set `VITE_API_BASE_URL` in `frontend/.env.local` (defaults to `http://127.0.0.1:8000`).

### 4. Backend Configuration

All backend settings have production defaults and can be overridden via environment variables (documented in `backend/.env.example`):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TF_USE_LEGACY_KERAS` | `1` | Required for RetinaFace compatibility with TensorFlow 2.20+. |
| `MODEL_PATH` | `models/best_effnetb2.pth` | Path to Run 5 checkpoint (relative paths resolve against `backend/`). |
| `TEMP_DIR` | `temp_uploads` | Ephemeral upload staging directory swept on startup and shutdown. |
| `FORCE_DEVICE` | `auto` | Compute device selection (`auto`, `cuda`, `mps`, or `cpu`). |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated browser origins permitted by CORS. |
| `FAKE_THRESHOLD` | `0.5` | Fake softmax probability threshold (`>=` classifies as `Fake`). |
| `VIDEO_N_FRAMES` | `10` | Maximum uniformly spaced unique frames sampled per video. |
| `VIDEO_MIN_FACES` | `3` | Minimum sampled frames with a qualifying face required for a video verdict. |
| `VIDEO_STD_FLAG` | `0.20` | Per-frame Fake probability std dev threshold for `high_variance` risk flag. |
| `MAX_IMAGE_MB` | `50` | Maximum allowed image upload size in megabytes. |
| `MAX_VIDEO_MB` | `500` | Maximum allowed video upload size in megabytes. |
| `MAX_IMAGE_PIXELS` | `64000000` | Maximum decoded image pixel area (`64 MP`) checked before raster decode. |
| `UPLOAD_CHUNK_BYTES` | `1048576` | Streaming upload chunk size in bytes (`1 MiB`). |
| `LOG_LEVEL` | `INFO` | Application logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

---

## Running the System

Both services must run simultaneously.

**Start the Backend (from `DFDS-XAI/backend`):**

```bash
cd backend
source venv/bin/activate
export TF_USE_LEGACY_KERAS=1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

**Start the Frontend (new terminal, from `DFDS-XAI/frontend`):**

```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Access the web interface at `http://127.0.0.1:5173` (or `http://localhost:5173`).

### Testing and Verification

Run the 12 automated backend API, security header, upload guard, degraded-mode, and contract tests (uses FastAPI `TestClient` and `httpx` with mocked ML hooks; runs offline without model weights):

```bash
cd backend && venv/bin/pytest -v
```

Run frontend ESLint checks and production bundle verification:

```bash
cd frontend && npm run lint && npm run build
```

---

## Usage Guide

Navigate to the web interface to run inference:

- **Image Inference:** Drag and drop or upload a JPG, JPEG, PNG, or WEBP file (up to `50 MB` and `64 MP`). The system verifies magic bytes and pixel bounds, isolates and aligns the primary face via RetinaFace (with pre-downscaling above `1600px` and tight-crop border-padding fallback), runs EfficientNet-B2 inference, and returns a binary verdict, predicted-class confidence, class probabilities, execution latency, and side-by-side `260x260` RetinaFace crop and Grad-CAM attribution heatmap.
- **Video Inference:** Upload an MP4, MOV, AVI, or MKV file (up to `500 MB`). The system extracts up to 10 evenly spaced unique frames, scores each detected face independently (minimum 3 valid face frames), and returns a face-confidence-weighted verdict, predicted-class confidence, per-frame probability breakdown, population standard deviation, and top-3 representative Grad-CAM overlays closest to the weighted mean. A `HIGH VARIANCE` risk flag triggers when standard deviation exceeds `0.20`.

---

## API Endpoints

| OpenAPI 3.1 Endpoints Overview | Typed Pydantic Response and Error Schemas |
| :---: | :---: |
| ![OpenAPI 3.1 Endpoints Overview](docs/assets/api-swagger-routes.png) | ![Typed Pydantic Response and Error Schemas](docs/assets/api-swagger-schemas.png) |

| Method | Endpoint | Response Schema | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | `HealthResponse` | Root liveness probe returning `ok` or `degraded`, model name, loaded state, compute device, threshold, and version. |
| `GET` | `/health` | `HealthResponse` | Strict readiness check returning `200` when weights are loaded or `503` in degraded mode. |
| `GET` | `/model-info` | `ModelInfoResponse` | Model architecture, checkpoint epoch and phase, Grad-CAM target layer, Run 5 benchmarks, and active upload limits. |
| `POST` | `/predict/image` | `ImagePredictionResponse` | Single-image deepfake detection returning verdict, confidence, class probabilities, latency, `260x260` face crop, and Grad-CAM overlay. |
| `POST` | `/predict/video` | `VideoPredictionResponse` | Multi-frame video detection returning weighted verdict, confidence, variance, per-frame scores, optional `high_variance` flag, and top-3 Grad-CAM overlays. |

All responses include `X-Request-ID`, `X-Process-Time-Ms`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`. Inference routes (`/predict/*`) additionally set `Cache-Control: no-store`.

### Error Reference

| HTTP Code | Cause |
| :--- | :--- |
| `400` | No qualifying face (`conf >= 0.90`, `>= 50x50 px`) detected in the uploaded image. |
| `413` | Uploaded file exceeds the server payload limit (`50 MB` image or `500 MB` video). |
| `415` | Unsupported file extension or file magic-byte signature mismatch. |
| `422` | Empty upload (`0` bytes), unreadable media stream, image exceeds `64 MP` pixel cap, or video contains fewer than 3 valid face frames. |
| `503` | Model checkpoint is not loaded on the inference server (degraded mode). |
| `408` / Network Error | Client request timed out or backend is unreachable at `VITE_API_BASE_URL`. |

---

## Tech Stack

- **ML and Computer Vision:** PyTorch | Torchvision (EfficientNet-B2) | CUDA (AMP) | Apple MPS | Grad-CAM | RetinaFace | OpenCV | Pillow | NumPy
- **Cloud, Data and MLOps:** AWS (SageMaker AI, S3, EC2) | Weights and Biases (wandb) | Hugging Face Hub (Parquet)
- **Backend API and Testing:** Python | FastAPI | Uvicorn | Pydantic | Pytest | HTTPX
- **Frontend UI:** React | Vite | Tailwind CSS | Axios | Lenis | @fontsource | ESLint

---

## License

- **Source Code and Model Weights:** Licensed under the [Apache License 2.0](LICENSE).
- **Preprocessed Dataset Curation:** Licensed under [CC-BY-4.0](https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP).

---

## Author

**Thinod Wickramasinghe** · University of Plymouth · 2026  
*Supervisor: Dr. Rasika Ranaweera*

Hugging Face: https://huggingface.co/ThinothW
