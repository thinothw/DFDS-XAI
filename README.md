# DFDS-XAI - Deepfake Detection System with Spatial Interpretability

**Deepfake Detection for FinTech Identity Verification: A Transfer Learning Approach with Spatial Interpretability**

An open-source deepfake detection system built for FinTech KYC (Know Your Customer) identity verification workflows. Powered by an EfficientNet-B2 model trained via two-phase transfer learning on 142,837 graph-isolated face images, served through a FastAPI inference engine with Grad-CAM spatial attribution heatmaps returned on every request.

---

## Published Artifacts

Both the finalized Run 5 inference weights and the preprocessed identity-isolated dataset are publicly hosted on Hugging Face.

- **Model Weights (`pytorch_model.bin`):** [ThinothW/DFDS-EfficientNet-B2-Deepfake-Detection-Engine](https://huggingface.co/ThinothW/DFDS-EfficientNet-B2-Deepfake-Detection-Engine)
- **Dataset (142,837 Face Images):** [ThinothW/Deepfake-Identity-Isolated-Dataset-PreP](https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP)
- **HuggingFace Profile:** [ThinothW](https://huggingface.co/ThinothW)

---

## Model Architecture & Data Pipeline

- **Backbone and Classification Head:** ImageNet-pretrained EfficientNet-B2 with a custom classification head (`Dropout(p=0.3)` + `Linear(1408, 2)`).
- **Training Protocol:** Two-phase transfer learning on AWS SageMaker AI (`CrossEntropyLoss`, `AdamW`). Best checkpoint selected at **Phase 2, Epoch 19/40** (`LR: 5.0e-06`, Train Loss: `0.0650`, Val Loss: `0.1344`, Val Acc: `95.72%`, Val AUC: `99.17%`).
- **Data Integrity and Leakage Prevention:** Built on **142,837** `260x260` RetinaFace crops (`conf >= 0.90`), Laplacian blur filtering (threshold `25.0`), BK-tree pHash deduplication, and undirected graph identity isolation to enforce zero cross-split and cross-method identity leakage.
- **Spatial Interpretability (XAI):** Grad-CAM hooks directly into the final `Conv2d` layer of `model.features` to return base64 attribution heatmaps highlighting the facial regions driving each prediction.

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
│   │   ├── main.py                  # FastAPI endpoints
│   │   └── services/
│   │       ├── model.py             # EfficientNet-B2 loader (CUDA / MPS / CPU) and inference
│   │       ├── gradcam.py           # Grad-CAM attribution heatmap generator
│   │       ├── preprocess.py        # RetinaFace detection, cropping and normalization
│   │       └── video.py             # Uniform video frame extraction
│   ├── models/
│   │   └── best_effnetb2.pth        # Download from Hugging Face and place here (gitignored)
│   └── requirements.txt             # Python dependencies (headless OpenCV)
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx                  # Main KYC interface and API integration
│   │   ├── components/              # UploadPanel, ResultsRow, GradCamPanel, GlassCard
│   │   └── hooks/                   # Responsive viewport hook
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── pipeline/
│   ├── preprocess.py                                 # Identity-graph split, frame extraction and RetinaFace crop engine
│   ├── train_test.py                                 # Run 5 two-phase EfficientNet-B2 training, eval and Grad-CAM
│   ├── cross_domain_generalization_test.py           # Zero-shot evaluation across 8 unseen DF40 methods
│   └── requirements.txt                              # ML pipeline dependencies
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

### 4. Environment Variables

Required for RetinaFace compatibility with TensorFlow 2.20+:

```bash
export TF_USE_LEGACY_KERAS=1
```

---

## Running the System

Both services must run simultaneously.

**Start the Backend (from `DFDS-XAI/backend`):**

```bash
cd backend
source venv/bin/activate
export TF_USE_LEGACY_KERAS=1
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Start the Frontend (new terminal, from `DFDS-XAI/frontend`):**

```bash
cd frontend
npm run dev
```

Access the web interface at `http://localhost:5173`.

---

## Usage Guide

Navigate to the web interface to run inference:

- **Image Inference:** Drag and drop or upload a JPG, JPEG, PNG, or WEBP file (up to 50 MB). The system detects and crops the primary face via RetinaFace, runs EfficientNet-B2 inference, and returns a verdict, confidence score, and Grad-CAM attribution heatmap (5-15 seconds).
- **Video Inference:** Upload an MP4, MOV, AVI, or MKV file (up to 500 MB). The system extracts 10 evenly spaced frames, scores each detected face independently, and returns a face-confidence-weighted verdict, prediction variance, per-frame breakdown, and three representative Grad-CAM heatmaps. A `HIGH VARIANCE` risk flag triggers when standard deviation exceeds `0.20` (20-40 seconds).

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Health check returning model name, active compute device (`cuda`, `mps`, or `cpu`), and decision threshold. |
| `POST` | `/predict/image` | Single-image deepfake detection returning prediction, confidence, and base64 Grad-CAM heatmap. |
| `POST` | `/predict/video` | Multi-frame video deepfake detection with weighted aggregation, variance risk flag, and top-3 Grad-CAM heatmaps. |

### Error Reference

| HTTP Code | Cause |
| :--- | :--- |
| `400` | No detectable face found in the uploaded image. |
| `415` | Unsupported file extension provided (allowed: JPG, JPEG, PNG, WEBP for images; MP4, MOV, AVI, MKV for videos). |
| `422` | Fewer than 3 valid faces detected in the video sequence, or the uploaded media file could not be decoded. |
| Network Error | Backend is not running or is unreachable on port `8000`. |

---

## Tech Stack

- **ML and Computer Vision:** PyTorch | Torchvision (EfficientNet-B2) | CUDA (AMP) | Grad-CAM | RetinaFace | OpenCV | NumPy
- **Cloud, Data and MLOps:** AWS (SageMaker AI, S3, EC2) | Weights & Biases (wandb) | Hugging Face Hub (Parquet)
- **Backend API:** Python | FastAPI | Uvicorn | Pydantic
- **Frontend UI:** React | Vite | Tailwind CSS | Axios

---

## License

- **Source Code and Model Weights:** Licensed under the [Apache License 2.0](LICENSE).
- **Preprocessed Dataset Curation:** Licensed under [CC-BY-4.0](https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP).

---

## Author

**Thinod Wickramasinghe** · University of Plymouth · 2026  
*Supervisor: Dr. Rasika Ranaweera*

Hugging Face: https://huggingface.co/ThinothW
