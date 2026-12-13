"""
DFDS-XAI Cross-Domain Zero-Shot Generalization Evaluation.

Extracted from:
  - notebooks/Cross-Domain-Generalization-Test.ipynb (Cells 6, 11, 15, 19)

Evaluates the finalized Run 5 EfficientNet-B2 checkpoint across the 8 unseen DF40
manipulation methods (CollabDiff, MidJourney, HeyGen, StarGAN, DeepFaceLab,
StarGAN-v2, StyleClip, whichfaceisreal), reporting:
  - Pooled aggregate metrics (Accuracy, Macro F1, Binary F1, Pooled ROC-AUC)
  - Sample-weighted per-method AUC
  - Per-method breakdown (N, Acc, F1, ROC-AUC, Fake det%, Real det%)
  - Grouped manipulation category breakdown (Accuracy, Weighted AUC, Support N)
  - Confusion matrix, ROC curve, confidence distribution plot, and Grad-CAM grids

Label convention:
  0 = Fake
  1 = Real
"""

import argparse
import os
import random
import warnings
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE", "0")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Cross-Domain Evaluation Constants (Cross-Domain-Generalization-Test.ipynb)
# ---------------------------------------------------------------------------

SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 4
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

INPUT_SIZE = (260, 260)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DECISION_THRESHOLD = 0.5

# Cell 2 RetinaFace crop constants
CONFIDENCE_THRESHOLD = 0.90
MIN_FACE_SIZE = 50
BLUR_THRESHOLD = 12.0
PADDING = 20
JPEG_QUALITY = 95
MAX_PER_METHOD_FAKE = 400

GRADCAM_SAMPLES_PER_CLASS = 8
GRADCAM_ALPHA = 0.45

REAL_ALIASES = {
    "real", "reals", "original", "originals", "0_real",
    "genuine", "pristine", "authentic",
}
FAKE_ALIASES = {
    "fake", "fakes", "fake_images", "synthetics", "manipulated",
    "altered", "generated", "1_fake", "deepfake", "tampered",
}

# Category groupings matching the Run 5 cross-dataset evaluation report
CATEGORY_GROUPS = [
    ("EFS training-similar (CollabDiff + MidJourney)", {"collabdiff", "midjourney"}),
    ("Face Swap (DeepFaceLab + HeyGen)", {"deepfacelab", "heygen"}),
    ("FS + EFS combined (FinTech-relevant)", {"collabdiff", "midjourney", "deepfacelab", "heygen"}),
    ("GAN-based unseen (StarGAN family)", {"stargan", "starganv2", "styleclip", "whichfaceisreal"}),
]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Optional Step: RetinaFace Cropping on Extracted Method Folders (Cell 2)
# ---------------------------------------------------------------------------

def classify_image_path(img_path, method_root):
    parts_lower = [p.lower() for p in img_path.relative_to(method_root).parts]
    if any(p in REAL_ALIASES for p in parts_lower):
        return "real"
    if any(p in FAKE_ALIASES for p in parts_lower):
        return "fake"
    return None


def collect_images(method_dir):
    buckets = {"real": [], "fake": [], "unclassified": []}
    for img_path in sorted(method_dir.rglob("*")):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        label = classify_image_path(img_path, method_dir)
        if label:
            buckets[label].append(img_path)
        else:
            buckets["unclassified"].append(img_path)
    return buckets


def extract_face_cross_domain(
    img_path,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    min_face_size=MIN_FACE_SIZE,
    blur_threshold=BLUR_THRESHOLD,
    padding=PADDING,
    resize_target=INPUT_SIZE,
):
    from retinaface import RetinaFace

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None
    h, w = img_bgr.shape[:2]

    try:
        detections = RetinaFace.detect_faces(img_bgr)
    except Exception:
        return None

    if not isinstance(detections, dict) or len(detections) == 0:
        return None

    best_face = None
    best_area = 0
    for face_data in detections.values():
        score = face_data.get("score", 0)
        if score < confidence_threshold:
            continue
        x1, y1, x2, y2 = face_data["facial_area"]
        fw, fh = x2 - x1, y2 - y1
        if fw < min_face_size or fh < min_face_size:
            continue
        area = fw * fh
        if area > best_area:
            best_area = area
            best_face = (x1, y1, x2, y2)

    if best_face is None:
        return None

    x1, y1, x2, y2 = best_face
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(w, int(x2) + padding)
    y2 = min(h, int(y2) + padding)

    crop_bgr = img_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < blur_threshold:
        return None

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb).resize(resize_target, Image.BICUBIC)


def prepare_cropped_cross_domain(raw_dir, cropped_dir, max_per_method_fake=MAX_PER_METHOD_FAKE, seed=SEED):
    random.seed(seed)
    np.random.seed(seed)

    real_out = os.path.join(cropped_dir, "real")
    fake_out = os.path.join(cropped_dir, "fake")
    os.makedirs(real_out, exist_ok=True)
    os.makedirs(fake_out, exist_ok=True)

    method_dirs = sorted(d for d in Path(raw_dir).iterdir() if d.is_dir() and any(d.rglob("*")))
    if not method_dirs:
        raise RuntimeError(f"No method folders found in {raw_dir}")

    for method_dir in method_dirs:
        method_name = method_dir.name
        buckets = collect_images(method_dir)
        random.shuffle(buckets["fake"])
        random.shuffle(buckets["real"])

        fake_saved = 0
        for img_path in tqdm(buckets["fake"][:max_per_method_fake], desc=f"{method_name} fake", leave=False):
            face = extract_face_cross_domain(img_path)
            if face is None:
                continue
            face.save(os.path.join(fake_out, f"{method_name}_{fake_saved:05d}.jpg"), "JPEG", quality=JPEG_QUALITY)
            fake_saved += 1

        real_saved = 0
        for img_path in tqdm(buckets["real"][:fake_saved * 2], desc=f"{method_name} real", leave=False):
            if real_saved >= fake_saved:
                break
            face = extract_face_cross_domain(img_path)
            if face is None:
                continue
            face.save(os.path.join(real_out, f"{method_name}_{real_saved:05d}.jpg"), "JPEG", quality=JPEG_QUALITY)
            real_saved += 1

        print(f"  {method_name:<20} fake_saved={fake_saved:>4}  real_saved={real_saved:>4}")


# ---------------------------------------------------------------------------
# Dataset, Model & Grad-CAM (Cells 3 & 4)
# ---------------------------------------------------------------------------

def build_val_test_transform():
    return transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CrossDataset(Dataset):
    """
    Loads images from flat real/ (label=1) and fake/ (label=0) directories.
    Derives method name from filename prefix: methodname_00000.jpg.
    """

    def __init__(self, real_dir, fake_dir, transform=None):
        self.transform = transform
        self.samples = []

        for img_path in sorted(Path(real_dir).glob("*")):
            if img_path.suffix.lower() in IMG_EXTS:
                method = "_".join(img_path.stem.split("_")[:-1])
                self.samples.append((str(img_path), 1, method))

        for img_path in sorted(Path(fake_dir).glob("*")):
            if img_path.suffix.lower() in IMG_EXTS:
                method = "_".join(img_path.stem.split("_")[:-1])
                self.samples.append((str(img_path), 0, method))

        if not self.samples:
            raise RuntimeError(f"No images found in {real_dir} or {fake_dir}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, method = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            return self.__getitem__((idx + 1) % len(self.samples))
        if self.transform:
            img = self.transform(img)
        return img, label, method


def load_run5_model(checkpoint_path, device):
    model = models.efficientnet_b2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 2),
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)

    for param in model.parameters():
        param.requires_grad = True
    model.to(device)
    model.eval()
    return model


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self.bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _input, output):
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self.fwd_handle.remove()
        self.bwd_handle.remove()

    def generate(self, input_tensor, class_idx):
        assert input_tensor.size(0) == 1
        self.activations = None
        self.gradients = None
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward(retain_graph=False)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1).squeeze())
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            return np.zeros_like(cam.cpu().numpy())
        return cam.cpu().numpy()


def overlay_heatmap(img_tensor, heatmap, alpha=GRADCAM_ALPHA):
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * std + mean).clip(0, 1)
    heatmap_pil = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        (img.shape[1], img.shape[0]), Image.BICUBIC
    )
    heatmap_np = np.array(heatmap_pil) / 255.0
    heatmap_rgb = plt.cm.jet(heatmap_np)[:, :, :3]
    overlaid = ((1 - alpha) * img + alpha * heatmap_rgb).clip(0, 1) * 255
    return Image.fromarray(overlaid.astype(np.uint8))


# ---------------------------------------------------------------------------
# Evaluation Pipeline (Cell 4 + Weighted Category Summary)
# ---------------------------------------------------------------------------

def compute_weighted_summary(method_results, allowed_methods_lower=None):
    total_n = 0
    weighted_acc_num = 0.0
    weighted_auc_num = 0.0
    auc_n = 0

    for method, stats in method_results.items():
        if allowed_methods_lower is not None and method.lower() not in allowed_methods_lower:
            continue
        n = stats["n"]
        total_n += n
        weighted_acc_num += stats["acc"] * n
        if stats["auc"] is not None:
            weighted_auc_num += stats["auc"] * n
            auc_n += n

    if total_n == 0:
        return None
    return {
        "n": total_n,
        "acc": weighted_acc_num / total_n,
        "weighted_auc": (weighted_auc_num / auc_n) if auc_n > 0 else None,
    }


def run_evaluation(
    cropped_dir,
    checkpoint_path,
    results_dir,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    threshold=DECISION_THRESHOLD,
    skip_gradcam=False,
    seed=SEED,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = get_device()
    use_cuda_amp = device.type == "cuda"
    print(f"Device: {device.type.upper()}")

    real_dir = os.path.join(cropped_dir, "real")
    fake_dir = os.path.join(cropped_dir, "fake")
    gradcam_dir = os.path.join(results_dir, "gradcam")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(gradcam_dir, exist_ok=True)

    model = load_run5_model(checkpoint_path, device)
    dataset = CrossDataset(real_dir, fake_dir, transform=build_val_test_transform())
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda_amp,
    )

    all_preds, all_trues, all_probs, all_methods = [], [], [], []
    with torch.inference_mode():
        for inputs, labels, methods in loader:
            inputs = inputs.to(device, non_blocking=use_cuda_amp)
            labels = labels.to(device, non_blocking=use_cuda_amp).long()
            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                outputs = model(inputs)
            probs = F.softmax(outputs.float(), dim=1)[:, 1]
            if threshold == 0.5:
                preds = torch.argmax(outputs, dim=1)
            else:
                preds = (probs >= threshold).long()

            all_preds.extend(preds.cpu().numpy().tolist())
            all_trues.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_methods.extend(list(methods))

    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)
    all_probs = np.array(all_probs)
    all_methods = np.array(all_methods)

    acc = accuracy_score(all_trues, all_preds)
    macro_f1 = f1_score(all_trues, all_preds, average="macro", zero_division=0)
    pooled_auc = roc_auc_score(all_trues, all_probs) if len(np.unique(all_trues)) > 1 else None

    # Per-method breakdown
    method_results = {}
    print("\n" + "=" * 78)
    print("  PER-METHOD BREAKDOWN")
    print("=" * 78)
    print(f"  {'Method':<22} {'N':>5} {'Acc':>8} {'F1':>8} {'ROC-AUC':>8} {'Fake det%':>10} {'Real det%':>10}")
    print(f"  {'-'*22} {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*10}")

    for method in sorted(set(all_methods)):
        mask = all_methods == method
        m_true = all_trues[mask]
        m_pred = all_preds[mask]
        m_prob = all_probs[mask]
        m_acc = accuracy_score(m_true, m_pred)
        m_f1 = f1_score(m_true, m_pred, zero_division=0)
        m_auc = roc_auc_score(m_true, m_prob) if len(np.unique(m_true)) > 1 else None

        fake_mask = m_true == 0
        real_mask = m_true == 1
        fake_det = (m_pred[fake_mask] == 0).mean() * 100 if fake_mask.sum() > 0 else float("nan")
        real_det = (m_pred[real_mask] == 1).mean() * 100 if real_mask.sum() > 0 else float("nan")
        auc_str = f"{m_auc:.4f}" if m_auc is not None else "N/A"
        print(f"  {method:<22} {len(m_true):>5,} {m_acc*100:>7.2f}% {m_f1:>8.4f} {auc_str:>8} {fake_det:>9.1f}% {real_det:>9.1f}%")

        method_results[method] = {
            "n": int(len(m_true)),
            "acc": float(m_acc),
            "f1": float(m_f1),
            "auc": float(m_auc) if m_auc is not None else None,
            "fake_det": float(fake_det),
            "real_det": float(real_det),
        }

    overall_weighted = compute_weighted_summary(method_results)
    weighted_auc = overall_weighted["weighted_auc"] if overall_weighted else None

    print("\n" + "=" * 78)
    print("  AGGREGATE TEST RESULTS (ALL METHODS POOLED)")
    print("=" * 78)
    print(classification_report(
        all_trues, all_preds, target_names=["Fake (0)", "Real (1)"], digits=4, zero_division=0
    ))
    print(f"  Accuracy                     : {acc*100:.2f}%")
    print(f"  Macro F1                     : {macro_f1:.4f}")
    print(f"  Pooled ROC-AUC               : {pooled_auc:.4f}" if pooled_auc is not None else "  Pooled ROC-AUC : undefined")
    if weighted_auc is not None:
        print(f"  Sample-Weighted Per-Method AUC: {weighted_auc:.4f}")

    # Grouped category summary
    print("\n" + "=" * 78)
    print("  GROUPED CATEGORY GENERALIZATION")
    print("=" * 78)
    print(f"  {'Subset':<46} {'Accuracy':>9} {'Weighted AUC':>13} {'Support (N)':>12}")
    print(f"  {'-'*46} {'-'*9} {'-'*13} {'-'*12}")
    if overall_weighted:
        w_str = f"{overall_weighted['weighted_auc']:.4f}" if overall_weighted["weighted_auc"] is not None else "N/A"
        print(f"  {'All methods (weighted avg)':<46} {overall_weighted['acc']*100:>8.2f}% {w_str:>13} {overall_weighted['n']:>12,}")

    for label, method_set in CATEGORY_GROUPS:
        grp = compute_weighted_summary(method_results, allowed_methods_lower=method_set)
        if grp:
            w_str = f"{grp['weighted_auc']:.4f}" if grp["weighted_auc"] is not None else "N/A"
            print(f"  {label:<46} {grp['acc']*100:>8.2f}% {w_str:>13} {grp['n']:>12,}")

    # Plots: Confusion Matrix + ROC Curve + Confidence Distribution
    fig, axes = plt.subplots(1, 3, figsize=(21, 5))
    cm = confusion_matrix(all_trues, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fake (0)", "Real (1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Confusion Matrix - Unknown Domain", fontsize=12)

    if pooled_auc is not None:
        fpr, tpr, _ = roc_curve(all_trues, all_probs)
        axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {pooled_auc:.4f}")
        axes[1].plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random")
        axes[1].set_xlabel("False Positive Rate")
        axes[1].set_ylabel("True Positive Rate")
        axes[1].set_title("ROC Curve - Unknown Domain", fontsize=12)
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.3)

    axes[2].hist(all_probs[all_trues == 1], bins=40, alpha=0.6, color="steelblue", label="True Real")
    axes[2].hist(all_probs[all_trues == 0], bins=40, alpha=0.6, color="tomato", label="True Fake")
    axes[2].axvline(threshold, color="black", linestyle="--", lw=1.2, label="Decision boundary")
    axes[2].set_xlabel("P(Real) - Model Confidence")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Confidence Distribution - Unknown Domain", fontsize=12)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    metrics_plot_path = os.path.join(results_dir, "cross_dataset_metrics.png")
    plt.savefig(metrics_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Metrics plot saved -> {metrics_plot_path}")

    if skip_gradcam:
        return

    target_layer = None
    for module in reversed(list(model.features.modules())):
        if isinstance(module, nn.Conv2d):
            target_layer = module
            break
    if target_layer is None:
        raise ValueError("No Conv2d layer found in model.features for Grad-CAM.")

    gradcam = GradCAM(model, target_layer)
    samples_real, samples_fake = [], []
    for img_tensor, label, _ in dataset:
        if label == 1 and len(samples_real) < GRADCAM_SAMPLES_PER_CLASS:
            samples_real.append(img_tensor)
        elif label == 0 and len(samples_fake) < GRADCAM_SAMPLES_PER_CLASS:
            samples_fake.append(img_tensor)
        if len(samples_real) >= GRADCAM_SAMPLES_PER_CLASS and len(samples_fake) >= GRADCAM_SAMPLES_PER_CLASS:
            break

    def _save_grid(samples, class_name, class_idx, filename):
        cols = 4
        rows = (len(samples) + cols - 1) // cols
        fig_g, axes_g = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
        axes_g = np.array(axes_g).flatten()
        for ax in axes_g:
            ax.axis("off")

        for idx, img_tensor in enumerate(samples):
            inp = img_tensor.unsqueeze(0).to(device, dtype=torch.float32)
            with torch.enable_grad():
                with torch.amp.autocast("cuda", enabled=False):
                    heatmap = gradcam.generate(inp, class_idx=class_idx)
            overlaid = overlay_heatmap(img_tensor, heatmap, alpha=GRADCAM_ALPHA)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                    logits = model(inp)
            prob = F.softmax(logits.float(), dim=1)[0, class_idx].item()
            pred_cls = torch.argmax(logits, dim=1).item()
            pred_str = "Real" if pred_cls == 1 else "Fake"
            color = "green" if pred_cls == class_idx else "red"
            axes_g[idx].imshow(overlaid)
            axes_g[idx].set_title(f"Pred: {pred_str} ({prob:.2f})", fontsize=9, color=color)
            axes_g[idx].axis("off")

        fig_g.suptitle(
            f"Grad-CAM - Unknown Domain | True Class: {class_name} (green = correct, red = misclassified)",
            fontsize=11, y=1.01,
        )
        plt.tight_layout()
        out_path = os.path.join(gradcam_dir, filename)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig_g)
        print(f"  Grad-CAM grid saved -> {out_path}")

    try:
        if samples_real:
            _save_grid(samples_real, "Real (1)", class_idx=1, filename="cross_gradcam_real_samples.png")
        if samples_fake:
            _save_grid(samples_fake, "Fake (0)", class_idx=0, filename="cross_gradcam_fake_samples.png")
    finally:
        gradcam.remove_hooks()


def build_parser():
    parser = argparse.ArgumentParser(
        description="DFDS-XAI Cross-Domain Zero-Shot Evaluation across Unseen DF40 Methods."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to best_effnetb2.pth or pytorch_model.bin.")
    parser.add_argument("--cropped-dir", required=True, help="Directory with real/ and fake/ cropped faces.")
    parser.add_argument("--raw-dir", default=None, help="Optional extracted raw method folders if running --crop-first.")
    parser.add_argument("--crop-first", action="store_true", help="Run RetinaFace cropping from --raw-dir before eval.")
    parser.add_argument("--max-per-method-fake", type=int, default=MAX_PER_METHOD_FAKE)
    parser.add_argument("--results-dir", default="cross_domain_results", help="Output directory for plots and heatmaps.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD)
    parser.add_argument("--skip-gradcam", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser


def main():
    args = build_parser().parse_args()
    if args.crop_first:
        if not args.raw_dir:
            raise ValueError("--raw-dir is required when --crop-first is set.")
        prepare_cropped_cross_domain(
            args.raw_dir, args.cropped_dir, max_per_method_fake=args.max_per_method_fake, seed=args.seed
        )

    run_evaluation(
        cropped_dir=args.cropped_dir,
        checkpoint_path=args.checkpoint,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threshold=args.threshold,
        skip_gradcam=args.skip_gradcam,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
