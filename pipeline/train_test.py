"""
DFDS-XAI Run 5 Two-Phase Training, In-Domain Test Evaluation, and Grad-CAM Script.

Extracted verbatim from:
  - notebooks/Training-Test-Run5.ipynb (Cells 5, 9, 13, 25, 29)

Label convention:
  0 = Fake
  1 = Real
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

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
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# Run 5 Hyperparameters (from Training-Test-Run5.ipynb Cells 5, 13, 25, 29)
# ---------------------------------------------------------------------------

SEED = 42
BATCH_SIZE = 64
NUM_WORKERS = 4
SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

INPUT_SIZE = (260, 260)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DROPOUT_RATE = 0.3
NUM_CLASSES = 2

PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 35
PHASE1_LR = 1e-3
PHASE2_LR = 1e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
EARLY_STOP_PATIENCE = 7

GRADCAM_SAMPLES_PER_CLASS = 8
GRADCAM_ALPHA = 0.45

# Default Run 5 dataset subfolder registry (relative to --data-dir)
DEFAULT_DATASET_REGISTRY = {
    "OpenFake": "by_folder",
    "DF40_CDF_Real": "force_real",
    "DF40_CDF_Fake": "force_fake",
    "DF40_EFS_Fake": "force_fake",
    "FFHQ_Real": "force_real",
    "DF40_Run5_FS": "by_folder",
}


# ---------------------------------------------------------------------------
# Reproducibility & Device Selection
# ---------------------------------------------------------------------------

def set_global_seeds(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_worker_init_fn(seed):
    def worker_init_fn(worker_id):
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return worker_init_fn


# ---------------------------------------------------------------------------
# Run 5 Custom Augmentations & Transforms (Training-Test-Run5.ipynb Cell 5)
# ---------------------------------------------------------------------------

class HairlineErasing:
    """
    Randomly erases the top 20-25% of the image (hairline zone) at p=0.4.
    Applied after ToTensor, before Normalize.
    """

    def __init__(self, p=0.4, erase_ratio_min=0.20, erase_ratio_max=0.25):
        self.p = p
        self.erase_ratio_min = erase_ratio_min
        self.erase_ratio_max = erase_ratio_max

    def __call__(self, tensor):
        if random.random() > self.p:
            return tensor
        _, height, _ = tensor.shape
        erase_ratio = random.uniform(self.erase_ratio_min, self.erase_ratio_max)
        erase_h = int(height * erase_ratio)
        tensor[:, :erase_h, :] = 0.0
        return tensor


class FrequencyNoise:
    """
    Adds low-amplitude noise in the frequency domain at p=0.3 via 2D FFT.
    Applied after ToTensor, before Normalize.
    """

    def __init__(self, p=0.3, noise_std=0.02):
        self.p = p
        self.noise_std = noise_std

    def __call__(self, tensor):
        if random.random() > self.p:
            return tensor
        tensor_np = tensor.numpy()
        noisy = np.zeros_like(tensor_np)
        for c in range(tensor_np.shape[0]):
            fft_channel = np.fft.fft2(tensor_np[c])
            noise = (
                np.random.normal(0, self.noise_std, fft_channel.shape)
                + 1j * np.random.normal(0, self.noise_std, fft_channel.shape)
            )
            fft_noisy = fft_channel + noise
            noisy[c] = np.real(np.fft.ifft2(fft_noisy)).astype(np.float32)
        return torch.from_numpy(np.clip(noisy, -3.0, 3.0))


def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3
        ),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        HairlineErasing(p=0.4, erase_ratio_min=0.20, erase_ratio_max=0.25),
        FrequencyNoise(p=0.3, noise_std=0.02),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_transform, val_test_transform


# ---------------------------------------------------------------------------
# Dataset (Training-Test-Run5.ipynb Cell 5)
# ---------------------------------------------------------------------------

class FlexibleImageDataset(Dataset):
    """
    Scans a directory recursively for image files and assigns labels:
      - by_folder        : checks exact folder component 'real' (1) or 'fake' (0)
      - by_folder_prefix : checks exact 'real' (1) or folder starting with 'fake' (0)
      - force_real       : every image is class 1
      - force_fake       : every image is class 0
    """

    def __init__(self, root_dir, label_mode, split, transform=None, ds_name="", cache_dir=None):
        self.transform = transform
        self.samples = []

        cache_path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"{ds_name}_{label_mode}_{split}.json")

        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                self.samples = [tuple(x) for x in json.load(f)]
        else:
            root_path = Path(root_dir)
            skipped = 0

            for img_path in sorted(root_path.rglob("*")):
                if img_path.suffix.lower() not in IMG_EXTS:
                    continue

                parts = [p.lower() for p in img_path.parts]
                if split not in parts:
                    continue

                label = self._assign_label(label_mode, parts)
                if label is not None:
                    self.samples.append((str(img_path), label))
                else:
                    skipped += 1

            if skipped > 0:
                print(
                    f"  WARNING [{ds_name}/{split}]: {skipped} image(s) skipped "
                    f"(no 'real' or 'fake' folder component)."
                )

            if not self.samples:
                raise ValueError(
                    f"No images found in {root_dir} for split='{split}' "
                    f"with label_mode='{label_mode}'."
                )

            if cache_path:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(self.samples, f)

    @staticmethod
    def _assign_label(label_mode, parts):
        if label_mode == "force_real":
            return 1
        if label_mode == "force_fake":
            return 0
        if label_mode == "by_folder":
            if "real" in parts:
                return 1
            if "fake" in parts:
                return 0
            return None
        if label_mode == "by_folder_prefix":
            for part in parts:
                if part == "real":
                    return 1
                if part.startswith("fake"):
                    return 0
            return None
        raise ValueError(f"Unknown label_mode: {label_mode}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            return self.__getitem__((idx + 1) % len(self.samples))
        if self.transform:
            img = self.transform(img)
        return img, label


def build_datasets(data_dir, dataset_registry, cache_dir=None):
    train_tf, val_test_tf = build_transforms()
    split_datasets = {s: [] for s in SPLITS}

    # If the root itself has direct train/val/test folders and none of the named
    # Run 5 subfolders exist, load directly in by_folder mode.
    has_named_subdirs = any(
        os.path.isdir(os.path.join(data_dir, ds_name))
        for ds_name in dataset_registry
    )
    if not has_named_subdirs:
        dataset_registry = {Path(data_dir).name: "by_folder"}
        roots = {Path(data_dir).name: data_dir}
    else:
        roots = {
            ds_name: os.path.join(data_dir, ds_name)
            for ds_name in dataset_registry
            if os.path.isdir(os.path.join(data_dir, ds_name))
        }

    for ds_name, root in roots.items():
        label_mode = dataset_registry[ds_name]
        print(f"  Loading {ds_name} (label_mode={label_mode})")
        for split in SPLITS:
            tf = train_tf if split == "train" else val_test_tf
            ds = FlexibleImageDataset(
                root, label_mode, split, transform=tf, ds_name=ds_name, cache_dir=cache_dir
            )
            split_datasets[split].append(ds)
            real_count = sum(1 for _, lbl in ds.samples if lbl == 1)
            fake_count = sum(1 for _, lbl in ds.samples if lbl == 0)
            print(f"    {split:<6}: {len(ds):>7,} images (real={real_count:,}, fake={fake_count:,})")

    return (
        ConcatDataset(split_datasets["train"]),
        ConcatDataset(split_datasets["val"]),
        ConcatDataset(split_datasets["test"]),
    )


# ---------------------------------------------------------------------------
# Model & BatchNorm Helper (Training-Test-Run5.ipynb Cell 13)
# ---------------------------------------------------------------------------

def build_model(device, pretrained=True):
    weights = models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b2(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT_RATE),
        nn.Linear(in_features, NUM_CLASSES),
    )
    return model.to(device)


def freeze_batchnorm(model):
    """Set all BatchNorm2d layers to eval() during Phase 1 warmup."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


# ---------------------------------------------------------------------------
# Grad-CAM (Training-Test-Run5.ipynb Cell 29)
# ---------------------------------------------------------------------------

class GradCAM:
    """Grad-CAM hooked into the last Conv2d layer of model.features."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, _input, output):
            self.activations = output.detach()

        def backward_hook(module, _grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        self.bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def remove_hooks(self):
        self.fwd_handle.remove()
        self.bwd_handle.remove()

    def generate(self, input_tensor, class_idx):
        assert input_tensor.size(0) == 1, f"GradCAM expects batch size 1, got {input_tensor.size(0)}"
        self.activations = None
        self.gradients = None

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward(retain_graph=False)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze()
        cam = F.relu(cam)

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            return np.zeros_like(cam.cpu().numpy())

        return cam.cpu().numpy()


def find_last_conv2d(model):
    assert hasattr(model, "features"), "model.features not found."
    for module in reversed(list(model.features.modules())):
        if isinstance(module, nn.Conv2d):
            return module
    raise ValueError("No Conv2d layer found in model.features for Grad-CAM.")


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

    overlaid = (1 - alpha) * img + alpha * heatmap_rgb
    overlaid = (overlaid.clip(0, 1) * 255).astype(np.uint8)
    return Image.fromarray(overlaid)


# ---------------------------------------------------------------------------
# Training & Validation Loops (Training-Test-Run5.ipynb Cell 25)
# ---------------------------------------------------------------------------

def run_epoch_train(model, train_loader, optimizer, criterion, scaler, device, phase, grad_clip_norm):
    use_cuda_amp = device.type == "cuda"
    model.train()
    if phase == "phase1":
        freeze_batchnorm(model)

    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs = inputs.to(device, non_blocking=use_cuda_amp)
        labels = labels.to(device, non_blocking=use_cuda_amp).long()

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_cuda_amp):
            outputs = model(inputs)
            if outputs.ndim != 2 or outputs.size(1) != 2:
                raise ValueError(f"Unexpected model output shape: {tuple(outputs.shape)}")
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        trainable_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs.size(0)

    return running_loss / len(train_loader.dataset)


def run_epoch_val(model, val_loader, criterion, device):
    use_cuda_amp = device.type == "cuda"
    model.eval()
    running_loss = 0.0
    all_labels, all_probs, all_preds = [], [], []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device, non_blocking=use_cuda_amp)
            labels = labels.to(device, non_blocking=use_cuda_amp).long()

            with torch.cuda.amp.autocast(enabled=use_cuda_amp):
                outputs = model(inputs)
                if outputs.ndim != 2 or outputs.size(1) != 2:
                    raise ValueError(f"Unexpected model output shape: {tuple(outputs.shape)}")
                loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            probs = F.softmax(outputs.float(), dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    val_loss = running_loss / len(val_loader.dataset)
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, zero_division=0)
    val_auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else None
    return val_loss, val_acc, val_f1, val_auc


def save_checkpoint(
    model, optimizer, scheduler, scaler, device,
    epoch, val_loss, val_acc, val_f1, val_auc, phase,
    is_best, ckpt_best_path, ckpt_last_path,
):
    checkpoint = {
        "epoch": epoch,
        "phase": phase,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if (phase == "phase2" and scheduler is not None) else None,
        "scaler_state_dict": scaler.state_dict() if device.type == "cuda" else None,
        "best_val_loss": val_loss,
        "best_val_acc": val_acc,
        "best_val_f1": val_f1,
        "best_val_auc": val_auc if val_auc is not None else 0.0,
    }
    tmp_last = ckpt_last_path + ".tmp"
    torch.save(checkpoint, tmp_last)
    os.replace(tmp_last, ckpt_last_path)

    if is_best:
        tmp_best = ckpt_best_path + ".tmp"
        torch.save(checkpoint, tmp_best)
        os.replace(tmp_best, ckpt_best_path)


# ---------------------------------------------------------------------------
# Held-Out Test Evaluation + Grad-CAM (Training-Test-Run5.ipynb Cell 29)
# ---------------------------------------------------------------------------

def evaluate_test_set(model, test_loader, ckpt_best_path, results_dir, device, skip_gradcam=False):
    gradcam_dir = os.path.join(results_dir, "gradcam")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(gradcam_dir, exist_ok=True)

    checkpoint = torch.load(ckpt_best_path, map_location=device, weights_only=False)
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

    use_cuda_amp = device.type == "cuda"
    test_preds, test_trues, test_probs = [], [], []

    with torch.inference_mode():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=use_cuda_amp)
            labels = labels.to(device, non_blocking=use_cuda_amp).long()
            with torch.cuda.amp.autocast(enabled=use_cuda_amp):
                outputs = model(inputs)
            probs = F.softmax(outputs.float(), dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy().tolist())
            test_trues.extend(labels.cpu().numpy().tolist())
            test_probs.extend(probs.cpu().numpy().tolist())

    test_preds = np.array(test_preds)
    test_trues = np.array(test_trues)
    test_probs = np.array(test_probs)

    test_acc = accuracy_score(test_trues, test_preds)
    test_f1 = f1_score(test_trues, test_preds, zero_division=0)
    test_auc = roc_auc_score(test_trues, test_probs) if len(np.unique(test_trues)) > 1 else None

    print("\n" + "=" * 70)
    print("  IN-DOMAIN TEST SET RESULTS")
    print("=" * 70)
    print(classification_report(
        test_trues, test_preds, target_names=["Fake (0)", "Real (1)"], digits=4, zero_division=0
    ))
    print(f"  Accuracy : {test_acc:.4f}")
    print(f"  F1 Score : {test_f1:.4f}")
    print(f"  ROC-AUC  : {test_auc:.4f}" if test_auc is not None else "  ROC-AUC  : undefined")

    # Confusion Matrix + ROC Curve plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cm = confusion_matrix(test_trues, test_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fake (0)", "Real (1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Test Set Confusion Matrix", fontsize=13)

    if test_auc is not None:
        fpr, tpr, _ = roc_curve(test_trues, test_probs)
        axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {test_auc:.4f}")
        axes[1].plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random")
        axes[1].set_xlabel("False Positive Rate")
        axes[1].set_ylabel("True Positive Rate")
        axes[1].set_title("ROC Curve", fontsize=13)
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    metrics_plot_path = os.path.join(results_dir, "test_metrics.png")
    plt.savefig(metrics_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Metrics plot saved -> {metrics_plot_path}")

    if skip_gradcam:
        return

    target_layer = find_last_conv2d(model)
    gradcam = GradCAM(model, target_layer)

    samples_real, samples_fake = [], []
    for inputs, labels in test_loader:
        for i in range(len(inputs)):
            true_lbl = labels[i].item()
            if true_lbl == 1 and len(samples_real) < GRADCAM_SAMPLES_PER_CLASS:
                samples_real.append(inputs[i])
            elif true_lbl == 0 and len(samples_fake) < GRADCAM_SAMPLES_PER_CLASS:
                samples_fake.append(inputs[i])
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
                with torch.cuda.amp.autocast(enabled=False):
                    heatmap = gradcam.generate(inp, class_idx=class_idx)
            overlaid = overlay_heatmap(img_tensor, heatmap, alpha=GRADCAM_ALPHA)

            with torch.inference_mode():
                with torch.cuda.amp.autocast(enabled=use_cuda_amp):
                    logits = model(inp)
            prob = F.softmax(logits.float(), dim=1)[0, class_idx].item()
            pred_cls = torch.argmax(logits, dim=1).item()
            pred_str = "Real" if pred_cls == 1 else "Fake"
            color = "green" if pred_cls == class_idx else "red"

            axes_g[idx].imshow(overlaid)
            axes_g[idx].set_title(f"Pred: {pred_str} ({prob:.2f})", fontsize=9, color=color)
            axes_g[idx].axis("off")

        fig_g.suptitle(
            f"Grad-CAM - True Class: {class_name} (green = correct, red = misclassified)",
            fontsize=12, y=1.01,
        )
        plt.tight_layout()
        out_path = os.path.join(gradcam_dir, filename)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig_g)
        print(f"  Grad-CAM grid saved -> {out_path}")

    try:
        if samples_real:
            _save_grid(samples_real, "Real (1)", class_idx=1, filename="gradcam_real_samples.png")
        if samples_fake:
            _save_grid(samples_fake, "Fake (0)", class_idx=0, filename="gradcam_fake_samples.png")
    finally:
        gradcam.remove_hooks()


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="DFDS-XAI Run 5 Two-Phase EfficientNet-B2 Training & Evaluation."
    )
    parser.add_argument("--data-dir", required=True, help="Root directory of extracted train/val/test datasets.")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory to save best/last checkpoints.")
    parser.add_argument("--results-dir", default="results", help="Directory to save plots and Grad-CAM grids.")
    parser.add_argument("--cache-dir", default=None, help="Optional directory for JSON dataset index cache.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--phase1-epochs", type=int, default=PHASE1_EPOCHS)
    parser.add_argument("--phase2-epochs", type=int, default=PHASE2_EPOCHS)
    parser.add_argument("--phase1-lr", type=float, default=PHASE1_LR)
    parser.add_argument("--phase2-lr", type=float, default=PHASE2_LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--grad-clip-norm", type=float, default=GRAD_CLIP_NORM)
    parser.add_argument("--early-stop-patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate best_effnetb2.pth on test.")
    parser.add_argument("--skip-gradcam", action="store_true", help="Skip Grad-CAM grid generation after test eval.")
    parser.add_argument(
        "--wandb-mode",
        choices=["disabled", "offline", "online"],
        default="disabled",
        help="Weights & Biases logging mode (requires WANDB_API_KEY env var for online).",
    )
    parser.add_argument("--wandb-project", default="deepfake-detection-honours")
    parser.add_argument("--wandb-run-name", default="effnetb2-run5")
    return parser


def main():
    args = build_parser().parse_args()
    set_global_seeds(args.seed)
    device = get_device()
    print(f"Using device: {device.type.upper()}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    ckpt_best = os.path.join(args.checkpoint_dir, "best_effnetb2.pth")
    ckpt_last = os.path.join(args.checkpoint_dir, "last_effnetb2.pth")

    master_train, master_val, master_test = build_datasets(
        args.data_dir, DEFAULT_DATASET_REGISTRY, cache_dir=args.cache_dir
    )
    print(f"Master counts -> Train: {len(master_train):,} | Val: {len(master_val):,} | Test: {len(master_test):,}")

    pin_memory = device.type == "cuda"
    persistent = args.num_workers > 0
    worker_init = make_worker_init_fn(args.seed)
    gen = torch.Generator()
    gen.manual_seed(args.seed)

    train_loader = DataLoader(
        master_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        generator=gen,
        worker_init_fn=worker_init,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        master_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        master_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init,
        persistent_workers=persistent,
    )

    model = build_model(device, pretrained=not args.eval_only)

    if args.eval_only:
        evaluate_test_set(model, test_loader, ckpt_best, args.results_dir, device, skip_gradcam=args.skip_gradcam)
        return

    wandb_run = None
    if args.wandb_mode != "disabled":
        import wandb
        os.environ["WANDB_MODE"] = args.wandb_mode
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args),
        )

    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    best_val_loss = float("inf")
    global_epoch = 0
    run_start = time.time()

    # Phase 1: Head warmup (base frozen, BatchNorm frozen)
    print("\n=== PHASE 1: Head Warmup ===")
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(), lr=args.phase1_lr, weight_decay=args.weight_decay
    )

    for _ in range(1, args.phase1_epochs + 1):
        global_epoch += 1
        t0 = time.time()
        train_loss = run_epoch_train(
            model, train_loader, optimizer, criterion, scaler, device, "phase1", args.grad_clip_norm
        )
        val_loss, val_acc, val_f1, val_auc = run_epoch_val(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        save_checkpoint(
            model, optimizer, None, scaler, device,
            global_epoch, val_loss, val_acc, val_f1, val_auc, "phase1",
            is_best, ckpt_best, ckpt_last,
        )
        auc_str = f"{val_auc:.4f}" if val_auc is not None else "N/A"
        best_tag = " <-- BEST" if is_best else ""
        print(
            f"  [phase1] Ep {global_epoch:>2}/{args.phase1_epochs} | LR: {lr:.1e} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {auc_str} | {time.time() - t0:.0f}s{best_tag}"
        )
        if wandb_run is not None:
            wandb_run.log({
                "epoch": global_epoch, "phase": "phase1", "train_loss": train_loss,
                "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1,
                "val_auc": val_auc if val_auc is not None else 0.0, "learning_rate": lr,
            })

    # Phase 2: Full fine-tuning (all layers unfrozen)
    print("\n=== PHASE 2: Full Fine-Tuning ===")
    for param in model.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.phase2_lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE
    )

    early_stop_counter = 0
    total_planned = args.phase1_epochs + args.phase2_epochs
    for _ in range(1, args.phase2_epochs + 1):
        global_epoch += 1
        t0 = time.time()
        train_loss = run_epoch_train(
            model, train_loader, optimizer, criterion, scaler, device, "phase2", args.grad_clip_norm
        )
        val_loss, val_acc, val_f1, val_auc = run_epoch_val(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        save_checkpoint(
            model, optimizer, scheduler, scaler, device,
            global_epoch, val_loss, val_acc, val_f1, val_auc, "phase2",
            is_best, ckpt_best, ckpt_last,
        )
        auc_str = f"{val_auc:.4f}" if val_auc is not None else "N/A"
        best_tag = " <-- BEST" if is_best else ""
        print(
            f"  [phase2] Ep {global_epoch:>2}/{total_planned} | LR: {lr:.1e} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {auc_str} | {time.time() - t0:.0f}s{best_tag}"
        )
        if wandb_run is not None:
            wandb_run.log({
                "epoch": global_epoch, "phase": "phase2", "train_loss": train_loss,
                "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1,
                "val_auc": val_auc if val_auc is not None else 0.0, "learning_rate": lr,
            })

        if early_stop_counter >= args.early_stop_patience:
            print(f"  Early stopping triggered after {args.early_stop_patience} epochs without improvement.")
            break

    print(f"\nTraining complete in {(time.time() - run_start) / 60:.1f} min | Best val loss: {best_val_loss:.4f}")
    if wandb_run is not None:
        wandb_run.finish()

    evaluate_test_set(model, test_loader, ckpt_best, args.results_dir, device, skip_gradcam=args.skip_gradcam)


if __name__ == "__main__":
    main()
