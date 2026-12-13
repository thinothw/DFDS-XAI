"""
DFDS-XAI Preprocessing Pipeline.

Extracted from:
  - notebooks/DF40-FS-Preprocessing.ipynb (Cells 21, 25, 29)
  - notebooks/Preprocessing.ipynb (Cells 26, 39, 53)

Provides three reproducible CLI subcommands:
  1. split          : Build undirected identity graph, compute connected components,
                      allocate components into 5 buckets (70/15/15 train/val/test),
                      and map real/fake videos with strict both-ID same-bucket filtering.
  2. extract-frames : Extract evenly-spaced full-resolution JPEG frames from videos
                      listed in split_manifest.json via np.linspace.
  3. crop-faces     : Run RetinaFace detection (with 0.5x 1080p downscale bypass),
                      confidence/size/ratio filtering, padding, Laplacian blur check,
                      260x260 bicubic resize, BK-tree pHash deduplication, and JPEG q95 export.

Environment note:
  TF_USE_LEGACY_KERAS=1 and TF_CUDNN_USE_AUTOTUNE=0 are set before importing RetinaFace.
"""

import argparse
import csv
import heapq
import json
import os
import random
import re
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE", "0")

import cv2
import imagehash
import numpy as np
import pybktree
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Run 5 Production Defaults (from DF40-FS-Preprocessing.ipynb Cells 21, 25, 29)
# ---------------------------------------------------------------------------

SEED = 42

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SPLITS = ["train", "val", "test"]
SPLIT_PROPORTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

DF40_METHODS = [
    "fsgan",
    "faceswap",
    "simswap",
    "inswap",
    "blendface",
    "mobileswap",
    "e4s",
    "facedancer",
]

# Proportional method weights based on Cell 3 video counts (total = 6,143)
METHOD_WEIGHTS = {
    "fsgan": 686,
    "faceswap": 720,
    "simswap": 989,
    "inswap": 883,
    "blendface": 712,
    "mobileswap": 719,
    "e4s": 718,
    "facedancer": 716,
}

# 5 isolated buckets -> 70/15/15 split
BUCKETS = ["A", "B", "C", "D_val", "D_test"]
BUCKET_TO_SPLIT = {
    "A": "train",
    "B": "train",
    "C": "train",
    "D_val": "val",
    "D_test": "test",
}
BUCKET_TARGET_PROPORTION = {
    "A": 0.2333,
    "B": 0.2333,
    "C": 0.2334,
    "D_val": 0.15,
    "D_test": 0.15,
}

# Frame extraction defaults (DF40-FS-Preprocessing.ipynb Cell 25)
REAL_FRAMES_PER_VIDEO = 30
FAKE_FRAMES_PER_VIDEO = 10

# RetinaFace quality thresholds (DF40-FS-Preprocessing.ipynb Cell 29 & Preprocessing.ipynb Cell 53)
CONFIDENCE_THRESHOLD = 0.90
MIN_FACE_SIZE = 30
MIN_FACE_RATIO = 0.005
DETECTION_SCALE = 0.5
BLUR_THRESHOLD = 25.0
PHASH_HAMMING_MAX = 2
PADDING = 25
RESIZE_TARGET = (260, 260)
JPEG_QUALITY = 95
REAL_CAP = 22000

_FAKE_PATTERN = re.compile(r"^(\d+)_(\d+)\.(mp4|avi|mov|mkv)$", re.IGNORECASE)
_REAL_PATTERN = re.compile(r"^(\d+)\.(mp4|avi|mov|mkv)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Identity-Aware Undirected Graph Splitting (DF40-FS-Preprocessing Cell 21)
# ---------------------------------------------------------------------------

def discover_real_videos(real_dir):
    if not os.path.isdir(real_dir):
        raise RuntimeError(f"Real video directory missing: {real_dir}")
    paths = []
    for root, _, files in os.walk(real_dir):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in VIDEO_EXTS and not fname.startswith("._"):
                paths.append(os.path.join(root, fname))
    if not paths:
        raise RuntimeError(f"No video files found under {real_dir}")
    return sorted(paths)


def discover_fake_videos(fake_pool_dir, methods):
    method_paths = {}
    for method in methods:
        method_dir = os.path.join(fake_pool_dir, method)
        if not os.path.isdir(method_dir):
            raise RuntimeError(f"Method directory missing: {method_dir}")
        paths = []
        for root, _, files in os.walk(method_dir):
            for fname in files:
                ext = os.path.splitext(fname)[1].lower()
                if ext in VIDEO_EXTS and not fname.startswith("._"):
                    paths.append(os.path.join(root, fname))
        if not paths:
            raise RuntimeError(f"No video files found under {method_dir}")
        method_paths[method] = sorted(paths)
    return method_paths


def parse_fake_ids(filepath):
    match = _FAKE_PATTERN.match(os.path.basename(filepath))
    return (int(match.group(1)), int(match.group(2))) if match else None


def parse_real_id(filepath):
    match = _REAL_PATTERN.match(os.path.basename(filepath))
    return int(match.group(1)) if match else None


def build_identity_graph(method_paths):
    adjacency = defaultdict(set)
    unique_edges = set()
    parse_failures = defaultdict(list)
    raw_pair_observations = 0

    for method, paths in method_paths.items():
        for fp in paths:
            ids = parse_fake_ids(fp)
            if ids is None:
                parse_failures[method].append(fp)
                continue
            id_a, id_b = ids
            adjacency[id_a].add(id_b)
            adjacency[id_b].add(id_a)
            raw_pair_observations += 1
            unique_edges.add(tuple(sorted((id_a, id_b))))

    all_nodes = set(adjacency.keys())
    return dict(adjacency), all_nodes, unique_edges, parse_failures, raw_pair_observations


def compute_connected_components(adjacency, all_nodes):
    visited = set()
    components = []

    for start in sorted(all_nodes):
        if start in visited:
            continue
        component = set()
        queue = [start]
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            component.add(node)
            for nb in adjacency.get(node, []):
                if nb not in visited:
                    queue.append(nb)
        components.append(frozenset(component))

    return components


def allocate_components_to_buckets(components):
    """
    Greedy allocation targeting 70/15/15 split via 5 isolated buckets:
    A+B+C combined = ~70% (train), D_val = ~15% (val), D_test = ~15% (test).
    Each connected component goes entirely into one bucket.
    """
    total_ids = sum(len(c) for c in components)
    bucket_targets = {
        b: int(total_ids * BUCKET_TARGET_PROPORTION[b])
        for b in BUCKETS
    }

    heap = [(-bucket_targets[b], b) for b in BUCKETS]
    heapq.heapify(heap)

    bucket_identities = {b: set() for b in BUCKETS}
    bucket_counts = {b: 0 for b in BUCKETS}

    sorted_components = sorted(components, key=lambda c: (-len(c), min(c)))

    for comp in sorted_components:
        _, bucket = heapq.heappop(heap)
        bucket_identities[bucket].update(comp)
        bucket_counts[bucket] += len(comp)
        new_deficit = -(bucket_targets[bucket] - bucket_counts[bucket])
        heapq.heappush(heap, (new_deficit, bucket))

    return bucket_identities


def map_real_videos(real_paths, bucket_identities):
    node_to_bucket = {}
    for b, id_set in bucket_identities.items():
        for node in id_set:
            node_to_bucket[node] = b

    split_reals = {split: [] for split in SPLITS}
    unmatched = []

    for fp in real_paths:
        vid_id = parse_real_id(fp)
        if vid_id is None:
            unmatched.append(fp)
            continue
        bucket = node_to_bucket.get(vid_id)
        if bucket is None:
            unmatched.append(fp)
            continue
        split = BUCKET_TO_SPLIT[bucket]
        split_reals[split].append(fp)

    return split_reals, unmatched, node_to_bucket


def map_fake_videos(method_paths, node_to_bucket):
    split_fakes = {method: {split: [] for split in SPLITS} for method in method_paths}
    skipped_fakes = {method: [] for method in method_paths}
    parse_failures = {method: [] for method in method_paths}

    for method, paths in method_paths.items():
        for fp in paths:
            ids = parse_fake_ids(fp)
            if ids is None:
                parse_failures[method].append(fp)
                skipped_fakes[method].append(fp)
                continue

            id_a, id_b = ids
            bucket_a = node_to_bucket.get(id_a)
            bucket_b = node_to_bucket.get(id_b)

            if bucket_a is None or bucket_b is None or bucket_a != bucket_b:
                skipped_fakes[method].append(fp)
                continue

            split = BUCKET_TO_SPLIT[bucket_a]
            split_fakes[method][split].append(fp)

    return split_fakes, skipped_fakes, parse_failures


def run_identity_split(real_dir, fake_dir, manifest_path, methods, seed=SEED):
    random.seed(seed)

    real_paths = discover_real_videos(real_dir)
    method_paths = discover_fake_videos(fake_dir, methods)

    adjacency, all_nodes, unique_edges, _, raw_pair_observations = build_identity_graph(method_paths)
    components = compute_connected_components(adjacency, all_nodes)
    bucket_identities = allocate_components_to_buckets(components)
    split_reals, unmatched_reals, node_to_bucket = map_real_videos(real_paths, bucket_identities)
    split_fakes, skipped_fakes, parse_failures = map_fake_videos(method_paths, node_to_bucket)

    if not all_nodes:
        raise RuntimeError("Identity graph has zero nodes.")
    for split in SPLITS:
        if not split_reals[split]:
            raise RuntimeError(f"No real videos in {split} split.")
    for method in methods:
        total_elig = sum(len(split_fakes[method][s]) for s in SPLITS)
        if total_elig == 0 or not split_fakes[method]["train"]:
            raise RuntimeError(f"Method '{method}' has insufficient eligible videos after strict filtering.")

    split_id_counts = defaultdict(int)
    for b, ids in bucket_identities.items():
        split_id_counts[BUCKET_TO_SPLIT[b]] += len(ids)

    manifest = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "seed": seed,
        "methods": list(methods),
        "bucket_to_split": BUCKET_TO_SPLIT,
        "split_ratios_target": SPLIT_PROPORTIONS,
        "bucket_identities": {b: sorted(list(ids)) for b, ids in bucket_identities.items()},
        "real_video_paths": {split: sorted(split_reals[split]) for split in SPLITS},
        "fake_video_paths": {
            method: {split: sorted(split_fakes[method][split]) for split in SPLITS}
            for method in methods
        },
        "graph_stats": {
            "nodes": len(all_nodes),
            "unique_edges": len(unique_edges),
            "raw_pair_observations": raw_pair_observations,
            "connected_components": len(components),
            "largest_component_size": max((len(c) for c in components), default=0),
        },
        "split_identity_counts": dict(split_id_counts),
        "split_video_counts": {
            "real": {split: len(split_reals[split]) for split in SPLITS},
            "fake": {
                method: {split: len(split_fakes[method][split]) for split in SPLITS}
                for method in methods
            },
        },
        "audit_stats": {
            "total_real_unmatched": len(unmatched_reals),
            "total_fake_eligible": {
                method: sum(len(split_fakes[method][s]) for s in SPLITS)
                for method in methods
            },
            "total_fake_skipped": {method: len(skipped_fakes[method]) for method in methods},
            "parse_failures": {method: len(v) for method, v in parse_failures.items()},
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Identity graph split complete -> {manifest_path}")
    print(f"  Nodes: {len(all_nodes):,} | Unique edges: {len(unique_edges):,} | Components: {len(components):,}")
    print(
        f"  Split identities: train={split_id_counts['train']:,}, "
        f"val={split_id_counts['val']:,}, test={split_id_counts['test']:,}"
    )


# ---------------------------------------------------------------------------
# Frame Extraction Engine (DF40-FS-Preprocessing Cell 25)
# ---------------------------------------------------------------------------

def compute_frame_indices(total_frames, target_count):
    """Evenly spaced frame indices via np.linspace, deduplicated preserving order."""
    if total_frames <= 0:
        return []
    if total_frames <= target_count:
        return list(range(total_frames))
    indices = np.linspace(0, total_frames - 1, num=target_count, dtype=int)
    seen = set()
    unique = []
    for idx in indices:
        idx_int = int(idx)
        if idx_int not in seen:
            seen.add(idx_int)
            unique.append(idx_int)
    return unique


def extract_frames_from_video(video_path, output_dir, target_count, video_counter, jpeg_quality=JPEG_QUALITY):
    result = {
        "video_path": video_path,
        "output_dir": output_dir,
        "total_frames_metadata": 0,
        "target_frames": target_count,
        "frames_saved": 0,
        "status": "failed",
        "failure_reason": "",
    }

    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    if not os.path.isfile(video_path):
        result["failure_reason"] = "file_not_found"
        return result

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        result["failure_reason"] = "cv2_cannot_open"
        return result

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    result["total_frames_metadata"] = total_frames
    if total_frames <= 0:
        cap.release()
        result["failure_reason"] = "zero_frame_count"
        return result

    indices = compute_frame_indices(total_frames, target_count)
    if not indices:
        cap.release()
        result["failure_reason"] = "no_valid_indices"
        return result

    os.makedirs(output_dir, exist_ok=True)
    saved = 0

    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        fname = f"{video_counter:05d}_{video_stem}_f{frame_idx:06d}.jpg"
        out_path = os.path.join(output_dir, fname)
        try:
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            saved += 1
        except Exception as exc:
            tqdm.write(f"  [WARN] Failed to write frame {frame_idx} for {video_stem}: {exc}")

    cap.release()
    result["frames_saved"] = saved

    if saved == 0:
        result["status"] = "failed"
        result["failure_reason"] = "all_frame_reads_failed"
    elif saved < len(indices):
        result["status"] = "partial"
        result["failure_reason"] = f"only_{saved}_of_{len(indices)}_frames_saved"
    else:
        result["status"] = "success"

    return result


def run_frame_extraction(
    manifest_path,
    output_dir,
    log_csv_path,
    real_frames_per_video=REAL_FRAMES_PER_VIDEO,
    fake_frames_per_video=FAKE_FRAMES_PER_VIDEO,
    jpeg_quality=JPEG_QUALITY,
    seed=SEED,
):
    random.seed(seed)
    np.random.seed(seed)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    real_video_paths = manifest["real_video_paths"]
    fake_video_paths = manifest["fake_video_paths"]
    methods = manifest.get("methods", list(fake_video_paths.keys()))

    for split in SPLITS:
        os.makedirs(os.path.join(output_dir, split, "real"), exist_ok=True)
        for method in methods:
            os.makedirs(os.path.join(output_dir, split, "fake", method), exist_ok=True)

    csv_rows = []
    video_counter = 0
    total_real_frames = 0
    total_fake_frames = 0

    for split in SPLITS:
        paths = list(real_video_paths.get(split, []))
        random.shuffle(paths)
        out_dir = os.path.join(output_dir, split, "real")
        for vpath in tqdm(paths, desc=f"real/{split}", unit="video"):
            video_counter += 1
            res = extract_frames_from_video(
                vpath, out_dir, real_frames_per_video, video_counter, jpeg_quality=jpeg_quality
            )
            res["split"] = split
            res["class"] = "real"
            res["method"] = "ffpp_original"
            csv_rows.append(res)
            total_real_frames += res["frames_saved"]

    for method in methods:
        for split in SPLITS:
            paths = list(fake_video_paths.get(method, {}).get(split, []))
            random.shuffle(paths)
            out_dir = os.path.join(output_dir, split, "fake", method)
            for vpath in tqdm(paths, desc=f"{method}/{split}", unit="video", leave=False):
                video_counter += 1
                res = extract_frames_from_video(
                    vpath, out_dir, fake_frames_per_video, video_counter, jpeg_quality=jpeg_quality
                )
                res["split"] = split
                res["class"] = "fake"
                res["method"] = method
                csv_rows.append(res)
                total_fake_frames += res["frames_saved"]

    if log_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_csv_path)), exist_ok=True)
        csv_fields = [
            "video_path", "split", "class", "method", "output_dir",
            "total_frames_metadata", "target_frames", "frames_saved",
            "status", "failure_reason",
        ]
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(csv_rows)

    print(f"Frame extraction complete -> {output_dir}")
    print(f"  Real frames: {total_real_frames:,} | Fake frames: {total_fake_frames:,}")


# ---------------------------------------------------------------------------
# RetinaFace Crop Engine + Blur Filter + BK-Tree pHash Dedup
# (DF40-FS-Preprocessing Cell 29 & Preprocessing.ipynb Cell 53)
# ---------------------------------------------------------------------------

def _hash_dist(h1, h2):
    return h1 - h2


def master_crop_engine(
    img_path,
    save_path,
    bk_tree,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    min_face_size=MIN_FACE_SIZE,
    min_face_ratio=MIN_FACE_RATIO,
    blur_threshold=BLUR_THRESHOLD,
    phash_hamming_max=PHASH_HAMMING_MAX,
    padding=PADDING,
    resize_target=RESIZE_TARGET,
    detection_scale=DETECTION_SCALE,
    jpeg_quality=JPEG_QUALITY,
):
    """
    Production RetinaFace face extraction engine:
      1. Optional 1080p bypass: downscale by detection_scale (default 0.5x) for detection,
         then upscale bounding box coordinates back to original resolution.
      2. Select largest detected face by bounding-box area.
      3. Enforce confidence >= 0.90, min face size >= 30 px, min face ratio >= 0.005.
      4. Crop with 25 px boundary-clamped padding.
      5. Reject blurry crops where Laplacian variance < 25.0.
      6. Convert BGR -> RGB and resize to 260x260 with Image.BICUBIC.
      7. Deduplicate via BK-tree pHash Hamming distance <= 2.
      8. Export JPEG at quality=95.
    """
    from retinaface import RetinaFace

    try:
        img_cv = cv2.imread(img_path)
        if img_cv is None:
            return False, "Corrupted Image", 0.0, 0.0, "", "[]"

        height, width = img_cv.shape[:2]

        if detection_scale != 1.0:
            scan_cv = cv2.resize(img_cv, (0, 0), fx=detection_scale, fy=detection_scale)
        else:
            scan_cv = img_cv

        faces = RetinaFace.detect_faces(scan_cv)
        if not isinstance(faces, dict) or len(faces) == 0:
            return False, "No Face Detected", 0.0, 0.0, "", "[]"

        largest_area = 0
        best_face = None
        for face in faces.values():
            box = face.get("facial_area")
            if box is None:
                continue
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > largest_area:
                largest_area = area
                best_face = face

        if best_face is None:
            return False, "No Valid Face Found", 0.0, 0.0, "", "[]"

        raw_box = best_face["facial_area"]
        if detection_scale != 1.0:
            box = [int(coord / detection_scale) for coord in raw_box]
        else:
            box = [int(coord) for coord in raw_box]
        str_box = f"[{box[0]}, {box[1]}, {box[2]}, {box[3]}]"

        confidence = float(best_face["score"])
        if confidence < confidence_threshold:
            return False, "Low Confidence", confidence, 0.0, "", str_box

        face_w = box[2] - box[0]
        face_h = box[3] - box[1]
        if face_w < min_face_size or face_h < min_face_size:
            return False, "Resolution Too Small", confidence, 0.0, "", str_box

        if (face_w * face_h) / (width * height) < min_face_ratio:
            return False, "Face Ratio Too Small", confidence, 0.0, "", str_box

        x_min = max(0, box[0] - padding)
        y_min = max(0, box[1] - padding)
        x_max = min(width, box[2] + padding)
        y_max = min(height, box[3] + padding)

        cropped_cv = img_cv[y_min:y_max, x_min:x_max]
        gray_crop = cv2.cvtColor(cropped_cv, cv2.COLOR_BGR2GRAY)
        blur_val = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())

        if blur_val < blur_threshold:
            return False, "Motion Blur Detected", confidence, blur_val, "", str_box

        cropped_pil = Image.fromarray(cv2.cvtColor(cropped_cv, cv2.COLOR_BGR2RGB))
        standardized = cropped_pil.resize(resize_target, Image.BICUBIC)

        new_hash = imagehash.phash(standardized)
        if bk_tree is not None:
            if bk_tree.find(new_hash, phash_hamming_max):
                return (
                    False,
                    f"Duplicate (Hamming<={phash_hamming_max})",
                    confidence,
                    blur_val,
                    str(new_hash),
                    str_box,
                )
            bk_tree.add(new_hash)

        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        standardized.save(save_path, format="JPEG", quality=jpeg_quality)
        return True, "Accepted", confidence, blur_val, str(new_hash), str_box

    except Exception as exc:
        return False, f"Engine Error: {exc}", 0.0, 0.0, "", "[]"


def compute_real_quotas(real_cap):
    quotas = {f"{split}_real": int(real_cap * prop) for split, prop in SPLIT_PROPORTIONS.items()}
    assigned = sum(quotas.values())
    quotas["train_real"] += real_cap - assigned
    return quotas


def compute_fake_quotas(fake_total, methods, method_weights):
    quotas = {}
    method_totals = {}
    total_weight = sum(method_weights[m] for m in methods)

    allocated = 0
    for i, method in enumerate(methods):
        if i == len(methods) - 1:
            method_total = fake_total - allocated
        else:
            method_total = int(fake_total * method_weights[method] / total_weight)
        method_totals[method] = method_total
        allocated += method_total

    for method, total in method_totals.items():
        for split, prop in SPLIT_PROPORTIONS.items():
            quotas[f"{split}_fake_{method}"] = int(total * prop)
        assigned = sum(quotas[f"{s}_fake_{method}"] for s in SPLITS)
        quotas[f"train_fake_{method}"] += total - assigned

    return quotas, method_totals


def _collect_images_recursive(directory):
    paths = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                paths.append(os.path.join(root, fname))
    return sorted(paths)


def run_crop_faces(
    input_dir,
    output_dir,
    log_csv_path,
    mode="presplit",
    real_cap=REAL_CAP,
    methods=None,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    min_face_size=MIN_FACE_SIZE,
    min_face_ratio=MIN_FACE_RATIO,
    blur_threshold=BLUR_THRESHOLD,
    phash_hamming_max=PHASH_HAMMING_MAX,
    padding=PADDING,
    resize_size=RESIZE_TARGET[0],
    detection_scale=DETECTION_SCALE,
    jpeg_quality=JPEG_QUALITY,
    seed=SEED,
):
    random.seed(seed)
    np.random.seed(seed)
    start_time = time.time()
    resize_target = (resize_size, resize_size)

    for split in SPLITS:
        os.makedirs(os.path.join(output_dir, split, "real"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "fake"), exist_ok=True)

    accepted = {}
    rejection_reasons = defaultdict(int)
    csv_rows = []

    if mode == "presplit":
        # Matches DF40-FS-Preprocessing.ipynb Cell 29:
        # Input tree: input_dir/{train,val,test}/{real, fake/<method>}
        if methods is None:
            fake_train_dir = os.path.join(input_dir, "train", "fake")
            discovered = sorted(
                d for d in os.listdir(fake_train_dir)
                if os.path.isdir(os.path.join(fake_train_dir, d))
            )
            methods = discovered if discovered else list(DF40_METHODS)

        real_frames = {
            split: _collect_images_recursive(os.path.join(input_dir, split, "real"))
            for split in SPLITS
        }
        fake_frames = {
            method: {
                split: _collect_images_recursive(os.path.join(input_dir, split, "fake", method))
                for split in SPLITS
            }
            for method in methods
        }

        real_quotas = compute_real_quotas(real_cap)
        real_bk_trees = {split: pybktree.BKTree(_hash_dist) for split in SPLITS}

        real_pbar = tqdm(total=sum(real_quotas.values()), desc="Real faces", unit="face")
        for split in SPLITS:
            paths = list(real_frames[split])
            random.shuffle(paths)
            qkey = f"{split}_real"
            target = real_quotas[qkey]
            out_dir = os.path.join(output_dir, split, "real")
            tree = real_bk_trees[split]
            accepted[qkey] = 0

            for img_path in paths:
                if accepted[qkey] >= target:
                    break
                save_path = os.path.join(out_dir, os.path.basename(img_path))
                passed, reason, conf, blur, phash_val, bbox = master_crop_engine(
                    img_path,
                    save_path,
                    tree,
                    confidence_threshold=confidence_threshold,
                    min_face_size=min_face_size,
                    min_face_ratio=min_face_ratio,
                    blur_threshold=blur_threshold,
                    phash_hamming_max=phash_hamming_max,
                    padding=padding,
                    resize_target=resize_target,
                    detection_scale=detection_scale,
                    jpeg_quality=jpeg_quality,
                )
                if passed:
                    accepted[qkey] += 1
                    real_pbar.update(1)
                    csv_rows.append([
                        img_path, split, "real", "original",
                        "Accepted", "None", round(conf, 4), round(blur, 2), phash_val, bbox,
                    ])
                else:
                    rejection_reasons[reason] += 1
                    csv_rows.append([
                        img_path, split, "real", "original",
                        "Rejected", reason, round(conf, 4), round(blur, 2), phash_val, bbox,
                    ])
        real_pbar.close()

        actual_real_total = sum(accepted.get(f"{s}_real", 0) for s in SPLITS)
        weights = {
            m: METHOD_WEIGHTS.get(m, max(1, sum(len(fake_frames[m][s]) for s in SPLITS)))
            for m in methods
        }
        fake_quotas, _ = compute_fake_quotas(actual_real_total, methods, weights)
        fake_bk_trees = {split: pybktree.BKTree(_hash_dist) for split in SPLITS}

        fake_pbar = tqdm(total=sum(fake_quotas.values()), desc="Fake faces", unit="face")
        for method in methods:
            for split in SPLITS:
                qkey = f"{split}_fake_{method}"
                target = fake_quotas[qkey]
                accepted[qkey] = 0
                paths = list(fake_frames[method][split])
                random.shuffle(paths)
                out_dir = os.path.join(output_dir, split, "fake")
                tree = fake_bk_trees[split]

                for img_path in paths:
                    if accepted[qkey] >= target:
                        break
                    fname = f"{method}_{os.path.basename(img_path)}"
                    save_path = os.path.join(out_dir, fname)
                    passed, reason, conf, blur, phash_val, bbox = master_crop_engine(
                        img_path,
                        save_path,
                        tree,
                        confidence_threshold=confidence_threshold,
                        min_face_size=min_face_size,
                        min_face_ratio=min_face_ratio,
                        blur_threshold=blur_threshold,
                        phash_hamming_max=phash_hamming_max,
                        padding=padding,
                        resize_target=resize_target,
                        detection_scale=detection_scale,
                        jpeg_quality=jpeg_quality,
                    )
                    if passed:
                        accepted[qkey] += 1
                        fake_pbar.update(1)
                        csv_rows.append([
                            img_path, split, "fake", method,
                            "Accepted", "None", round(conf, 4), round(blur, 2), phash_val, bbox,
                        ])
                    else:
                        rejection_reasons[reason] += 1
                        csv_rows.append([
                            img_path, split, "fake", method,
                            "Rejected", reason, round(conf, 4), round(blur, 2), phash_val, bbox,
                        ])
        fake_pbar.close()

    else:
        # Matches Preprocessing.ipynb Cell 26 (flat real/ and fake/ directories -> 70/15/15)
        real_quotas = compute_real_quotas(real_cap)
        target_quotas = {}
        for split in SPLITS:
            target_quotas[f"{split}_real"] = real_quotas[f"{split}_real"]
            target_quotas[f"{split}_fake"] = real_quotas[f"{split}_real"]
        accepted = {k: 0 for k in target_quotas}
        global_tree = pybktree.BKTree(_hash_dist)

        image_files = (
            [(p, "real") for p in _collect_images_recursive(os.path.join(input_dir, "real"))]
            + [(p, "fake") for p in _collect_images_recursive(os.path.join(input_dir, "fake"))]
        )
        random.shuffle(image_files)

        pbar = tqdm(total=sum(target_quotas.values()), desc="Securing quota", unit="face")
        for img_path, cat_name in image_files:
            bucket_key = None
            assigned_split = None
            for split in SPLITS:
                candidate_key = f"{split}_{cat_name}"
                if accepted[candidate_key] < target_quotas[candidate_key]:
                    bucket_key = candidate_key
                    assigned_split = split
                    break
            if bucket_key is None:
                continue

            save_path = os.path.join(output_dir, assigned_split, cat_name, os.path.basename(img_path))
            if os.path.exists(save_path):
                rejection_reasons["Output Filename Collision"] += 1
                continue

            passed, reason, conf, blur, phash_val, bbox = master_crop_engine(
                img_path,
                save_path,
                global_tree,
                confidence_threshold=confidence_threshold,
                min_face_size=min_face_size,
                min_face_ratio=min_face_ratio,
                blur_threshold=blur_threshold,
                phash_hamming_max=phash_hamming_max,
                padding=padding,
                resize_target=resize_target,
                detection_scale=detection_scale,
                jpeg_quality=jpeg_quality,
            )
            if passed:
                accepted[bucket_key] += 1
                pbar.update(1)
                csv_rows.append([
                    img_path, assigned_split, cat_name, "flat",
                    "Accepted", "None", round(conf, 4), round(blur, 2), phash_val, bbox,
                ])
            else:
                rejection_reasons[reason] += 1
                csv_rows.append([
                    img_path, assigned_split, cat_name, "flat",
                    "Rejected", reason, round(conf, 4), round(blur, 2), phash_val, bbox,
                ])
            if all(accepted[k] >= target_quotas[k] for k in target_quotas):
                break
        pbar.close()

    if log_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_csv_path)), exist_ok=True)
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "input_path", "split", "class", "method",
                "status", "reason", "confidence", "blur_score", "phash", "bounding_box",
            ])
            writer.writerows(csv_rows)

    elapsed = time.time() - start_time
    print(f"\nFace extraction complete in {elapsed:.1f}s -> {output_dir}")
    print(f"  Total accepted: {sum(accepted.values()):,} | Total rejected: {sum(rejection_reasons.values()):,}")
    for reason, count in sorted(rejection_reasons.items(), key=lambda x: -x[1]):
        print(f"    {reason:<40}: {count:,}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="DFDS-XAI Preprocessing Pipeline (Identity Graph Split, Frame Extraction, RetinaFace Crop Engine)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("split", help="Build undirected identity graph and write 70/15/15 split_manifest.json.")
    p_split.add_argument("--real-dir", required=True, help="Directory of original real videos (e.g., 000.mp4).")
    p_split.add_argument("--fake-dir", required=True, help="Root directory containing per-method fake video subfolders.")
    p_split.add_argument("--output-manifest", required=True, help="Output JSON path for split_manifest.json.")
    p_split.add_argument("--methods", nargs="+", default=DF40_METHODS, help="Fake manipulation subfolder names.")
    p_split.add_argument("--seed", type=int, default=SEED)

    p_frames = sub.add_parser("extract-frames", help="Extract evenly-spaced video frames from split_manifest.json.")
    p_frames.add_argument("--manifest", required=True, help="Path to split_manifest.json generated by 'split'.")
    p_frames.add_argument("--output-dir", required=True, help="Directory to write extracted raw JPEG frames.")
    p_frames.add_argument("--log-csv", default=None, help="Optional CSV log output path.")
    p_frames.add_argument("--real-frames", type=int, default=REAL_FRAMES_PER_VIDEO)
    p_frames.add_argument("--fake-frames", type=int, default=FAKE_FRAMES_PER_VIDEO)
    p_frames.add_argument("--jpeg-quality", type=int, default=JPEG_QUALITY)
    p_frames.add_argument("--seed", type=int, default=SEED)

    p_crop = sub.add_parser("crop-faces", help="Run RetinaFace crop engine, blur filter, and BK-tree pHash dedup.")
    p_crop.add_argument("--input-dir", required=True, help="Input frames/images directory.")
    p_crop.add_argument("--output-dir", required=True, help="Output directory for standardized 260x260 face JPEGs.")
    p_crop.add_argument("--log-csv", default=None, help="Optional CSV log output path.")
    p_crop.add_argument("--mode", choices=["presplit", "flat"], default="presplit")
    p_crop.add_argument("--real-cap", type=int, default=REAL_CAP)
    p_crop.add_argument("--methods", nargs="+", default=None)
    p_crop.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD)
    p_crop.add_argument("--min-face-size", type=int, default=MIN_FACE_SIZE)
    p_crop.add_argument("--min-face-ratio", type=float, default=MIN_FACE_RATIO)
    p_crop.add_argument("--blur-threshold", type=float, default=BLUR_THRESHOLD)
    p_crop.add_argument("--phash-max", type=int, default=PHASH_HAMMING_MAX)
    p_crop.add_argument("--padding", type=int, default=PADDING)
    p_crop.add_argument("--resize-size", type=int, default=RESIZE_TARGET[0])
    p_crop.add_argument("--detection-scale", type=float, default=DETECTION_SCALE)
    p_crop.add_argument("--jpeg-quality", type=int, default=JPEG_QUALITY)
    p_crop.add_argument("--seed", type=int, default=SEED)

    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "split":
        run_identity_split(
            real_dir=args.real_dir,
            fake_dir=args.fake_dir,
            manifest_path=args.output_manifest,
            methods=args.methods,
            seed=args.seed,
        )
    elif args.command == "extract-frames":
        run_frame_extraction(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            log_csv_path=args.log_csv,
            real_frames_per_video=args.real_frames,
            fake_frames_per_video=args.fake_frames,
            jpeg_quality=args.jpeg_quality,
            seed=args.seed,
        )
    elif args.command == "crop-faces":
        run_crop_faces(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            log_csv_path=args.log_csv,
            mode=args.mode,
            real_cap=args.real_cap,
            methods=args.methods,
            confidence_threshold=args.confidence,
            min_face_size=args.min_face_size,
            min_face_ratio=args.min_face_ratio,
            blur_threshold=args.blur_threshold,
            phash_hamming_max=args.phash_max,
            padding=args.padding,
            resize_size=args.resize_size,
            detection_scale=args.detection_scale,
            jpeg_quality=args.jpeg_quality,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
