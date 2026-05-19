"""
Task 1: Single-Stage Detection using YOLO on BIRDSAI Dataset
=============================================================
Usage:
    python task1.py --mode train --input_dir /path/to/TrainReal
    python task1.py --mode evaluate --input_dir /path/to/TestReal --model_path best_yolo.pt

For Kaggle: Run cells marked with # === CELL N === sequentially.
"""

import os
import csv
import glob
import shutil
import random
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for script mode
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from collections import defaultdict
from PIL import Image
import yaml
import json
import time

# ──────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────
CLASS_NAMES = {0: "Animal", 1: "Human"}
YOLO_CLASS_MAP = {0: 0, 1: 1}  # BIRDSAI class -> YOLO class

# Scale thresholds (average bbox area per video, in pixels)
SMALL_THRESHOLD = 200
MEDIUM_THRESHOLD = 2000

# ──────────────────────────────────────────────────────────────
# ANNOTATION PARSING
# ──────────────────────────────────────────────────────────────
def parse_mot_annotation(csv_path):
    """
    Parse MOT-format CSV annotation file.
    Columns: frame, id, x, y, w, h, class, species, occlusion, noise
    Returns dict: frame_number -> list of annotation dicts
    """
    annotations = defaultdict(list)
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 7:
                continue
            try:
                frame = int(row[0])
                x = float(row[2])
                y = float(row[3])
                w = float(row[4])
                h = float(row[5])
                cls = int(row[6])
                if cls not in YOLO_CLASS_MAP:
                    continue
                if w <= 0 or h <= 0:
                    continue
                annotations[frame].append({
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'class': cls, 'area': w * h
                })
            except (ValueError, IndexError):
                continue
    return annotations


def get_video_scale_category(annotations):
    """
    Compute average bbox area across ALL annotated objects in a video
    and assign scale category (as per assignment spec).
    """
    all_areas = []
    for frame_anns in annotations.values():
        for ann in frame_anns:
            all_areas.append(ann['area'])
    if len(all_areas) == 0:
        return "medium", 0.0
    avg_area = np.mean(all_areas)
    if avg_area < SMALL_THRESHOLD:
        return "small", avg_area
    elif avg_area < MEDIUM_THRESHOLD:
        return "medium", avg_area
    else:
        return "large", avg_area


def get_image_dimensions(image_path):
    """Get image width and height."""
    with Image.open(image_path) as img:
        return img.size  # (width, height)


# ──────────────────────────────────────────────────────────────
# BIRDSAI → YOLO FORMAT CONVERSION
# ──────────────────────────────────────────────────────────────
def _write_yolo_pair(pair, output_base_dir, split):
    """Write image (symlink or copy) and label file to YOLO directory."""
    img_path = pair['img_path']
    label_lines = pair['label_lines']

    fname_base = f"{pair['video_id']}_{pair['frame_num']:010d}"
    ext = os.path.splitext(img_path)[1]

    img_dst = os.path.join(output_base_dir, "images", split, fname_base + ext)
    lbl_dst = os.path.join(output_base_dir, "labels", split, fname_base + ".txt")

    if not os.path.exists(img_dst):
        try:
            os.symlink(img_path, img_dst)
        except OSError:
            shutil.copy2(img_path, img_dst)

    with open(lbl_dst, 'w') as f:
        f.write('\n'.join(label_lines))


def convert_birdsai_to_yolo(data_dir, output_base_dir, split_name="train", val_ratio=0.15):
    """
    Convert BIRDSAI dataset to YOLO format.

    CRITICAL: When split_name="train", the train/val split is done at the
    VIDEO level (not frame level) to prevent data leakage from near-identical
    consecutive frames.

    Returns: video_info dict with scale categories per video.
    """
    ann_dir = os.path.join(data_dir, "annotations")
    img_dir = os.path.join(data_dir, "images")

    # Create output directories
    splits_to_create = ["train", "val"] if split_name == "train" else ["test"]
    for s in splits_to_create:
        os.makedirs(os.path.join(output_base_dir, "images", s), exist_ok=True)
        os.makedirs(os.path.join(output_base_dir, "labels", s), exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(ann_dir, "*.csv")))
    print(f"Found {len(csv_files)} annotation files in {ann_dir}")

    video_info = {}
    # Collect pairs grouped by video
    pairs_by_video = defaultdict(list)
    total_annotations = 0

    for csv_file in csv_files:
        video_id = os.path.basename(csv_file).replace('.csv', '')
        video_img_dir = os.path.join(img_dir, video_id)

        if not os.path.exists(video_img_dir):
            print(f"  Warning: Image dir not found for {video_id}, skipping.")
            continue

        annotations = parse_mot_annotation(csv_file)
        scale_cat, avg_area = get_video_scale_category(annotations)
        video_info[video_id] = {
            'scale': scale_cat,
            'avg_area': avg_area,
            'num_frames': len(annotations)
        }

        image_files = sorted(glob.glob(os.path.join(video_img_dir, "*.jpg")))
        if not image_files:
            image_files = sorted(glob.glob(os.path.join(video_img_dir, "*.png")))
        if not image_files:
            print(f"  Warning: No images in {video_img_dir}")
            continue

        for img_path in image_files:
            # Per-image dimensions (handles variable resolution across frames)
            img_w, img_h = get_image_dimensions(img_path)

            base = os.path.splitext(os.path.basename(img_path))[0]
            parts = base.split('_')
            try:
                frame_num = int(parts[-1])
            except ValueError:
                continue

            frame_anns = annotations.get(frame_num, [])

            # Skip most empty frames; keep ~5% as hard negatives
            # (lower ratio avoids negative-dominated batches)
            if len(frame_anns) == 0:
                if random.random() > 0.05:
                    continue

            label_lines = []
            for ann in frame_anns:
                yolo_cls = YOLO_CLASS_MAP[ann['class']]
                cx = max(0, min(1, (ann['x'] + ann['w'] / 2) / img_w))
                cy = max(0, min(1, (ann['y'] + ann['h'] / 2) / img_h))
                nw = max(0, min(1, ann['w'] / img_w))
                nh = max(0, min(1, ann['h'] / img_h))
                if nw > 0 and nh > 0:
                    label_lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                    total_annotations += 1

            pairs_by_video[video_id].append({
                'img_path': img_path,
                'label_lines': label_lines,
                'video_id': video_id,
                'frame_num': frame_num,
            })

    # ── Split logic ──────────────────────────────────────────
    if split_name == "train":
        # VIDEO-LEVEL split to avoid data leakage
        random.seed(42)
        video_ids = list(video_info.keys())
        random.shuffle(video_ids)

        val_count = max(1, int(len(video_ids) * val_ratio))
        val_videos = set(video_ids[:val_count])
        train_videos = set(video_ids[val_count:])

        train_n, val_n = 0, 0
        for vid in train_videos:
            for pair in pairs_by_video[vid]:
                _write_yolo_pair(pair, output_base_dir, "train")
                train_n += 1
        for vid in val_videos:
            for pair in pairs_by_video[vid]:
                _write_yolo_pair(pair, output_base_dir, "val")
                val_n += 1

        print(f"\nVideo-level split → Train: {len(train_videos)} videos "
              f"({train_n} imgs), Val: {len(val_videos)} videos ({val_n} imgs)")
        print(f"  Val videos: {sorted(val_videos)}")
    else:
        # Test: write everything to "test" split
        os.makedirs(os.path.join(output_base_dir, "images", "test"), exist_ok=True)
        os.makedirs(os.path.join(output_base_dir, "labels", "test"), exist_ok=True)
        test_n = 0
        for vid, pairs in pairs_by_video.items():
            for pair in pairs:
                _write_yolo_pair(pair, output_base_dir, "test")
                test_n += 1
        print(f"\nTest: {len(pairs_by_video)} videos ({test_n} imgs)")

    print(f"Total annotations written: {total_annotations}")
    print(f"\nVideo scale categories:")
    for vid, info in sorted(video_info.items()):
        print(f"  {vid}: {info['scale']} "
              f"(avg_area={info['avg_area']:.1f}, frames={info['num_frames']})")

    return video_info


# ──────────────────────────────────────────────────────────────
# EVALUATION HELPERS
# ──────────────────────────────────────────────────────────────
def compute_iou(box1, box2):
    """IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def compute_ap(precisions, recalls):
    """AP via all-point interpolation."""
    idx = np.argsort(recalls)
    recalls = np.array(recalls)[idx]
    precisions = np.array(precisions)[idx]

    recalls = np.concatenate([[0], recalls, [1]])
    precisions = np.concatenate([[0], precisions, [0]])

    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    change = np.where(recalls[1:] != recalls[:-1])[0] + 1
    ap = np.sum((recalls[change] - recalls[change - 1]) * precisions[change])
    return ap


def evaluate_detections(predictions, ground_truths, iou_threshold=0.5):
    """
    Per-class AP.
    predictions : list of (confidence, box_xyxy, image_id)
    ground_truths : dict  image_id -> [box_xyxy, ...]
    """
    if not predictions:
        return 0.0, [], []

    predictions.sort(key=lambda x: x[0], reverse=True)

    total_gt = sum(len(gts) for gts in ground_truths.values())
    if total_gt == 0:
        return 0.0, [], []

    gt_matched = {img_id: [False] * len(gts)
                  for img_id, gts in ground_truths.items()}

    tp, fp = [], []
    for conf, pred_box, img_id in predictions:
        gts = ground_truths.get(img_id, [])
        best_iou, best_idx = 0, -1
        for gi, gt_box in enumerate(gts):
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou, best_idx = iou, gi

        if best_iou >= iou_threshold and best_idx >= 0 \
                and not gt_matched[img_id][best_idx]:
            tp.append(1); fp.append(0)
            gt_matched[img_id][best_idx] = True
        else:
            tp.append(0); fp.append(1)

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / total_gt
    precisions = tp_cum / (tp_cum + fp_cum)

    ap = compute_ap(precisions.tolist(), recalls.tolist())
    return ap, precisions, recalls


# ──────────────────────────────────────────────────────────────
# SCALE-WISE + CLASS-WISE mAP EVALUATION
# ──────────────────────────────────────────────────────────────
def run_scale_class_evaluation(model_path, data_dir, iou_threshold=0.5):
    """
    Run YOLO inference on every annotated frame in data_dir and compute
    scale-wise × class-wise mAP@0.5 following the assignment protocol
    (scale determined at video level by mean bbox area).
    """
    from ultralytics import YOLO
    model = YOLO(model_path)

    ann_dir = os.path.join(data_dir, "annotations")
    img_dir = os.path.join(data_dir, "images")
    csv_files = sorted(glob.glob(os.path.join(ann_dir, "*.csv")))

    # Accumulators keyed by (scale, class)
    all_preds   = defaultdict(list)                          # -> [(conf, box, img_id)]
    all_gts     = defaultdict(lambda: defaultdict(list))     # -> {img_id: [box]}
    ovr_preds   = defaultdict(list)
    ovr_gts     = defaultdict(lambda: defaultdict(list))

    img_count = 0

    for csv_file in csv_files:
        video_id = os.path.basename(csv_file).replace('.csv', '')
        video_img_dir = os.path.join(img_dir, video_id)
        if not os.path.exists(video_img_dir):
            continue

        annotations = parse_mot_annotation(csv_file)
        scale_cat, _ = get_video_scale_category(annotations)

        image_files = sorted(glob.glob(os.path.join(video_img_dir, "*.jpg")))
        if not image_files:
            image_files = sorted(glob.glob(os.path.join(video_img_dir, "*.png")))
        if not image_files:
            continue

        print(f"  {video_id}  scale={scale_cat}  frames={len(image_files)}")

        batch_size = 32
        for bs in range(0, len(image_files), batch_size):
            batch = image_files[bs:bs + batch_size]
            results = model.predict(batch, conf=0.01, iou=0.5,
                                    verbose=False, imgsz=640)

            for img_path, result in zip(batch, results):
                base = os.path.splitext(os.path.basename(img_path))[0]
                parts = base.split('_')
                try:
                    frame_num = int(parts[-1])
                except ValueError:
                    continue

                img_id = f"{video_id}_{frame_num}"

                # Ground truths
                for ann in annotations.get(frame_num, []):
                    gt_box = [ann['x'], ann['y'],
                              ann['x'] + ann['w'], ann['y'] + ann['h']]
                    cls = ann['class']
                    all_gts[(scale_cat, cls)][img_id].append(gt_box)
                    ovr_gts[cls][img_id].append(gt_box)

                # Predictions
                if result.boxes is not None:
                    for box in result.boxes:
                        xyxy = box.xyxy[0].cpu().numpy().tolist()
                        conf = float(box.conf[0].cpu())
                        cls_pred = int(box.cls[0].cpu())
                        all_preds[(scale_cat, cls_pred)].append((conf, xyxy, img_id))
                        ovr_preds[cls_pred].append((conf, xyxy, img_id))

                img_count += 1

    print(f"\nTotal frames evaluated: {img_count}")

    # ── Compute APs ──────────────────────────────────────────
    results_table = {}
    scales = ["small", "medium", "large"]
    abbr = {"small": "S", "medium": "M", "large": "L"}

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS  (mAP @ IoU 0.5)")
    print("=" * 60)

    for scale in scales:
        for cls in [0, 1]:
            key = (scale, cls)
            preds = all_preds[key]
            gts   = dict(all_gts[key])
            n_gt  = sum(len(v) for v in gts.values())

            if n_gt == 0 and len(preds) == 0:
                ap = float('nan')
            else:
                ap, _, _ = evaluate_detections(preds, gts, iou_threshold)

            label = f"{abbr[scale]}{CLASS_NAMES[cls][0]} ({scale.capitalize()} {CLASS_NAMES[cls]}s)"
            results_table[label] = ap
            ap_str = f"{ap:.4f}" if not np.isnan(ap) else "N/A"
            print(f"  {label:<35} {ap_str:>8}   (GT={n_gt}, Pred={len(preds)})")

    # Class-wise overall
    print("\n--- Class-wise Overall ---")
    class_aps = {}
    for cls in [0, 1]:
        preds = ovr_preds[cls]
        gts   = dict(ovr_gts[cls])
        n_gt  = sum(len(v) for v in gts.values())
        if n_gt == 0:
            ap = float('nan')
        else:
            ap, _, _ = evaluate_detections(preds, gts, iou_threshold)
        label = f"{CLASS_NAMES[cls]}s (Overall)"
        results_table[label] = ap
        class_aps[cls] = ap
        ap_str = f"{ap:.4f}" if not np.isnan(ap) else "N/A"
        print(f"  {label:<35} {ap_str:>8}   (GT={n_gt}, Pred={len(preds)})")

    valid = [v for v in class_aps.values() if not np.isnan(v)]
    overall = np.mean(valid) if valid else 0.0
    results_table["Overall"] = overall
    print(f"\n  {'Overall mAP@0.5':<35} {overall:.4f}")

    return results_table


def print_results_table(results):
    """Pretty-print the mAP table matching Table 1 in the assignment."""
    print("\n" + "=" * 50)
    print("Table 1: mAP Comparison across Scales and Classes")
    print("=" * 50)
    print(f"  {'Scale / Category':<35} {'YOLO':>8}")
    print("  " + "-" * 45)

    rows = [
        ("SA (Small Animals)",   "SA (Small Animals)"),
        ("MA (Medium Animals)",  "MA (Medium Animals)"),
        ("LA (Large Animals)",   "LA (Large Animals)"),
        ("Animals (Overall)",    "Animals (Overall)"),
        ("SH (Small Humans)",    "SH (Small Humans)"),
        ("MH (Medium Humans)",   "MH (Medium Humans)"),
        ("LH (Large Humans)",    "LH (Large Humans)"),
        ("Humans (Overall)",     "Humans (Overall)"),
        ("Overall",              "Overall"),
    ]

    for display, key in rows:
        val = results.get(key, float('nan'))
        if isinstance(val, float) and np.isnan(val):
            print(f"  {display:<35} {'N/A':>8}")
        else:
            print(f"  {display:<35} {val:>8.4f}")
    print("=" * 50)


# ──────────────────────────────────────────────────────────────
# TRAINING CURVES
# ──────────────────────────────────────────────────────────────
def plot_training_curves(results_dir, output_dir):
    """Plot loss / mAP / LR curves from YOLO results.csv."""
    import pandas as pd

    csv_path = os.path.join(results_dir, 'results.csv')
    if not os.path.exists(csv_path):
        print(f"results.csv not found in {results_dir}")
        return

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Task 1: YOLO Training Curves', fontsize=16, fontweight='bold')

    # Row 0: losses
    for ax, prefix, title in zip(
        axes[0], ['train', 'val', 'total'],
        ['Training Losses', 'Validation Losses', 'Total Loss']
    ):
        if prefix in ('train', 'val'):
            for col in [f'{prefix}/box_loss', f'{prefix}/cls_loss', f'{prefix}/dfl_loss']:
                if col in df.columns:
                    ax.plot(df['epoch'], df[col], label=col.split('/')[-1])
        else:
            t = sum(df[c] for c in ['train/box_loss','train/cls_loss','train/dfl_loss'] if c in df.columns)
            v = sum(df[c] for c in ['val/box_loss','val/cls_loss','val/dfl_loss'] if c in df.columns)
            ax.plot(df['epoch'], t, label='Train')
            ax.plot(df['epoch'], v, label='Val')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title(title)
        ax.legend(); ax.grid(True, alpha=0.3)

    # Row 1: metrics
    ax = axes[1][0]
    for col in ['metrics/mAP50(B)', 'metrics/mAP50-95(B)']:
        if col in df.columns:
            ax.plot(df['epoch'], df[col], label=col.split('/')[-1])
    ax.set_xlabel('Epoch'); ax.set_ylabel('mAP'); ax.set_title('mAP'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1][1]
    for col in ['metrics/precision(B)', 'metrics/recall(B)']:
        if col in df.columns:
            ax.plot(df['epoch'], df[col], label=col.split('/')[-1])
    ax.set_xlabel('Epoch'); ax.set_ylabel('Value'); ax.set_title('Precision & Recall'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1][2]
    for col in df.columns:
        if 'lr' in col:
            ax.plot(df['epoch'], df[col], label=col)
    ax.set_xlabel('Epoch'); ax.set_ylabel('LR'); ax.set_title('Learning Rate'); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved → {out}")


# ──────────────────────────────────────────────────────────────
# QUALITATIVE VISUALISATION
# ──────────────────────────────────────────────────────────────
def visualize_predictions(model_path, data_dir, output_dir, num_samples=8):
    """Draw GT vs predicted boxes on sample images."""
    from ultralytics import YOLO
    model = YOLO(model_path)

    ann_dir = os.path.join(data_dir, "annotations")
    img_dir = os.path.join(data_dir, "images")
    csv_files = sorted(glob.glob(os.path.join(ann_dir, "*.csv")))

    candidates = []
    for csv_file in csv_files:
        video_id = os.path.basename(csv_file).replace('.csv', '')
        video_img_dir = os.path.join(img_dir, video_id)
        if not os.path.exists(video_img_dir):
            continue
        annotations = parse_mot_annotation(csv_file)
        for img_path in sorted(glob.glob(os.path.join(video_img_dir, "*.jpg"))):
            base = os.path.splitext(os.path.basename(img_path))[0]
            parts = base.split('_')
            try:
                fn = int(parts[-1])
            except ValueError:
                continue
            if fn in annotations and annotations[fn]:
                candidates.append((img_path, annotations[fn]))
            if len(candidates) >= num_samples * 4:
                break
        if len(candidates) >= num_samples * 4:
            break

    random.seed(123)
    if len(candidates) > num_samples:
        candidates = random.sample(candidates, num_samples)

    cols = 2
    rows = (len(candidates) + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    axes = np.array(axes).flatten()
    fig.suptitle('Task 1 – YOLO Detections  (dashed=GT, solid=Pred)',
                 fontsize=14, fontweight='bold')

    gt_colors  = {0: 'lime',  1: 'cyan'}
    pred_colors = {0: 'red',   1: 'yellow'}

    for i, (img_path, gt_anns) in enumerate(candidates):
        if i >= len(axes):
            break
        ax = axes[i]
        img = Image.open(img_path)
        ax.imshow(img, cmap='gray')

        for ann in gt_anns:
            r = patches.Rectangle((ann['x'], ann['y']), ann['w'], ann['h'],
                                  lw=2, edgecolor=gt_colors[ann['class']],
                                  facecolor='none', linestyle='--')
            ax.add_patch(r)
            ax.text(ann['x'], ann['y'] - 2,
                    f"GT:{CLASS_NAMES[ann['class']]}", fontsize=7,
                    color=gt_colors[ann['class']],
                    bbox=dict(boxstyle='round,pad=0.1', fc='black', alpha=0.5))

        res = model.predict(img_path, conf=0.25, iou=0.5, verbose=False, imgsz=640)[0]
        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                c = float(box.conf[0].cpu())
                cl = int(box.cls[0].cpu())
                r = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                      lw=2, edgecolor=pred_colors.get(cl,'white'),
                                      facecolor='none')
                ax.add_patch(r)
                ax.text(x1, y2+10, f"P:{CLASS_NAMES.get(cl,'?')} {c:.2f}",
                        fontsize=7, color=pred_colors.get(cl,'white'),
                        bbox=dict(boxstyle='round,pad=0.1', fc='black', alpha=0.5))

        ax.set_title(os.path.basename(img_path), fontsize=8)
        ax.axis('off')

    for j in range(len(candidates), len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    out = os.path.join(output_dir, 'qualitative_results.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Qualitative results saved → {out}")


def visualize_failure_cases(model_path, data_dir, output_dir, num_samples=6):
    """Find missed-detection and false-positive heavy frames."""
    from ultralytics import YOLO
    model = YOLO(model_path)

    ann_dir = os.path.join(data_dir, "annotations")
    img_dir = os.path.join(data_dir, "images")
    csv_files = sorted(glob.glob(os.path.join(ann_dir, "*.csv")))

    missed, fp_heavy = [], []

    for csv_file in csv_files[:6]:
        video_id = os.path.basename(csv_file).replace('.csv', '')
        vid_dir = os.path.join(img_dir, video_id)
        if not os.path.exists(vid_dir):
            continue
        annotations = parse_mot_annotation(csv_file)
        imgs = sorted(glob.glob(os.path.join(vid_dir, "*.jpg")))
        sample = random.sample(imgs, min(40, len(imgs)))

        for img_path in sample:
            base = os.path.splitext(os.path.basename(img_path))[0]
            parts = base.split('_')
            try:
                fn = int(parts[-1])
            except ValueError:
                continue
            gt = annotations.get(fn, [])
            res = model.predict(img_path, conf=0.25, iou=0.5, verbose=False, imgsz=640)[0]
            preds = []
            if res.boxes is not None:
                for box in res.boxes:
                    preds.append({
                        'box': box.xyxy[0].cpu().numpy().tolist(),
                        'conf': float(box.conf[0].cpu()),
                        'class': int(box.cls[0].cpu()),
                    })
            if len(gt) > 0 and len(preds) < len(gt) * 0.5:
                missed.append((img_path, gt, preds))
            if len(preds) > len(gt) + 2:
                fp_heavy.append((img_path, gt, preds))

    examples = [(ex, "MISSED DETECTIONS") for ex in missed[:3]] + \
               [(ex, "FALSE POSITIVES")   for ex in fp_heavy[:3]]

    if not examples:
        print("No clear failure cases found.")
        return

    cols = min(3, len(examples))
    rows = (len(examples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7*cols, 5*rows))
    axes = np.array(axes).flatten() if len(examples) > 1 else [axes]
    fig.suptitle('Task 1 – Failure Cases', fontsize=14, fontweight='bold')

    for i, ((img_path, gt, preds), tag) in enumerate(examples):
        if i >= len(axes): break
        ax = axes[i]
        ax.imshow(Image.open(img_path), cmap='gray')
        for ann in gt:
            ax.add_patch(patches.Rectangle((ann['x'], ann['y']), ann['w'], ann['h'],
                         lw=2, edgecolor='lime', facecolor='none', linestyle='--'))
        for p in preds:
            x1,y1,x2,y2 = p['box']
            ax.add_patch(patches.Rectangle((x1,y1), x2-x1, y2-y1,
                         lw=2, edgecolor='red', facecolor='none'))
        ax.set_title(f"{tag}\nGT={len(gt)}  Pred={len(preds)}", fontsize=9)
        ax.axis('off')

    for j in range(len(examples), len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    out = os.path.join(output_dir, 'failure_cases.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Failure cases saved → {out}")


# ──────────────────────────────────────────────────────────────
# SPEED BENCHMARK
# ──────────────────────────────────────────────────────────────
def measure_inference_speed(model_path, data_dir, num_images=100):
    from ultralytics import YOLO
    model = YOLO(model_path)

    imgs = []
    for vd in sorted(glob.glob(os.path.join(data_dir, "images", "*"))):
        if os.path.isdir(vd):
            imgs.extend(sorted(glob.glob(os.path.join(vd, "*.jpg")))[:20])
    imgs = imgs[:num_images]

    # warmup
    _ = model.predict(imgs[0], verbose=False)

    t0 = time.time()
    for im in imgs:
        _ = model.predict(im, verbose=False, imgsz=640)
    elapsed = time.time() - t0

    fps = len(imgs) / elapsed
    ms  = elapsed / len(imgs) * 1000
    print(f"\nSpeed: {fps:.1f} FPS  |  {ms:.1f} ms/image  "
          f"({len(imgs)} images in {elapsed:.1f}s)")
    return fps, ms


# ══════════════════════════════════════════════════════════════
# MAIN: TRAIN / EVALUATE MODE
# ══════════════════════════════════════════════════════════════
def mode_train(args):
    """Full training pipeline."""

    work   = args.work_dir
    ds_dir = os.path.join(work, "yolo_dataset")
    out    = os.path.join(work, "outputs")
    os.makedirs(out, exist_ok=True)

    # 1. Convert dataset
    print("=" * 60)
    print("Step 1: Converting BIRDSAI → YOLO format (video-level split)")
    print("=" * 60)
    video_info = convert_birdsai_to_yolo(
        args.input_dir, ds_dir, split_name="train", val_ratio=0.15
    )

    # 2. Write YAML
    yaml_path = os.path.join(ds_dir, "dataset.yaml")
    cfg = {
        'path': ds_dir,
        'train': 'images/train',
        'val':   'images/val',
        'nc': 2,
        'names': ['Animal', 'Human'],
    }
    with open(yaml_path, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"\nDataset YAML → {yaml_path}")

    for sp in ["train", "val"]:
        n = len(glob.glob(os.path.join(ds_dir, "images", sp, "*")))
        print(f"  {sp}: {n} images")

    # 3. Train
    print("\n" + "=" * 60)
    print("Step 2: Training YOLOv8")
    print("=" * 60)
    from ultralytics import YOLO
    model = YOLO('yolov8s.pt')

    model.train(
        data=yaml_path,
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch_size,
        name='task1_yolo',
        project=os.path.join(work, 'runs'),
        patience=15,
        save=True,
        save_period=10,
        plots=True,
        device=0,
        workers=4,
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        verbose=True,
    )

    best = os.path.join(work, 'runs', 'task1_yolo', 'weights', 'best.pt')
    print(f"\nBest model → {best}")

    # 4. Save training configuration for reproducibility
    training_config = {
        'model': 'yolov8s',
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'imgsz': 640,
        'optimizer': 'SGD (YOLO default)',
        'lr0': 0.01,
        'lrf': 0.01,
        'warmup_epochs': 3,
        'patience': 15,
        'augmentations': {
            'mosaic': 1.0, 'mixup': 0.1, 'copy_paste': 0.1,
            'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4,
            'degrees': 10, 'translate': 0.1, 'scale': 0.5,
            'fliplr': 0.5,
        },
        'val_split': 'video-level (no data leakage)',
        'negative_frame_ratio': 0.05,
        'num_classes': 2,
        'class_names': ['Animal', 'Human'],
    }
    with open(os.path.join(out, 'training_config.json'), 'w') as f:
        json.dump(training_config, f, indent=2)
    print(f"Training config saved → {os.path.join(out, 'training_config.json')}")

    # 5. Training curves
    plot_training_curves(os.path.join(work, 'runs', 'task1_yolo'), out)

    # 5. Save info
    with open(os.path.join(out, 'video_info_train.json'), 'w') as f:
        json.dump(video_info, f, indent=2, default=str)

    shutil.copy2(best, os.path.join(out, 'best_yolo.pt'))
    print(f"Model copied → {os.path.join(out, 'best_yolo.pt')}")
    print("\n✓ Training complete.")


def mode_evaluate(args):
    """Full evaluation pipeline."""

    out = os.path.join(args.work_dir, "outputs")
    os.makedirs(out, exist_ok=True)

    model_path = args.model_path
    if not os.path.exists(model_path):
        # Try common fallback locations
        for candidate in [
            os.path.join(args.work_dir, 'outputs', 'best_yolo.pt'),
            os.path.join(args.work_dir, 'runs', 'task1_yolo', 'weights', 'best.pt'),
        ]:
            if os.path.exists(candidate):
                model_path = candidate
                break
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    print(f"Using model: {model_path}")

    # 1. Quantitative evaluation
    print("\n" + "=" * 60)
    print("Step 1: Scale-wise & Class-wise mAP Evaluation")
    print("=" * 60)
    results = run_scale_class_evaluation(model_path, args.input_dir)
    print_results_table(results)

    with open(os.path.join(out, 'mAP_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Also save as CSV for easy copy-paste into report
    import pandas as pd
    rows_order = [
        "SA (Small Animals)", "MA (Medium Animals)", "LA (Large Animals)",
        "Animals (Overall)",
        "SH (Small Humans)", "MH (Medium Humans)", "LH (Large Humans)",
        "Humans (Overall)", "Overall",
    ]
    csv_rows = []
    for row_name in rows_order:
        val = results.get(row_name, float('nan'))
        csv_rows.append({'Scale / Category': row_name, 'YOLO mAP@0.5': val})
    metrics_df = pd.DataFrame(csv_rows)
    metrics_csv_path = os.path.join(out, 'task1_metrics.csv')
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"Metrics CSV saved → {metrics_csv_path}")

    # 2. Qualitative
    print("\n" + "=" * 60)
    print("Step 2: Qualitative Visualisation")
    print("=" * 60)
    visualize_predictions(model_path, args.input_dir, out, num_samples=8)

    # 3. Failure cases
    print("\n" + "=" * 60)
    print("Step 3: Failure Case Analysis")
    print("=" * 60)
    visualize_failure_cases(model_path, args.input_dir, out, num_samples=6)

    # 4. Speed
    print("\n" + "=" * 60)
    print("Step 4: Inference Speed")
    print("=" * 60)
    measure_inference_speed(model_path, args.input_dir)

    print("\n✓ Evaluation complete.  Results in:", out)


# ──────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ──────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Task 1: YOLO on BIRDSAI dataset"
    )
    parser.add_argument('--mode', type=str, required=True,
                        choices=['train', 'evaluate'],
                        help="'train' or 'evaluate'")
    parser.add_argument('--input_dir', type=str, required=True,
                        help="Path to BIRDSAI data dir (TrainReal or TestReal)")
    parser.add_argument('--model_path', type=str, default='best_yolo.pt',
                        help="Path to trained .pt model (for evaluate mode)")
    parser.add_argument('--work_dir', type=str, default='/kaggle/working',
                        help="Working directory for outputs and checkpoints")
    parser.add_argument('--epochs', type=int, default=50,
                        help="Training epochs (default 50)")
    parser.add_argument('--batch_size', type=int, default=16,
                        help="Batch size (default 16)")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.mode == 'train':
        mode_train(args)
    else:
        mode_evaluate(args)