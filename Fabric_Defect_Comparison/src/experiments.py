import csv
import shutil
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import RTDETR, YOLO

from src.config import (
    CLASS_NAMES,
    DATASET_DIR,
    DEVICE,
    EXPERIMENT_DIR,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    RTDETR_MODEL_DIR,
    YOLO_MODEL_DIR,
)
from src.evaluate import (
    draw_annotated_panel,
    evaluate_predictions_at_conf,
    load_ground_truth_for_split,
    match_predictions_to_gt,
    prf_from_counts,
)

CONFIDENCE_LEVELS = [0.25, 0.50, 0.75]
BRIGHTNESS_LEVELS = {
    "dark": 0.70,
    "normal": 1.00,
    "bright": 1.30,
}
BRIGHTNESS_SUBSET_SIZE = 12


def select_brightness_subset(records, max_count=BRIGHTNESS_SUBSET_SIZE):
    """Select a balanced subset of held-out test images (2 per dominant class where available)."""
    chosen = []
    per_class = {c: 0 for c in range(len(CLASS_NAMES))}
    for rec in records:
        if rec["gt_boxes"]:
            dom = rec["gt_boxes"][0]["class_id"]
            if per_class[dom] < 2:
                chosen.append(rec)
                per_class[dom] += 1
        if len(chosen) >= max_count:
            break
    for rec in records:
        if len(chosen) >= max_count:
            break
        if rec not in chosen:
            chosen.append(rec)
    return chosen


def run_confidence_study(models, test_records):
    """Compare both models at confidence thresholds 0.25, 0.50, and 0.75 with P/R/F1/TP/FP/FN."""
    rows = []
    for model_name, model in models.items():
        for conf in CONFIDENCE_LEVELS:
            print(f"{model_name}: confidence study conf={conf:.2f}")
            t0 = time.perf_counter()
            res = evaluate_predictions_at_conf(
                model, test_records, conf_thresh=conf, iou_thresh=IOU_THRESHOLD
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            total_dets = res["tp"] + res["fp"]
            rows.append({
                "model": model_name,
                "confidence": f"{conf:.2f}",
                "images": len(test_records),
                "detections": total_dets,
                "tp": res["tp"],
                "fp": res["fp"],
                "fn": res["fn"],
                "precision": round(res["precision"], 4),
                "recall": round(res["recall"], 4),
                "f1": round(res["f1"], 4),
                "elapsed_seconds": round(elapsed, 4),
            })
    return rows


def run_brightness_study(models, subset_records):
    """Create dark/normal/bright copies of test subset (never used for training) and compare predictions."""
    b_root = EXPERIMENT_DIR / "brightness_images"
    if b_root.exists():
        shutil.rmtree(b_root)

    rows = []
    preds_cache = {name: {} for name in models}

    for b_name, factor in BRIGHTNESS_LEVELS.items():
        b_dir = b_root / b_name
        b_dir.mkdir(parents=True, exist_ok=True)
        altered_records = []

        for rec in subset_records:
            img = cv2.imread(str(rec["image_path"]))
            adjusted = cv2.convertScaleAbs(img, alpha=factor, beta=0)
            dest = b_dir / rec["image_path"].name
            cv2.imwrite(str(dest), adjusted)
            altered_records.append({
                **rec,
                "image_path": dest,
            })

        for model_name, model in models.items():
            print(f"{model_name}: brightness study ({b_name}, factor={factor})")
            t0 = time.perf_counter()
            res = evaluate_predictions_at_conf(
                model, altered_records, conf_thresh=0.25, iou_thresh=IOU_THRESHOLD
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            preds_cache[model_name][b_name] = res["per_image_outcomes"]
            rows.append({
                "model": model_name,
                "brightness": b_name,
                "factor": factor,
                "images": len(altered_records),
                "detections": res["tp"] + res["fp"],
                "tp": res["tp"],
                "fp": res["fp"],
                "fn": res["fn"],
                "precision": round(res["precision"], 4),
                "recall": round(res["recall"], 4),
                "f1": round(res["f1"], 4),
                "elapsed_seconds": round(elapsed, 4),
            })

    # Save 3 visual brightness comparison sheets (first 3 subset images)
    vis_dir = EXPERIMENT_DIR / "brightness_visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(min(3, len(subset_records))):
        img_name = subset_records[idx]["image_path"].name
        model_rows = []
        for model_name in models:
            panels = []
            for b_name in ("dark", "normal", "bright"):
                out = preds_cache[model_name][b_name][idx]
                panels.append(
                    draw_annotated_panel(
                        out["image_path"], out["gt_boxes"], out["preds"],
                        f"{model_name} | {b_name} | TP:{out['tp']} FP:{out['fp']} FN:{out['fn']}"
                    )
                )
            model_rows.append(np.hstack(panels))
        cv2.imwrite(str(vis_dir / f"brightness_compare_{img_name}"), np.vstack(model_rows))

    return rows


def plot_experiments(conf_rows, bright_rows):
    """Generate summary charts for confidence-threshold and brightness studies."""
    # 1. Confidence threshold Precision/Recall plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for model_name, marker in [("YOLO11n", "o"), ("RT-DETR-L", "s")]:
        sub = [r for r in conf_rows if r["model"] == model_name]
        xs = [float(r["confidence"]) for r in sub]
        axes[0].plot(xs, [r["precision"] for r in sub], marker=marker, label=f"{model_name} Precision")
        axes[0].plot(xs, [r["recall"] for r in sub], marker=marker, linestyle="--", label=f"{model_name} Recall")
    axes[0].set_title("Confidence Threshold vs Precision & Recall (Test Set)")
    axes[0].set_xlabel("Confidence Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks([0.25, 0.50, 0.75])
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # 2. Brightness study detections & F1 plot
    b_labels = ["dark", "normal", "bright"]
    x = np.arange(len(b_labels))
    width = 0.35
    for i, model_name in enumerate(["YOLO11n", "RT-DETR-L"]):
        sub = {r["brightness"]: r for r in bright_rows if r["model"] == model_name}
        f1s = [sub[b]["f1"] for b in b_labels]
        axes[1].bar(x + (i - 0.5) * width, f1s, width=width, label=model_name)
    axes[1].set_title("Brightness Robustness (F1 @ conf=0.25)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Dark (0.7x)", "Normal (1.0x)", "Bright (1.3x)"])
    axes[1].set_ylabel("F1-score")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(EXPERIMENT_DIR / "experiment_plots.png", dpi=150)
    plt.close(fig)


def main():
    test_records = load_ground_truth_for_split("test")
    subset_records = select_brightness_subset(test_records)

    models = {
        "YOLO11n": YOLO(str(YOLO_MODEL_DIR / "training" / "weights" / "best.pt")),
        "RT-DETR-L": RTDETR(str(RTDETR_MODEL_DIR / "training" / "weights" / "best.pt")),
    }

    conf_rows = run_confidence_study(models, test_records)
    bright_rows = run_brightness_study(models, subset_records)

    conf_csv = EXPERIMENT_DIR / "confidence_study.csv"
    with open(conf_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(conf_rows[0].keys()))
        writer.writeheader()
        writer.writerows(conf_rows)

    bright_csv = EXPERIMENT_DIR / "brightness_study.csv"
    with open(bright_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(bright_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bright_rows)

    # Combined experiment_results.csv for backward compatibility
    combined_rows = []
    for r in conf_rows:
        combined_rows.append({"experiment": "confidence", **r})
    for r in bright_rows:
        combined_rows.append({"experiment": "brightness", **r})
    all_fields = sorted({k for row in combined_rows for k in row})
    with open(EXPERIMENT_DIR / "experiment_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(combined_rows)

    plot_experiments(conf_rows, bright_rows)
    print("\nRequired experiments completed.")
    print(f"Confidence study: {conf_csv}")
    print(f"Brightness study: {bright_csv}")


if __name__ == "__main__":
    main()
