import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import RTDETR, YOLO

from src.config import (
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    DATASET_DIR,
    DEVICE,
    EVALUATION_DIR,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    RTDETR_MODEL_DIR,
    YOLO_MODEL_DIR,
)

# Small defect threshold: normalized area < 0.02 (~3,460 px^2 at 416x416, or ~8,192 px^2 at 640x640)
SMALL_BOX_AREA_NORM = 0.02


def compute_iou_matrix(boxes_a, boxes_b):
    """Compute pairwise IoU between two arrays of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)[:, None, :]
    b = np.asarray(boxes_b, dtype=np.float32)[None, :, :]

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]))
    area_b = np.maximum(0.0, (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]))
    union = area_a + area_b - inter_area

    return np.where(union > 0, inter_area / union, 0.0)


def load_ground_truth_for_split(split="test"):
    """Load ground-truth boxes in pixel xyxy coordinates for every image in a split."""
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split
    records = []

    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_boxes = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h
                gt_boxes.append({
                    "class_id": cid,
                    "xyxy": [x1, y1, x2, y2],
                    "norm_area": bw * bh,
                    "is_small": (bw * bh) < SMALL_BOX_AREA_NORM,
                })
        records.append({
            "image_path": img_path,
            "width": w,
            "height": h,
            "gt_boxes": gt_boxes,
        })
    return records


def match_predictions_to_gt(predictions, gt_boxes, iou_thresh=IOU_THRESHOLD):
    """
    Greedy 1-to-1 class-aware matching sorted by confidence descending.
    Returns TP, FP, FN counts overall, per-class, and for small GT objects.
    """
    preds_sorted = sorted(predictions, key=lambda p: p["conf"], reverse=True)
    matched_gt = set()

    tp = 0
    fp = 0
    per_class = {c: {"tp": 0, "fp": 0, "fn": 0} for c in range(len(CLASS_NAMES))}
    tp_details = []
    fp_details = []

    for pred in preds_sorted:
        cid = pred["class_id"]
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(gt_boxes):
            if gt_idx in matched_gt or gt["class_id"] != cid:
                continue
            iou = float(compute_iou_matrix([pred["xyxy"]], [gt["xyxy"]])[0, 0])
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            tp += 1
            per_class[cid]["tp"] += 1
            tp_details.append((pred, gt_boxes[best_gt_idx], best_iou))
        else:
            fp += 1
            per_class[cid]["fp"] += 1
            fp_details.append(pred)

    fn = len(gt_boxes) - len(matched_gt)
    fn_details = []
    small_gt_total = 0
    small_gt_matched = 0

    for gt_idx, gt in enumerate(gt_boxes):
        if gt["is_small"]:
            small_gt_total += 1
            if gt_idx in matched_gt:
                small_gt_matched += 1
        if gt_idx not in matched_gt:
            per_class[gt["class_id"]]["fn"] += 1
            fn_details.append(gt)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_class": per_class,
        "small_gt_total": small_gt_total,
        "small_gt_matched": small_gt_matched,
        "tp_details": tp_details,
        "fp_details": fp_details,
        "fn_details": fn_details,
    }


def prf_from_counts(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_predictions_at_conf(model, records, conf_thresh, iou_thresh=IOU_THRESHOLD):
    """Run prediction on records at conf_thresh and compute exact TP/FP/FN/P/R/F1."""
    image_paths = [str(r["image_path"]) for r in records]
    results = model.predict(
        source=image_paths,
        imgsz=IMAGE_SIZE,
        conf=conf_thresh,
        device=DEVICE if torch.cuda.is_available() else "cpu",
        save=False,
        verbose=False,
    )

    total_tp = total_fp = total_fn = 0
    small_total = small_matched = 0
    class_totals = {c: {"tp": 0, "fp": 0, "fn": 0} for c in range(len(CLASS_NAMES))}
    per_image_outcomes = []

    for rec, res in zip(records, results):
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, c, cls_id in zip(xyxy, confs, clss):
                preds.append({
                    "class_id": int(cls_id),
                    "conf": float(c),
                    "xyxy": box.tolist(),
                })

        m = match_predictions_to_gt(preds, rec["gt_boxes"], iou_thresh=iou_thresh)
        total_tp += m["tp"]
        total_fp += m["fp"]
        total_fn += m["fn"]
        small_total += m["small_gt_total"]
        small_matched += m["small_gt_matched"]

        for cid in range(len(CLASS_NAMES)):
            class_totals[cid]["tp"] += m["per_class"][cid]["tp"]
            class_totals[cid]["fp"] += m["per_class"][cid]["fp"]
            class_totals[cid]["fn"] += m["per_class"][cid]["fn"]

        per_image_outcomes.append({
            "image_path": rec["image_path"],
            "gt_boxes": rec["gt_boxes"],
            "preds": preds,
            **m,
        })

    p, r, f1 = prf_from_counts(total_tp, total_fp, total_fn)
    small_recall = small_matched / small_total if small_total > 0 else 0.0

    return {
        "conf": conf_thresh,
        "iou": iou_thresh,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "small_gt_total": small_total,
        "small_gt_matched": small_matched,
        "small_recall": small_recall,
        "class_totals": class_totals,
        "per_image_outcomes": per_image_outcomes,
    }


def draw_annotated_panel(img_path, gt_boxes, preds, title):
    """Draw GT (green) and Predicted (red/blue) boxes with labels onto a copy of the image."""
    canvas = cv2.imread(str(img_path)).copy()
    for gt in gt_boxes:
        x1, y1, x2, y2 = map(int, gt["xyxy"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            canvas, f"GT:{CLASS_NAMES[gt['class_id']]}",
            (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 0), 2
        )
    for pred in preds:
        x1, y1, x2, y2 = map(int, pred["xyxy"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 60, 255), 2)
        cv2.putText(
            canvas, f"{CLASS_NAMES[pred['class_id']]} {pred['conf']:.2f}",
            (x1, min(canvas.shape[0] - 8, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 60, 255), 2
        )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (25, 25, 25), -1)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    return canvas


def save_error_analysis_examples(yolo_outcomes, rtdetr_outcomes):
    """Save qualitative side-by-side panels for TP, FP, FN, and small-defect cases."""
    err_dir = EVALUATION_DIR / "error_analysis"
    err_dir.mkdir(parents=True, exist_ok=True)

    paired = list(zip(yolo_outcomes, rtdetr_outcomes))

    # Pick representative distinct examples across key error/success modes
    examples = {}
    used_images = set()

    for y_out, r_out in paired:
        name = y_out["image_path"].name
        if "correct_detection" not in examples and (y_out["tp"] > 0 and y_out["fp"] == 0 and y_out["fn"] == 0):
            examples["correct_detection"] = (y_out, r_out, "Clean correct detection by YOLO11n vs RT-DETR-L")
            used_images.add(name)
            break

    for y_out, r_out in paired:
        name = y_out["image_path"].name
        if name in used_images:
            continue
        has_small = any(g["is_small"] for g in y_out["gt_boxes"])
        if "correct_detection" not in examples and y_out["tp"] > 0:
            examples["correct_detection"] = (y_out, r_out, "Correct detection example (YOLO11n TP vs RT-DETR-L)")
            used_images.add(name)
        elif "false_positive" not in examples and (y_out["fp"] > 0 or r_out["fp"] > 0):
            examples["false_positive"] = (y_out, r_out, "False positive example (spurious or misclassified detection)")
            used_images.add(name)
        elif "missed_defect" not in examples and (y_out["fn"] > 0 or r_out["fn"] > 0):
            examples["missed_defect"] = (y_out, r_out, "Missed defect (false negative) example")
        elif "small_defect" not in examples and has_small:
            examples["small_defect"] = (y_out, r_out, "Small-defect (<2% image area) comparison")
            used_images.add(name)

    rows = []
    for tag, (y_out, r_out, desc) in examples.items():
        panel_y = draw_annotated_panel(
            y_out["image_path"], y_out["gt_boxes"], y_out["preds"],
            f"YOLO11n | TP:{y_out['tp']} FP:{y_out['fp']} FN:{y_out['fn']}"
        )
        panel_r = draw_annotated_panel(
            r_out["image_path"], r_out["gt_boxes"], r_out["preds"],
            f"RT-DETR-L | TP:{r_out['tp']} FP:{r_out['fp']} FN:{r_out['fn']}"
        )
        combined = np.hstack([panel_y, panel_r])
        out_img = err_dir / f"{tag}_{y_out['image_path'].name}"
        cv2.imwrite(str(out_img), combined)
        rows.append({
            "category": tag,
            "image": y_out["image_path"].name,
            "description": desc,
            "gt_classes": ";".join(CLASS_NAMES[g["class_id"]] for g in y_out["gt_boxes"]),
            "yolo_tp": y_out["tp"],
            "yolo_fp": y_out["fp"],
            "yolo_fn": y_out["fn"],
            "rtdetr_tp": r_out["tp"],
            "rtdetr_fp": r_out["fp"],
            "rtdetr_fn": r_out["fn"],
            "saved_panel": out_img.name,
        })

    csv_path = err_dir / "error_examples.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def evaluate_model(model_name, model_cls, weights_path, test_records):
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained weights not found: {weights_path}")

    model = model_cls(str(weights_path))

    # 1. Standard Ultralytics evaluation on held-out test set (plots, mAP50, mAP50-95)
    results = model.val(
        data=str(DATASET_DIR / "data.yaml"),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=1,
        device=DEVICE,
        conf=0.001,
        iou=IOU_THRESHOLD,
        plots=True,
        project=str(EVALUATION_DIR),
        name=model_name,
        exist_ok=True,
        verbose=True,
    )
    metrics = results.results_dict

    # 2. Operational threshold TP/FP/FN/Precision/Recall/F1 (conf=0.25, IoU=0.50)
    op = evaluate_predictions_at_conf(model, test_records, CONFIDENCE_THRESHOLD, IOU_THRESHOLD)

    # Extract per-class Ultralytics AP/P/R plus exact TP/FP/FN at conf=0.25
    per_class_rows = []
    box_metrics = results.box
    ap_class_index = list(getattr(box_metrics, "ap_class_index", []))

    for cid, cname in enumerate(CLASS_NAMES):
        if cid in ap_class_index:
            pos = ap_class_index.index(cid)
            u_p, u_r, u_ap50, u_ap = box_metrics.class_result(pos)
        else:
            u_p = u_r = u_ap50 = u_ap = 0.0

        c_counts = op["class_totals"][cid]
        c_p, c_r, c_f1 = prf_from_counts(c_counts["tp"], c_counts["fp"], c_counts["fn"])
        per_class_rows.append({
            "model": model_name,
            "class_id": cid,
            "class_name": cname,
            "val_precision": round(float(u_p), 4),
            "val_recall": round(float(u_r), 4),
            "mAP50": round(float(u_ap50), 4),
            "mAP50_95": round(float(u_ap), 4),
            "tp_conf025": c_counts["tp"],
            "fp_conf025": c_counts["fp"],
            "fn_conf025": c_counts["fn"],
            "precision_conf025": round(c_p, 4),
            "recall_conf025": round(c_r, 4),
            "f1_conf025": round(c_f1, 4),
        })

    # Overall F1 from Ultralytics P/R and from operational conf=0.25 counts
    u_prec = float(metrics.get("metrics/precision(B)", 0.0))
    u_rec = float(metrics.get("metrics/recall(B)", 0.0))
    u_f1 = (2 * u_prec * u_rec / (u_prec + u_rec)) if (u_prec + u_rec) > 0 else 0.0

    summary = {
        "model": model_name,
        "test_images": len(test_records),
        "val_precision": round(u_prec, 4),
        "val_recall": round(u_rec, 4),
        "val_f1": round(u_f1, 4),
        "mAP50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4),
        "mAP50_95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
        "conf_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
        "tp": op["tp"],
        "fp": op["fp"],
        "fn": op["fn"],
        "precision_conf025": round(op["precision"], 4),
        "recall_conf025": round(op["recall"], 4),
        "f1_conf025": round(op["f1"], 4),
        "small_gt_total": op["small_gt_total"],
        "small_gt_matched": op["small_gt_matched"],
        "small_defect_recall": round(op["small_recall"], 4),
    }

    return summary, per_class_rows, op["per_image_outcomes"]


def main():
    test_records = load_ground_truth_for_split("test")
    models = {
        "YOLO11n": (YOLO, YOLO_MODEL_DIR / "training" / "weights" / "best.pt"),
        "RT-DETR-L": (RTDETR, RTDETR_MODEL_DIR / "training" / "weights" / "best.pt"),
    }

    summaries = []
    all_per_class = []
    outcomes_by_model = {}

    for model_name, (cls, weights_path) in models.items():
        print(f"\nEvaluating {model_name} on {len(test_records)} held-out test images...")
        summary, per_class_rows, per_image_outcomes = evaluate_model(
            model_name, cls, weights_path, test_records
        )
        summaries.append(summary)
        all_per_class.extend(per_class_rows)
        outcomes_by_model[model_name] = per_image_outcomes

    comp_path = EVALUATION_DIR / "model_comparison.csv"
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    pc_path = EVALUATION_DIR / "per_class_metrics.csv"
    with open(pc_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_per_class[0].keys()))
        writer.writeheader()
        writer.writerows(all_per_class)

    save_error_analysis_examples(
        outcomes_by_model["YOLO11n"], outcomes_by_model["RT-DETR-L"]
    )

    (EVALUATION_DIR / "evaluation_summary.json").write_text(
        json.dumps({"overall": summaries, "per_class": all_per_class}, indent=2),
        encoding="utf-8",
    )

    print("\nEvaluation completed.")
    print(f"Summary saved to: {comp_path}")
    print(f"Per-class metrics saved to: {pc_path}")
    for s in summaries:
        print(s)


if __name__ == "__main__":
    main()
