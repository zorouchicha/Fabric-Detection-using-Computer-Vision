import argparse
import csv
import time
from pathlib import Path

import cv2
import torch
from ultralytics import RTDETR, YOLO

from src.config import (
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    DEVICE,
    IMAGE_SIZE,
    PREDICTION_DIR,
    RTDETR_MODEL_DIR,
    YOLO_MODEL_DIR,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def get_weights_and_cls(model_name):
    if model_name == "yolo":
        return YOLO, YOLO_MODEL_DIR / "training" / "weights" / "best.pt"
    if model_name == "rtdetr":
        return RTDETR, RTDETR_MODEL_DIR / "training" / "weights" / "best.pt"
    raise ValueError("Model must be 'yolo' or 'rtdetr'.")


def collect_images(input_path):
    """Collect one image or all supported images from an input folder."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file():
        return [path]
    images = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {path}")
    return images


def run_inference(model_name, input_path, conf=CONFIDENCE_THRESHOLD):
    """Run inference on an image or folder, saving visuals, YOLO txt labels, and CSV outputs."""
    if not 0.0 <= conf <= 1.0:
        raise ValueError("Confidence must be between 0.0 and 1.0.")

    model_cls, weights_path = get_weights_and_cls(model_name)
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    images = collect_images(input_path)
    use_cuda = torch.cuda.is_available()
    dev = DEVICE if use_cuda else "cpu"
    model = model_cls(str(weights_path))

    out_dir = PREDICTION_DIR / f"{model_name}_conf_{conf}"
    labels_dir = out_dir / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    detection_rows = []
    total_time = 0.0
    total_detections = 0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Unable to read image: {img_path}")
        h, w = img.shape[:2]

        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        res = model.predict(
            source=str(img_path),
            imgsz=IMAGE_SIZE,
            conf=conf,
            device=dev,
            save=False,
            verbose=False,
        )[0]

        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        total_time += elapsed

        plotted = res.plot()
        cv2.imwrite(str(out_dir / img_path.name), plotted)

        yolo_lines = []
        n_boxes = 0
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_arr = res.boxes.xyxy.cpu().numpy()
            xywhn_arr = res.boxes.xywhn.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            n_boxes = len(clss)

            for box_xyxy, box_xywhn, score, cid in zip(xyxy_arr, xywhn_arr, confs, clss):
                cname = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)
                x1, y1, x2, y2 = [round(float(v), 2) for v in box_xyxy]
                xc, yc, bw, bh = [round(float(v), 6) for v in box_xywhn]
                yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                detection_rows.append({
                    "model": model_name,
                    "image": img_path.name,
                    "image_width": w,
                    "image_height": h,
                    "class_id": int(cid),
                    "class_name": cname,
                    "confidence": round(float(score), 4),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "xc": xc,
                    "yc": yc,
                    "w": bw,
                    "h": bh,
                })

        (labels_dir / f"{img_path.stem}.txt").write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
            encoding="utf-8",
        )

        total_detections += n_boxes
        summary_rows.append({
            "model": model_name,
            "image": img_path.name,
            "detections": n_boxes,
            "inference_time_seconds": round(elapsed, 6),
            "confidence_threshold": conf,
        })

    avg_time = total_time / len(images)
    summary_rows.append({
        "model": model_name,
        "image": "TOTAL",
        "detections": total_detections,
        "inference_time_seconds": round(total_time, 6),
        "confidence_threshold": conf,
    })
    summary_rows.append({
        "model": model_name,
        "image": "AVERAGE_PER_IMAGE",
        "detections": "",
        "inference_time_seconds": round(avg_time, 6),
        "confidence_threshold": conf,
    })

    summary_csv = PREDICTION_DIR / f"{model_name}_inference_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    det_csv = PREDICTION_DIR / f"{model_name}_detections.csv"
    det_fields = [
        "model", "image", "image_width", "image_height", "class_id", "class_name",
        "confidence", "x1", "y1", "x2", "y2", "xc", "yc", "w", "h",
    ]
    with open(det_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=det_fields)
        writer.writeheader()
        writer.writerows(detection_rows)

    print(f"\n[{model_name.upper()}] Inference completed on {len(images)} image(s) at conf={conf}.")
    print(f"Total detections: {total_detections} | Avg latency: {avg_time*1000:.2f} ms/img")
    print(f"Visuals & YOLO labels: {out_dir}")
    print(f"Structured detections CSV: {det_csv}")
    print(f"Summary CSV: {summary_csv}")


def main():
    parser = argparse.ArgumentParser(description="Run fabric defect inference.")
    parser.add_argument("--model", choices=["yolo", "rtdetr"], required=True)
    parser.add_argument("--input", required=True, help="Path to an image or folder of images.")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD)
    args = parser.parse_args()
    run_inference(args.model, args.input, args.conf)


if __name__ == "__main__":
    main()
