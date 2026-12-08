import csv
import json
import time
from pathlib import Path

import cv2
import torch
from ultralytics import RTDETR, YOLO

from src.config import (
    CONFIDENCE_THRESHOLD,
    DATASET_DIR,
    DEVICE,
    IMAGE_SIZE,
    RTDETR_MODEL_DIR,
    RUNTIME_DIR,
    YOLO_MODEL_DIR,
)

WARMUP_IMAGES = 5
REPEAT_PASSES = 3


def benchmark_model(model_name, model_cls, weights_path, test_images):
    """Benchmark preprocessing, inference, postprocessing, end-to-end latency, throughput, and peak VRAM."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    use_cuda = torch.cuda.is_available()
    dev = DEVICE if use_cuda else "cpu"
    model = model_cls(str(weights_path))
    model_size_mb = weights_path.stat().st_size / (1024 ** 2)

    # Pre-load images in memory to isolate model pipeline from disk I/O,
    # and also measure full disk-read + predict end-to-end latency separately.
    loaded_images = [cv2.imread(str(p)) for p in test_images]

    # Warm-up passes
    for img in loaded_images[:WARMUP_IMAGES]:
        model.predict(
            source=img,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            device=dev,
            save=False,
            verbose=False,
        )
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # Pass 1: In-memory frames (excludes disk imread) with Ultralytics preprocess/inference/postprocess breakdown
    pre_ms = []
    inf_ms = []
    post_ms = []

    if use_cuda:
        torch.cuda.synchronize()
    mem_start = time.perf_counter()

    for _ in range(REPEAT_PASSES):
        for img in loaded_images:
            res = model.predict(
                source=img,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE_THRESHOLD,
                device=dev,
                save=False,
                verbose=False,
            )[0]
            pre_ms.append(res.speed.get("preprocess", 0.0))
            inf_ms.append(res.speed.get("inference", 0.0))
            post_ms.append(res.speed.get("postprocess", 0.0))

    if use_cuda:
        torch.cuda.synchronize()
    mem_total_sec = time.perf_counter() - mem_start
    peak_gpu_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0
    )

    total_frames = len(loaded_images) * REPEAT_PASSES
    avg_pre = sum(pre_ms) / len(pre_ms)
    avg_inf = sum(inf_ms) / len(inf_ms)
    avg_post = sum(post_ms) / len(post_ms)
    avg_e2e_no_io_ms = (mem_total_sec / total_frames) * 1000.0
    throughput_no_io = total_frames / mem_total_sec

    # Pass 2: Full end-to-end including disk image loading
    if use_cuda:
        torch.cuda.synchronize()
    io_start = time.perf_counter()
    for p in test_images:
        model.predict(
            source=str(p),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            device=dev,
            save=False,
            verbose=False,
        )
    if use_cuda:
        torch.cuda.synchronize()
    io_total_sec = time.perf_counter() - io_start
    avg_e2e_with_io_ms = (io_total_sec / len(test_images)) * 1000.0
    throughput_with_io = len(test_images) / io_total_sec

    return {
        "model": model_name,
        "hardware": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "image_size": IMAGE_SIZE,
        "test_images": len(test_images),
        "warmup_images": WARMUP_IMAGES,
        "repeat_passes": REPEAT_PASSES,
        "gpu_synchronized": use_cuda,
        "model_file_size_mb": round(model_size_mb, 2),
        "peak_inference_gpu_mb": round(peak_gpu_mb, 2),
        "preprocess_ms": round(avg_pre, 3),
        "inference_ms": round(avg_inf, 3),
        "postprocess_ms": round(avg_post, 3),
        "avg_latency_excl_disk_io_ms": round(avg_e2e_no_io_ms, 3),
        "throughput_excl_disk_io_fps": round(throughput_no_io, 2),
        "avg_latency_incl_disk_io_ms": round(avg_e2e_with_io_ms, 3),
        "throughput_incl_disk_io_fps": round(throughput_with_io, 2),
    }


def main():
    test_images = sorted((DATASET_DIR / "images" / "test").glob("*.jpg"))
    if not test_images:
        raise FileNotFoundError("No test images found. Run python -m src.pre_process first.")

    models = {
        "YOLO11n": (YOLO, YOLO_MODEL_DIR / "training" / "weights" / "best.pt"),
        "RT-DETR-L": (RTDETR, RTDETR_MODEL_DIR / "training" / "weights" / "best.pt"),
    }

    rows = []
    for name, (cls, weights) in models.items():
        print(f"Benchmarking {name}...")
        rows.append(benchmark_model(name, cls, weights, test_images))

    csv_path = RUNTIME_DIR / "runtime_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = RUNTIME_DIR / "runtime_comparison.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\nRuntime benchmarking completed.")
    print(f"Saved to: {csv_path}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
