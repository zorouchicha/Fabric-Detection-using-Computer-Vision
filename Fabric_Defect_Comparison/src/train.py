import argparse
import json
import platform
import shutil
import time

import torch
import ultralytics
from ultralytics import RTDETR, YOLO

from src.config import (
    DATASET_DIR,
    DEVICE,
    IMAGE_SIZE,
    PATIENCE,
    RTDETR_BATCH,
    RTDETR_EPOCHS,
    RTDETR_LR0,
    RTDETR_MODEL_DIR,
    RTDETR_WEIGHTS,
    SEED,
    WORKERS,
    YOLO_BATCH,
    YOLO_EPOCHS,
    YOLO_LR0,
    YOLO_MODEL_DIR,
    YOLO_WEIGHTS,
)


def train_model(model_name):
    """Train YOLO11n or RT-DETR-L with reproducible settings and log training metadata."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Check your PyTorch installation and NVIDIA driver."
        )

    if model_name == "yolo":
        weights = YOLO_WEIGHTS
        epochs = YOLO_EPOCHS
        batch = YOLO_BATCH
        lr0 = YOLO_LR0
        project_dir = YOLO_MODEL_DIR
        model = YOLO(weights)
        display_name = "YOLO11n"
    elif model_name == "rtdetr":
        weights = RTDETR_WEIGHTS
        epochs = RTDETR_EPOCHS
        batch = RTDETR_BATCH
        lr0 = RTDETR_LR0
        project_dir = RTDETR_MODEL_DIR
        model = RTDETR(weights)
        display_name = "RT-DETR-L"
    else:
        raise ValueError("Model must be 'yolo' or 'rtdetr'.")

    data_yaml = DATASET_DIR / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            "Dataset configuration not found. Run python -m src.pre_process first."
        )

    run_dir = project_dir / "training"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    print(f"Training model: {display_name} ({weights})")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Epochs: {epochs}, Batch size: {batch}, Image size: {IMAGE_SIZE}, lr0: {lr0}")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    warmup = 1.0 if epochs <= 10 else 3.0

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=IMAGE_SIZE,
        batch=batch,
        device=DEVICE,
        workers=WORKERS,
        project=str(project_dir),
        name="training",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=lr0,
        warmup_epochs=warmup,
        patience=PATIENCE,
        seed=SEED,
        deterministic=True,
        amp=True,
        plots=True,
        save=True,
        verbose=True,
    )

    torch.cuda.synchronize()
    duration_seconds = time.perf_counter() - start_time
    peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Best weights not found at {best_weights}")

    metadata = {
        "model": display_name,
        "pretrained_weights": weights,
        "epochs_configured": epochs,
        "batch_size": batch,
        "image_size": IMAGE_SIZE,
        "optimizer": "AdamW",
        "lr0": lr0,
        "patience": PATIENCE,
        "seed": SEED,
        "amp": True,
        "training_duration_seconds": round(duration_seconds, 2),
        "peak_train_gpu_memory_mb": round(peak_gpu_mb, 2),
        "best_checkpoint_size_mb": round(best_weights.stat().st_size / (1024 ** 2), 2),
        "hardware": torch.cuda.get_device_name(0),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
    }

    meta_path = run_dir / "training_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nTraining completed.")
    print(f"Duration: {duration_seconds:.2f}s | Best model: {best_weights}")
    print(f"Metadata saved to: {meta_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["yolo", "rtdetr", "all"],
        default="all",
        help="Model to train: 'yolo', 'rtdetr', or 'all' (default).",
    )
    args = parser.parse_args()
    if args.model == "all":
        train_model("yolo")
        train_model("rtdetr")
    else:
        train_model(args.model)


if __name__ == "__main__":
    main()
