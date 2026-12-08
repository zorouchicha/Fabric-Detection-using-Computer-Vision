# Fabric Defect Detection: YOLO11n vs RT-DETR-L

This repository compares two object detection models, YOLO11n and RT-DETR-L, on a 6-class fabric defect dataset. Everything was built and tested on a Windows 11 laptop with an RTX 3050 (4 GB VRAM) within an 8-hour assignment budget.

git clone https://github.com/zorouchicha/Fabric-Detection-using-Computer-Vision.git
cd Fabric-Detection-using-Computer-Vision/Fabric_Defect_Comparison

# Dataset

- Source: [Mendeley Data — Fabric Defect Detection](https://data.mendeley.com/datasets/y62b4pfyz2/1)
- DOI: `10.17632/y62b4pfyz2.1`
- License: CC BY 4.0 (`https://creativecommons.org/licenses/by/4.0/`)
- Classes (6): `Broken_button`, `Button_hike`, `Color_defect`, `Foreign_yarn`, `Hole`, `Sewing_error`

The preprocessing script removes empty images, explicit `_augmented_` copies, shared source-stem duplicates, and perceptual near-duplicates (`pHash <= 6`), then selects 300 unique images and splits them 70/15/15 into train (210), val (45), and test (45). See `Fabric_Defect_Comparison/data/fabric_360/dataset_summary.txt` and `SOURCE_AND_LICENSE.md` for full details.

# Folder layout

- `requirements.txt` - Python dependencies
- `Fabric_Defect_Comparison/src/` - preprocessing, training, evaluation, benchmarking, inference, and experiment scripts
- `Fabric_Defect_Comparison/data/` - raw Mendeley files and prepared `fabric_360/` dataset
- `Fabric_Defect_Comparison/models/` - saved training configs, logs, plots, and `best.pt` checkpoints
- `Fabric_Defect_Comparison/outputs/` - evaluation metrics, runtime benchmarks, predictions, and experiment CSVs
- `Fabric_Defect_Comparison/REPORT.md` - technical comparison report and final recommendation
- `Fabric_Defect_Comparison/SECTION_4_COMPARISON.md` - Section 4 comparison table
- `Fabric_Defect_Comparison/SUBMISSION_CHECKLIST.md` - checklist verification
- `Fabric_Defect_Comparison/presentation.html` - browser slide deck

# Setup

Tested with Python 3.12.10, PyTorch 2.5.1+cu121, and Ultralytics 8.3.203 on an NVIDIA RTX 3050 Laptop GPU (4 GB).

Run commands from inside `Fabric_Defect_Comparison/`:

```powershell
cd Fabric_Defect_Comparison
..\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt
```

# Running the pipeline

1. Prepare and split the dataset:

```powershell
..\.venv\Scripts\python.exe -m src.pre_process
```

2. Train both models:

```powershell
..\.venv\Scripts\python.exe -m src.train --model yolo
..\.venv\Scripts\python.exe -m src.train --model rtdetr
```

3. Evaluate on the held-out test set:

```powershell
..\.venv\Scripts\python.exe -m src.evaluate
```

4. Run the latency and GPU memory benchmark:

```powershell
..\.venv\Scripts\python.exe -m src.benchmark
```

5. Run the confidence threshold and brightness experiments:

```powershell
..\.venv\Scripts\python.exe -m src.experiments
```

6. Run inference on an image or folder:

```powershell
..\.venv\Scripts\python.exe -m src.infer_yolo --input sample_images --conf 0.25
..\.venv\Scripts\python.exe -m src.infer_rtdetr --input sample_images --conf 0.25
```

Visualized images and YOLO `.txt` labels are written to `outputs/predictions/<model>_conf_<conf>/`. Per-detection bounding boxes and per-image timing summaries are saved to `outputs/predictions/<model>_detections.csv` and `outputs/predictions/<model>_inference_summary.csv`.
