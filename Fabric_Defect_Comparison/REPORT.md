# Fabric Defect Detection: YOLO11n vs RT-DETR-L

Author: Candidate Submission  
Date: December 8, 2026  
System: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), Windows 11, Python 3.12.10, PyTorch 2.5.1+cu121, Ultralytics 8.3.203

---

## 1. Summary

For this task, **YOLO11n** is the practical choice for an industrial inspection line. Under nearly identical training wall-clock time on a 4 GB laptop GPU (~4.1 minutes for 25 epochs of YOLO11n vs ~4.4 minutes for 5 epochs of RT-DETR-L), YOLO11n reached **0.4659 mAP@50** (`0.5745` precision and `0.4219` recall at `conf=0.25`) and ran at **33.38 FPS** (excluding disk read) using **51.82 MB** of inference VRAM and a **5.19 MB** checkpoint. RT-DETR-L (32.0M parameters) did not converge in 5 epochs on 210 training images (`0.0009 mAP@50`, zero boxes above `0.25`) and ran about 5x slower (**6.74 FPS**, **200.65 MB** inference VRAM, **63.09 MB** checkpoint).

---

## 2. Dataset Preparation

I used the public fabric defect dataset from [Mendeley Data](https://data.mendeley.com/datasets/y62b4pfyz2/1) (DOI `10.17632/y62b4pfyz2.1`, exported from Roboflow under CC BY 4.0).

Inspecting the raw COCO files (`2,468` entries, all `640x640`) showed two issues that needed cleanup before training:
1. The raw category list includes `Whole-45qW`, which is just Roboflow's root supercategory and has 0 bounding boxes. I dropped it so the models train only on the 6 real defect classes (`Broken_button`, `Button_hike`, `Color_defect`, `Foreign_yarn`, `Hole`, `Sewing_error`).
2. Many filenames share the same original photo stem (with `_augmented_` suffixes or multiple `.rf.<hash>` exports across raw splits). Leaving them in would leak near-identical scenes between train and test.

In `src/pre_process.py`, I skipped the `25` empty images, excluded `725` `_augmented_` files, deduplicated `1,004` shared source-stem variants, and removed `4` perceptual near-duplicates (`pHash` Hamming distance <= 6). From the remaining `710` unique scenes, the script selected `300` images (`356` total boxes) while prioritizing the rarest class (`Foreign_yarn`, which only had 36 unique scenes total) and split them 70/15/15 stratified by dominant class (`seed=42`):
- **Train:** 210 images, 237 boxes
- **Val:** 45 images, 55 boxes
- **Test (held-out):** 45 images, 64 boxes

Split lists and source/license records are saved in `data/fabric_360/splits/`, `data/fabric_360/dataset_summary.txt`, and `data/fabric_360/SOURCE_AND_LICENSE.md`.

---

## 3. Architecture & Training Differences

**YOLO11n** is a compact anchor-free single-stage CNN (~2.58M parameters, 6.3 GFLOPs). It uses `C3k2` blocks, `SPPF`, and a `C2PSA` spatial attention block with a multi-scale FPN/PAN neck and Distribution Focal Loss (DFL), followed by NMS at inference time. Because convolutions carry strong local spatial bias, it adapts quickly on small datasets.

**RT-DETR-L** is a hybrid CNN-Transformer detector (~32.0M parameters, 105.4 GFLOPs). It pairs an `HGNetv2` backbone with an `AIFI` transformer encoder over high-level features, a `RepC3` cross-scale fusion neck, and a transformer decoder that predicts a fixed set of queries trained via bipartite Hungarian matching (removing the need for NMS). In practice, transformer queries and Hungarian matching take more epochs and data to calibrate confidence scores.

Both models were trained from official COCO weights at `416x416` with `AdamW`, `amp=True`, and `seed=42`. Two practical adjustments were necessary for RT-DETR-L on a 4 GB GPU within the 8-hour limit:
- **Epochs & batch size:** YOLO11n trained for `25` epochs at `batch=8` (`248.08 s`, `550.12 MB` peak VRAM). RT-DETR-L used `batch=4` (`2,331.16 MB` peak VRAM) and ran for `5` epochs (`266.48 s`), matching the wall-clock training budget (~4.1 min vs ~4.4 min).
- **Learning rate:** YOLO's default `lr0=0.01` caused `NaN` validation losses on RT-DETR, so I set `lr0=0.0001` (with `warmup_epochs=1.0` so 4 epochs run after warmup) and `lr0=0.001` for YOLO11n.

---

## 4. Held-Out Test Comparison (`45` images, `64` GT boxes)

Overall evaluation used `model.val(split="test", imgsz=416, iou=0.50)`. Operational TP/FP/FN counts were computed at `conf=0.25` using greedy 1-to-1 same-class matching sorted by confidence (`IoU >= 0.50`). Runtime was measured over 3 passes across the 45 test images after 5 warm-up frames using `torch.cuda.synchronize()`.

| Metric | YOLO11n | RT-DETR-L | Measurement Notes |
|---|---|---|---|
| Precision | 0.4621 (0.5745 @0.25) | 0.0004 (0.0000 @0.25) | `model.val` at conf=0.001; parentheses show @0.25 matching |
| Recall | 0.4985 (0.4219 @0.25) | 0.1772 (0.0000 @0.25) | `model.val` at conf=0.001; parentheses show @0.25 matching |
| F1-score | 0.4796 (0.4865 @0.25) | 0.0009 (0.0000 @0.25) | `2 * P * R / (P + R)` |
| mAP@50 | 0.4659 | 0.0009 | Ultralytics test evaluation |
| mAP@50-95 | 0.2163 | 0.0004 | Ultralytics test evaluation |
| TP / FP / FN | 27 / 20 / 37 | 0 / 0 / 64 | Greedy 1-to-1 matching at `conf=0.25`, `IoU>=0.50` |
| Training duration | 248.08 s (25 epochs) | 266.48 s (5 epochs) | GPU-synced wall-clock time |
| Model file size | 5.19 MB | 63.09 MB | Stripped `best.pt` on disk |
| Peak GPU memory | 51.82 MB (inf) / 550.12 MB (train) | 200.65 MB (inf) / 2,331.16 MB (train) | `torch.cuda.max_memory_allocated()` |
| Avg inference latency | 29.96 ms (excl. I/O) / 44.04 ms (incl. I/O) | 148.28 ms (excl. I/O) / 161.91 ms (incl. I/O) | Pre/Inf/Post: `2.17/23.67/3.71 ms` (YOLO) vs `4.19/139.91/3.42 ms` (RT-DETR) |
| Throughput | 33.38 FPS (excl. I/O) / 22.71 FPS (incl. I/O) | 6.74 FPS (excl. I/O) / 6.18 FPS (incl. I/O) | `batch=1`, `imgsz=416` |
| Small defects (<2% area) | 9 / 37 matched (24.32% recall) | 0 / 37 matched (0.00%) | Good on buttons, poor on thin stitches/yarns |

Per-class breakdown (`outputs/evaluation/per_class_metrics.csv`):
- **YOLO11n mAP@50:** `Broken_button` 0.9950 (`10/0/0`), `Button_hike` 0.6952 (`7/2/2`), `Hole` 0.4028 (`3/6/10`), `Color_defect` 0.3229 (`6/10/13`), `Foreign_yarn` 0.2795 (`1/1/5`), `Sewing_error` 0.0997 (`0/1/7`).
- **RT-DETR-L mAP@50:** `Broken_button` 0.0046, `Color_defect` 0.0008, all other classes 0.0000 (0 predictions >= 0.25).

---

## 5. Experiments & Error Analysis

### Confidence Threshold Study (`0.25`, `0.50`, `0.75` on 45 test images)

| Model | Threshold | Detections | TP / FP / FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| YOLO11n | 0.25 | 47 | 27 / 20 / 37 | 0.5745 | 0.4219 | 0.4865 |
| YOLO11n | 0.50 | 23 | 19 / 4 / 45 | 0.8261 | 0.2969 | 0.4368 |
| YOLO11n | 0.75 | 9 | 8 / 1 / 56 | 0.8889 | 0.1250 | 0.2192 |
| RT-DETR-L | 0.25 / 0.50 / 0.75 | 0 | 0 / 0 / 64 | 0.0000 | 0.0000 | 0.0000 |

Moving YOLO11n from `0.25` to `0.50` removes 80% of false positives (`20 -> 4`, raising precision from 57.5% to 82.6%), though it misses 8 true defects. At `0.75`, recall drops to 12.5%, which is too strict for quality screening.

### Brightness Study (`12` test images at `conf=0.25`, never used in training)

- **YOLO11n:** Dark (`0.7x`) and Normal (`1.0x`) both scored `TP=8, FP=4, FN=11` (`P=0.6667, R=0.4211, F1=0.5161`). Bright (`1.3x`) dropped slightly to `TP=7, FP=5, FN=12` (`P=0.5833, R=0.3684, F1=0.4516`) because high gain washes out faint surface contrast.
- **RT-DETR-L:** `0` detections across all three brightness levels.

### Qualitative Examples (`outputs/evaluation/error_analysis/`)

1. **Correct detection (`correct_detection_test_0002.jpg`):** YOLO11n detects `Broken_button` cleanly (`conf=0.84`, `TP=1, FP=0, FN=0`); RT-DETR-L outputs nothing above `0.25`.
2. **False positive (`false_positive_test_0004.jpg`):** On a fabric swatch with 7 small `Color_defect` labels, YOLO11n hits one (`conf=0.68`) but also fires two overlapping boxes on the same region: a `Hole` box (`conf=0.32`) and a second `Color_defect` box (`conf=0.30`). Because standard NMS runs per class, the `Hole` prediction is not suppressed by the higher-scoring `Color_defect` box.
3. **Missed defect (`missed_defect_test_0000.jpg`):** A thin `Foreign_yarn` strand blends into the background weave texture when resized to `416x416`, causing a false negative for both models.
4. **Small defect (`small_defect_test_0001.jpg`):** A small `Sewing_error` (`< 2%` of image area) loses fine thread texture at `416x416` and is missed by both models.

---

## 6. Limitations

- **Measured:** On 300 images and a ~4.5-minute GPU training budget, 5 epochs is far too short for RT-DETR-L to converge, whereas YOLO11n already reaches useful recall on larger, high-contrast defects (`Broken_button`, `Button_hike`).
- **Measured:** Thin defects (`Sewing_error`, `Foreign_yarn`) suffer from limited training examples (`25`–`37` images) and `416x416` downsampling.
- **Untested assumption:** Given `50–100+` epochs and a larger dataset (`1,000+` images) on higher-VRAM hardware, RT-DETR-L would likely perform much better, though its higher inference latency (~5x slower here) would remain.
- **Lab vs factory:** The brightness test only checks uniform pixel scaling (`0.7x`/`1.3x`), not directional glare, motion blur, or varying camera distances.

---

## 7. Recommendation

I recommend **YOLO11n** for the factory inspection setup:
- **Throughput & footprint:** At `33.38 FPS` (`29.96 ms/img` excl. I/O) and `51.82 MB` VRAM with a `5.19 MB` model file, it easily meets real-time conveyor rates on modest edge hardware, while RT-DETR-L (`6.74 FPS`) does not.
- **Threshold setting:** Start at `conf=0.25–0.35` if an operator reviews flagged defects, or `conf=0.50` (`82.6%` precision) for automated rejection with fewer false alarms.
- **Before production rollout:** Move inference resolution from `416x416` to `640x640` (or crop tiles) to recover thin `Sewing_error` and `Foreign_yarn` details, collect more samples of those two classes, and control overhead lighting to prevent `1.3x`-style overexposure.
