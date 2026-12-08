import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imagehash
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    DATASET_DIR,
    PHASH_MAX_DISTANCE,
    RAW_DIR,
    SAMPLE_IMAGES_DIR,
    SEED,
    TARGET_IMAGES,
)

DATASET_SOURCE_URL = "https://data.mendeley.com/datasets/y62b4pfyz2/1"
DATASET_DOI = "10.17632/y62b4pfyz2.1"
DATASET_LICENSE = "CC BY 4.0"
DATASET_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"


def normalize_name(name):
    """Normalize category names for matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def extract_base_stem(file_name):
    """Extract the original image stem before Roboflow augmentation/hash suffixes."""
    return re.sub(
        r"(_augmented_\d+)?(_jpg|_jpeg|_png|_bmp|_webp)?\.rf\..*$",
        "",
        Path(file_name).name,
        flags=re.IGNORECASE,
    )


def get_category_mapping(categories):
    """Map COCO category IDs to our 6 defect class indices, ignoring empty supercategories."""
    expected = {
        normalize_name(name): index
        for index, name in enumerate(CLASS_NAMES)
    }

    mapping = {}
    ignored_categories = []

    for category in categories:
        category_id = category["id"]
        category_name = category["name"]
        normalized = normalize_name(category_name)

        if normalized in expected:
            mapping[category_id] = expected[normalized]
        elif normalized == "whole45qw":
            ignored_categories.append((category_id, category_name))
        else:
            raise ValueError(f"Unknown category in COCO file: {category_name}")

    if len(mapping) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} defect categories, found {len(mapping)}."
        )

    return mapping, ignored_categories


def build_image_index():
    """Index all image files under RAW_DIR by filename."""
    image_index = defaultdict(list)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for path in RAW_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            image_index[path.name].append(path)

    return image_index


def find_image_path(file_name, json_path, image_index):
    """Locate the image file corresponding to a COCO file_name entry."""
    file_path = Path(file_name)
    possible_paths = [
        json_path.parent / file_path,
        RAW_DIR / file_path,
    ]

    for path in possible_paths:
        if path.is_file():
            return path

    matches = image_index.get(file_path.name, [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous image filename: {file_name}")

    return None


def image_hash(path):
    """Return an MD5 hash of the file contents."""
    hasher = hashlib.md5()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_coco_file(json_path, image_index, stats):
    """Read and validate images and bounding boxes from a single COCO JSON file."""
    with open(json_path, "r", encoding="utf-8") as file:
        coco = json.load(file)

    category_mapping, ignored_categories = get_category_mapping(coco["categories"])
    ignored_ids = {cid for cid, _ in ignored_categories}

    annotations_by_image = defaultdict(list)

    for annotation in coco.get("annotations", []):
        if annotation.get("iscrowd", 0):
            continue

        category_id = annotation.get("category_id")
        if category_id in ignored_ids:
            stats["ignored_supercategory_annotations"] += 1
            continue
        if category_id not in category_mapping:
            stats["invalid_category_annotations"] += 1
            continue

        bbox = annotation.get("bbox")
        if not bbox or len(bbox) != 4:
            stats["invalid_bbox_annotations"] += 1
            continue

        annotations_by_image[annotation["image_id"]].append(
            (category_mapping[category_id], bbox)
        )

    records = []

    for image_info in coco.get("images", []):
        stats["total_coco_images"] += 1
        image_id = image_info["id"]
        file_name = image_info["file_name"]

        image_path = find_image_path(file_name, json_path, image_index)
        if image_path is None:
            stats["missing_image_files"] += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            stats["corrupted_images"] += 1
            continue

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            stats["corrupted_images"] += 1
            continue

        stats["dimensions"][(width, height)] += 1

        yolo_boxes = []
        for class_id, bbox in annotations_by_image[image_id]:
            x, y, box_width, box_height = map(float, bbox)
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(width), x + box_width)
            y2 = min(float(height), y + box_height)

            clipped_w = x2 - x1
            clipped_h = y2 - y1

            if clipped_w <= 1.0 or clipped_h <= 1.0:
                stats["invalid_bbox_annotations"] += 1
                continue

            cx = (x1 + x2) / 2.0 / width
            cy = (y1 + y2) / 2.0 / height
            nw = clipped_w / width
            nh = clipped_h / height

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
                stats["invalid_bbox_annotations"] += 1
                continue

            yolo_boxes.append((class_id, cx, cy, nw, nh))
            stats["valid_boxes_before_dedup"][class_id] += 1

        if not yolo_boxes:
            stats["images_without_objects"] += 1
            continue

        is_augmented = "_augmented_" in file_name.lower()
        if is_augmented:
            stats["augmented_images_skipped"] += 1
            continue

        base_stem = extract_base_stem(file_name)
        records.append({
            "path": image_path,
            "raw_split": json_path.parent.name,
            "raw_filename": file_name,
            "base_stem": base_stem,
            "width": width,
            "height": height,
            "boxes": yolo_boxes,
            "classes": set(box[0] for box in yolo_boxes),
            "dominant_class": Counter(box[0] for box in yolo_boxes).most_common(1)[0][0],
        })

    return records


def deduplicate_records(records, stats):
    """Remove exact MD5 duplicates, shared Roboflow source stems, and perceptual near-duplicates."""
    seen_md5 = set()
    seen_stems = set()
    accepted_phashes = []
    unique_records = []

    for record in tqdm(records, desc="Deduplicating images"):
        md5 = image_hash(record["path"])
        if md5 in seen_md5:
            stats["exact_duplicates_removed"] += 1
            continue

        if record["base_stem"] in seen_stems:
            stats["source_stem_duplicates_removed"] += 1
            continue

        with Image.open(record["path"]) as img:
            phash = imagehash.phash(img)

        if any((phash - prev_hash) <= PHASH_MAX_DISTANCE for prev_hash in accepted_phashes):
            stats["near_duplicates_removed"] += 1
            continue

        seen_md5.add(md5)
        seen_stems.add(record["base_stem"])
        accepted_phashes.append(phash)
        record["md5"] = md5
        record["phash"] = str(phash)
        unique_records.append(record)

    return unique_records


def select_images(records):
    """Select up to TARGET_IMAGES while balancing under-represented defect classes."""
    random.seed(SEED)
    selected = []
    remaining = records.copy()
    class_counts = Counter()

    while remaining and len(selected) < TARGET_IMAGES:
        best_record = None
        best_score = None

        for record in remaining:
            score = sum(1.0 / (1 + class_counts[cid]) for cid in record["classes"])
            if best_score is None or score > best_score:
                best_score = score
                best_record = record

        selected.append(best_record)
        remaining.remove(best_record)
        for cid in best_record["classes"]:
            class_counts[cid] += 1

    return selected


def split_dataset(records):
    """Create reproducible stratified 70/15/15 train, val, and test splits."""
    labels = [record["dominant_class"] for record in records]
    indices = list(range(len(records)))
    counts = Counter(labels)
    stratify_labels = labels if counts and min(counts.values()) >= 2 else None

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=stratify_labels,
    )

    temp_labels = [labels[i] for i in temp_idx]
    temp_counts = Counter(temp_labels)
    temp_stratify = temp_labels if temp_counts and min(temp_counts.values()) >= 2 else None

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_stratify,
    )

    splits = {
        "train": [records[i] for i in train_idx],
        "val": [records[i] for i in val_idx],
        "test": [records[i] for i in test_idx],
    }

    # Verify zero base-stem or MD5 leakage across splits
    split_stems = {
        name: {r["base_stem"] for r in recs} for name, recs in splits.items()
    }
    assert split_stems["train"].isdisjoint(split_stems["val"])
    assert split_stems["train"].isdisjoint(split_stems["test"])
    assert split_stems["val"].isdisjoint(split_stems["test"])

    return splits


def save_split(split_name, records):
    """Save split images, YOLO label files, and split path list."""
    image_folder = DATASET_DIR / "images" / split_name
    label_folder = DATASET_DIR / "labels" / split_name
    splits_folder = DATASET_DIR / "splits"

    image_folder.mkdir(parents=True, exist_ok=True)
    label_folder.mkdir(parents=True, exist_ok=True)
    splits_folder.mkdir(parents=True, exist_ok=True)

    list_lines = []
    manifest_rows = []

    for index, record in enumerate(tqdm(records, desc=f"Saving {split_name}")):
        image_name = f"{split_name}_{index:04d}.jpg"
        image_dest = image_folder / image_name
        label_dest = label_folder / f"{Path(image_name).stem}.txt"

        image = cv2.imread(str(record["path"]))
        if image is None:
            raise ValueError(f"Image became unreadable: {record['path']}")

        cv2.imwrite(str(image_dest), image)

        with open(label_dest, "w", encoding="utf-8") as file:
            for class_id, cx, cy, bw, bh in record["boxes"]:
                file.write(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        list_lines.append(f"images/{split_name}/{image_name}")
        manifest_rows.append({
            "split": split_name,
            "image_name": image_name,
            "raw_split": record["raw_split"],
            "raw_filename": record["raw_filename"],
            "base_stem": record["base_stem"],
            "width": record["width"],
            "height": record["height"],
            "num_boxes": len(record["boxes"]),
            "dominant_class": CLASS_NAMES[record["dominant_class"]],
            "classes": ";".join(CLASS_NAMES[c] for c in sorted(record["classes"])),
            "md5": record["md5"],
            "phash": record["phash"],
        })

    (splits_folder / f"{split_name}.txt").write_text(
        "\n".join(list_lines) + "\n", encoding="utf-8"
    )
    return manifest_rows


def populate_sample_images(test_records):
    """Copy (never move) one representative test image per defect class into sample_images."""
    if SAMPLE_IMAGES_DIR.exists():
        shutil.rmtree(SAMPLE_IMAGES_DIR)
    SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    selected_indices = []
    seen_classes = set()

    for index, record in enumerate(test_records):
        dom = record["dominant_class"]
        if dom not in seen_classes:
            selected_indices.append(index)
            seen_classes.add(dom)

    for index in range(len(test_records)):
        if len(selected_indices) >= 10:
            break
        if index not in selected_indices:
            selected_indices.append(index)

    for index in sorted(selected_indices):
        image_name = f"test_{index:04d}.jpg"
        src_img = DATASET_DIR / "images" / "test" / image_name
        shutil.copy2(src_img, SAMPLE_IMAGES_DIR / image_name)


def write_data_yaml():
    """Write Ultralytics dataset configuration YAML."""
    data = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    with open(DATASET_DIR / "data.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)


def write_source_and_license():
    """Document dataset source, citation, and license terms."""
    content = f"""# Dataset Source and License Record

- **Dataset**: Fabric Defect Detection Dataset (Roboflow export hosted on Mendeley Data)
- **Source URL**: {DATASET_SOURCE_URL}
- **DOI**: {DATASET_DOI}
- **License**: [{DATASET_LICENSE}]({DATASET_LICENSE_URL})
- **Usage Terms**: Creative Commons Attribution 4.0 International — free to share and adapt with attribution.
- **Categories Used (6 defect classes)**: {", ".join(CLASS_NAMES)}
- **Excluded Category**: `Whole-45qW` (Roboflow root supercategory artifact with 0 bounding-box annotations).
- **Leakage Prevention**: Explicit `_augmented_` files were excluded and remaining records were deduplicated by MD5 hash, Roboflow source base stem, and perceptual hash (pHash distance <= {PHASH_MAX_DISTANCE}) prior to splitting so no near-duplicate variants cross `train`, `val`, or `test`.
"""
    (DATASET_DIR / "SOURCE_AND_LICENSE.md").write_text(content, encoding="utf-8")


def write_summary(splits, stats, all_unique_count):
    """Write comprehensive Stage 1 & Stage 2 dataset and annotation quality summary."""
    total_selected = sum(len(v) for v in splits.values())
    total_boxes = sum(len(r["boxes"]) for recs in splits.values() for r in recs)

    lines = [
        "FABRIC DEFECT DATASET & ANNOTATION QUALITY SUMMARY",
        "==================================================",
        f"Source URL: {DATASET_SOURCE_URL}",
        f"DOI: {DATASET_DOI}",
        f"License: {DATASET_LICENSE} ({DATASET_LICENSE_URL})",
        "",
        "1. RAW DATASET INSPECTION & CLEANING",
        f"  Total COCO image entries scanned: {stats['total_coco_images']}",
        f"  Missing image files: {stats['missing_image_files']}",
        f"  Corrupted/unreadable images: {stats['corrupted_images']}",
        f"  Images with no defect boxes: {stats['images_without_objects']}",
        f"  Explicit '_augmented_' images skipped: {stats['augmented_images_skipped']}",
        f"  Invalid/clipped zero-area bbox annotations skipped: {stats['invalid_bbox_annotations']}",
        f"  Exact MD5 duplicates removed: {stats['exact_duplicates_removed']}",
        f"  Shared source-stem variants removed: {stats['source_stem_duplicates_removed']}",
        f"  Perceptual near-duplicates removed (pHash <= {PHASH_MAX_DISTANCE}): {stats['near_duplicates_removed']}",
        f"  Usable unique scene images available: {all_unique_count}",
        f"  Image dimensions observed: {dict(stats['dimensions'])}",
        "",
        "2. SELECTED SUBSET & SPLIT METHOD",
        f"  Selected images: {total_selected} (target={TARGET_IMAGES}, 6 defect classes)",
        f"  Total bounding boxes in selected dataset: {total_boxes}",
        f"  Split method: Stratified 70% train / 15% val / 15% test (seed={SEED}) by dominant class",
        "  Cross-split leakage check: PASSED (disjoint base stems, MD5s, and pHash <= 6)",
        "",
        "3. SPLIT & CLASS DISTRIBUTION (IMAGES / BOXES)",
    ]

    for split_name, records in splits.items():
        img_counts = Counter(cid for r in records for cid in r["classes"])
        box_counts = Counter(b[0] for r in records for b in r["boxes"])
        split_boxes = sum(len(r["boxes"]) for r in records)
        lines.append(f"  {split_name.upper()}: {len(records)} images, {split_boxes} bounding boxes")
        for cid, cname in enumerate(CLASS_NAMES):
            lines.append(f"    - {cname}: {img_counts[cid]} images, {box_counts[cid]} boxes")
        lines.append("")

    (DATASET_DIR / "dataset_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {RAW_DIR}")

    json_files = sorted(RAW_DIR.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError("No COCO JSON files found under raw dataset folder.")

    stats = {
        "total_coco_images": 0,
        "missing_image_files": 0,
        "corrupted_images": 0,
        "images_without_objects": 0,
        "augmented_images_skipped": 0,
        "ignored_supercategory_annotations": 0,
        "invalid_category_annotations": 0,
        "invalid_bbox_annotations": 0,
        "exact_duplicates_removed": 0,
        "source_stem_duplicates_removed": 0,
        "near_duplicates_removed": 0,
        "dimensions": Counter(),
        "valid_boxes_before_dedup": Counter(),
    }

    image_index = build_image_index()
    all_records = []
    for json_path in json_files:
        all_records.extend(read_coco_file(json_path, image_index, stats))

    unique_records = deduplicate_records(all_records, stats)
    selected = select_images(unique_records)
    splits = split_dataset(selected)

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for split_name, records in splits.items():
        manifest_rows.extend(save_split(split_name, records))

    manifest_path = DATASET_DIR / "splits" / "splits_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_data_yaml()
    write_source_and_license()
    write_summary(splits, stats, len(unique_records))
    populate_sample_images(splits["test"])

    print(f"Preprocessing completed. Dataset saved at: {DATASET_DIR}")
    print((DATASET_DIR / "dataset_summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
