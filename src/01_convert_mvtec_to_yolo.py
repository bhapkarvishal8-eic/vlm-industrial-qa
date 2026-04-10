"""
Converts MVTec AD dataset to YOLO segmentation format.

MVTec ground truth = binary PNG mask (255 = defect)
YOLO seg format   = normalized polygon coordinates per line

Output structure:
  data/yolo_mvtec/
    images/train/  images/val/
    labels/train/  labels/val/
    mvtec.yaml
"""

import cv2
import numpy as np
import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────
MVTEC_ROOT   = Path("/home/vishal/projects/p1_industrial_qa/data/mvtec_raw")
YOLO_ROOT    = Path("/home/vishal/projects/p1_industrial_qa/data/yolo_mvtec")
VAL_SPLIT    = 0.15   # 15% of defect images go to validation
RANDOM_SEED  = 42

# 15 MVTec categories → YOLO class indices 0–14
CATEGORIES = sorted([d.name for d in MVTEC_ROOT.iterdir() if d.is_dir()])
print(f"Found {len(CATEGORIES)} categories: {CATEGORIES}")


def mask_to_yolo_polygon(mask_path: Path, img_w: int, img_h: int):
    """
    Convert binary mask PNG to normalized YOLO polygon string(s).
    Returns list of polygon strings (one per connected component).
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    # Threshold: MVTec masks are 0 or 255
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Find contours of each defect region (one mask may have multiple)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < 20:   # skip tiny noise
            continue

        # Simplify contour (reduce polygon points for YOLO efficiency)
        epsilon    = 0.005 * cv2.arcLength(contour, True)
        simplified = cv2.approxPolyDP(contour, epsilon, True)

        if len(simplified) < 3:
            continue

        # Normalize to [0, 1]
        points = simplified.reshape(-1, 2)
        norm   = points / np.array([img_w, img_h], dtype=np.float32)
        norm   = np.clip(norm, 0.0, 1.0)

        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in norm)
        polygons.append(coords)

    return polygons


def process_category(cat_name: str, class_id: int, random_state: random.Random):
    cat_dir   = MVTEC_ROOT / cat_name
    gt_dir    = cat_dir / "ground_truth"
    test_dir  = cat_dir / "test"

    if not gt_dir.exists():
        print(f"  [SKIP] No ground_truth for {cat_name}")
        return 0, 0

    # Collect all (image_path, mask_path) pairs
    pairs = []
    for defect_type in gt_dir.iterdir():
        if not defect_type.is_dir():
            continue
        for mask_file in sorted(defect_type.glob("*.png")):
            #img_file = test_dir / defect_type.name / mask_file.name
            img_name = mask_file.name.replace("_mask", "")
            img_file = test_dir / defect_type.name / img_name
            if img_file.exists():
                pairs.append((img_file, mask_file))

    if not pairs:
        return 0, 0

    # Shuffle and split
    random_state.shuffle(pairs)
    split_idx  = max(1, int(len(pairs) * VAL_SPLIT))
    val_pairs  = pairs[:split_idx]
    train_pairs = pairs[split_idx:]

    n_train = n_val = 0
    for subset, pair_list in [("train", train_pairs), ("val", val_pairs)]:
        img_out = YOLO_ROOT / "images" / subset
        lbl_out = YOLO_ROOT / "labels" / subset
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path, mask_path in pair_list:
            # Read image dimensions
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            # Convert mask to YOLO polygons
            polygons = mask_to_yolo_polygon(mask_path, w, h)
            if not polygons:
                continue

            # Unique filename: category_defecttype_filename
            stem    = f"{cat_name}_{mask_path.parent.name}_{img_path.stem}"
            img_dst = img_out / f"{stem}.jpg"
            lbl_dst = lbl_out / f"{stem}.txt"

            # Save image (convert to JPG to save space)
            cv2.imwrite(str(img_dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Write YOLO label (one line per polygon)
            with open(lbl_dst, "w") as f:
                for poly in polygons:
                    f.write(f"{class_id} {poly}\n")

            if subset == "train":
                n_train += 1
            else:
                n_val += 1

    return n_train, n_val


def main():
    random_state = random.Random(RANDOM_SEED)
    YOLO_ROOT.mkdir(parents=True, exist_ok=True)

    total_train = total_val = 0
    print("\nConverting MVTec AD → YOLO segmentation format...")
    for class_id, cat_name in enumerate(tqdm(CATEGORIES)):
        n_tr, n_v = process_category(cat_name, class_id, random_state)
        total_train += n_tr
        total_val   += n_v
        print(f"  {cat_name:15s} → train: {n_tr:3d}  val: {n_v:3d}")

    # Write YOLO dataset YAML
    yaml_content = f"""# MVTec AD — YOLO Segmentation Format
path: {YOLO_ROOT.resolve()}
train: images/train
val:   images/val

nc: {len(CATEGORIES)}
names: {CATEGORIES}
"""
    with open(YOLO_ROOT / "mvtec.yaml", "w") as f:
        f.write(yaml_content)

    print(f"\n✅ Conversion complete!")
    print(f"   Train images : {total_train}")
    print(f"   Val images   : {total_val}")
    print(f"   YAML written : {YOLO_ROOT}/mvtec.yaml")


if __name__ == "__main__":
    main()
