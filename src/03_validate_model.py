"""
Validate the trained model and visualize predictions.
Run after training to confirm the model learned correctly.
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import random

BEST_WEIGHTS = "/home/vishal/projects/p1_industrial_qa/runs/segment/models/runs/mvtec_yolov8m_seg_v1/weights/best.pt"
DATA_YAML    = "data/yolo_mvtec/mvtec.yaml"
VAL_IMG_DIR  = Path("data/yolo_mvtec/images/val")
OUTPUT_DIR   = Path("outputs/validation_viz")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(BEST_WEIGHTS)

# 1. Formal validation metrics
print("Running validation...")
metrics = model.val(data=DATA_YAML, imgsz=640, device=0)
print(f"\n── Validation Metrics ──────────────────────")
print(f"  mAP50     : {metrics.seg.map50:.4f}")
print(f"  mAP50-95  : {metrics.seg.map:.4f}")
print(f"  Precision  : {metrics.seg.p.mean():.4f}")
print(f"  Recall     : {metrics.seg.r.mean():.4f}")

# 2. Visual check — run inference on 8 random val images
val_images = list(VAL_IMG_DIR.glob("*.jpg"))
sample     = random.sample(val_images, min(8, len(val_images)))

for img_path in sample:
    results = model.predict(str(img_path), imgsz=640, conf=0.25, device=0, verbose=False)
    annotated = results[0].plot()   # returns BGR numpy array with overlays
    out_path  = OUTPUT_DIR / f"pred_{img_path.name}"
    cv2.imwrite(str(out_path), annotated)

print(f"\n✅ Saved {len(sample)} prediction visualizations to {OUTPUT_DIR}/")
print(f"   Open them with: eog outputs/validation_viz/")
