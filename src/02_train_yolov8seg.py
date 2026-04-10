"""
Train YOLOv8-seg on MVTec AD.

Key decisions:
- Model: yolov8m-seg (medium — good accuracy/speed tradeoff for 16GB VRAM)
- Image size: 640px (standard, MVTec images are 900x900, will be resized)
- Epochs: 100 with early stopping
- Augmentation: leverages built-in Ultralytics + albumentations
"""

from ultralytics import YOLO
from pathlib import Path
import torch

# Sanity check GPU
print(f"CUDA available : {torch.cuda.is_available()}")
print(f"GPU            : {torch.cuda.get_device_name(0)}")
print(f"VRAM           : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ── Config ──────────────────────────────────────────────────────────────────
DATA_YAML    = "data/yolo_mvtec/mvtec.yaml"
MODEL_SIZE   = "yolov8m-seg"      # options: n/s/m/l/x — m is the sweet spot
PROJECT_DIR  = "models/runs"
RUN_NAME     = "mvtec_yolov8m_seg_v1"
IMG_SIZE     = 640
BATCH_SIZE   = 8                   # safe for 16GB VRAM with yolov8m-seg
EPOCHS       = 100
WORKERS      = 8                   # Ryzen 9 5950X has 32 threads


def train():
    # Load pretrained COCO weights — transfer learning dramatically helps
    model = YOLO(f"{MODEL_SIZE}.pt")

    results = model.train(
        data      = DATA_YAML,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        workers   = WORKERS,
        project   = PROJECT_DIR,
        name      = RUN_NAME,
        device    = 0,             # GPU 0

        # Optimizer
        optimizer = "AdamW",
        lr0       = 0.001,
        lrf       = 0.01,          # final LR = lr0 * lrf
        momentum  = 0.937,
        weight_decay = 0.0005,

        # Augmentation (Ultralytics built-in)
        hsv_h     = 0.015,         # hue jitter — important for industrial lighting
        hsv_s     = 0.7,
        hsv_v     = 0.4,
        degrees   = 10.0,          # rotation — parts can be oriented any way
        translate = 0.1,
        scale     = 0.5,
        shear     = 2.0,
        flipud    = 0.5,
        fliplr    = 0.5,
        mosaic    = 1.0,           # mosaic augmentation — great for small datasets
        copy_paste= 0.3,           # copy-paste seg augmentation

        # Training control
        patience  = 20,            # early stopping: stop if no improvement in 20 epochs
        save      = True,
        save_period = 10,          # save checkpoint every 10 epochs
        val       = True,

        # Logging
        plots     = True,
        verbose   = True,
    )

    print(f"\n✅ Training complete!")
    print(f"   Best weights : {PROJECT_DIR}/{RUN_NAME}/weights/best.pt")
    print(f"   Results      : {PROJECT_DIR}/{RUN_NAME}/results.csv")

    return results


if __name__ == "__main__":
    train()
