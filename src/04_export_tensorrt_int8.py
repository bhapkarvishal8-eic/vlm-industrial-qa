"""
Export YOLOv8-seg to TensorRT INT8.

What happens:
1. ONNX export (ultralytics → ONNX graph)
2. TensorRT engine build with INT8 calibration
3. Benchmark FPS comparison: FP32 vs FP16 vs INT8

Calibration data = 500 representative training images
(TensorRT uses these to measure activation ranges per layer)
"""

from ultralytics import YOLO
from pathlib import Path
import time
import cv2
import numpy as np
import shutil
import random

BEST_WEIGHTS = "/home/vishal/projects/p1_industrial_qa/runs/segment/models/runs/mvtec_yolov8m_seg_v1/weights/best.pt"
TRAIN_IMG_DIR = Path("/home/vishal/projects/p1_industrial_qa/data/yolo_mvtec/images/train")
CALIB_DIR     = Path("/home/vishal/projects/p1_industrial_qa/data/calibration_data")
MODEL_DIR     = Path("/home/vishal/projects/p1_industrial_qa/models/tensorrt")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CALIB_DIR.mkdir(parents=True, exist_ok=True)

N_CALIB_IMAGES = 500


def prepare_calibration_data():
    """Copy N representative images to calibration folder."""
    all_images = list(TRAIN_IMG_DIR.glob("*.jpg"))
    selected   = random.sample(all_images, min(N_CALIB_IMAGES, len(all_images)))

    for img_path in selected:
        shutil.copy(img_path, CALIB_DIR / img_path.name)

    print(f"✅ Calibration data ready: {len(selected)} images in {CALIB_DIR}/")


def benchmark(engine_path: str, model, n_runs: int = 300, warmup: int = 50):
    """Measure FPS on a fixed test image."""
    test_img = list(TRAIN_IMG_DIR.glob("*.jpg"))[0]

    # Warmup
    for _ in range(warmup):
        model.predict(str(test_img), imgsz=640, device=0, verbose=False)

    # Timed runs
    start = time.perf_counter()
    for _ in range(n_runs):
        model.predict(str(test_img), imgsz=640, device=0, verbose=False)
    elapsed = time.perf_counter() - start

    fps = n_runs / elapsed
    return fps


def export_and_benchmark():
    prepare_calibration_data()

    results = {}

    # ── FP32 baseline ───────────────────────────────────────────────────────
    print("\n[1/3] Benchmarking FP32 PyTorch baseline...")
    model_pt = YOLO(BEST_WEIGHTS)
    fps_fp32 = benchmark("pt", model_pt, n_runs=100)
    results["FP32 PyTorch"] = fps_fp32
    print(f"  FP32 FPS: {fps_fp32:.1f}")

    # ── FP16 TensorRT ───────────────────────────────────────────────────────
    print("\n[2/3] Exporting to TensorRT FP16...")
    model_pt.export(
        format    = "engine",
        half      = True,       # FP16
        imgsz     = 640,
        device    = 0,
        workspace = 4,          # GB — TensorRT optimization workspace
    )
    # Ultralytics saves the engine next to best.pt
    fp16_src = Path(BEST_WEIGHTS).parent / "best.engine"
    fp16_dst = MODEL_DIR / "yolov8m_seg_mvtec_fp16.engine"
    shutil.copy(fp16_src, fp16_dst)

    model_fp16 = YOLO(str(fp16_dst))
    fps_fp16   = benchmark("fp16", model_fp16)
    results["FP16 TensorRT"] = fps_fp16
    print(f"  FP16 FPS: {fps_fp16:.1f}")

    # ── INT8 TensorRT ───────────────────────────────────────────────────────
    print("\n[3/3] Exporting to TensorRT INT8 (takes 5–15 min for calibration)...")
    model_pt2 = YOLO(BEST_WEIGHTS)   # reload fresh
    model_pt2.export(
        format    = "engine",
        int8      = True,       # INT8 with calibration
        data      = "/home/vishal/projects/p1_industrial_qa/data/yolo_mvtec/mvtec.yaml",  # calibration dataset
        imgsz     = 640,
        device    = 0,
        workspace = 4,
    )
    int8_src = Path(BEST_WEIGHTS).parent / "best.engine"
    int8_dst = MODEL_DIR / "yolov8m_seg_mvtec_int8.engine"
    shutil.copy(int8_src, int8_dst)

    model_int8 = YOLO(str(int8_dst))
    fps_int8   = benchmark("int8", model_int8)
    results["INT8 TensorRT"] = fps_int8
    print(f"  INT8 FPS: {fps_int8:.1f}")

    # ── Summary ─────────────────────────────────────────────────────────────
    print("\n" + "═" * 45)
    print("  BENCHMARK RESULTS")
    print("═" * 45)
    baseline = results["FP32 PyTorch"]
    for name, fps in results.items():
        speedup = fps / baseline
        print(f"  {name:20s}  {fps:7.1f} FPS  ({speedup:.2f}x)")
    print("═" * 45)
    print(f"\n✅ INT8 engine saved: {int8_dst}")

    return results


if __name__ == "__main__":
    export_and_benchmark()
