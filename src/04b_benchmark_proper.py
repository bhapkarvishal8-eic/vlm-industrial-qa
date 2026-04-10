# src/04b_benchmark_proper.py
from ultralytics import YOLO
import torch
import time
import numpy as np

# Load with correct task
fp16_engine = "/home/vishal/projects/p1_industrial_qa/models/tensorrt/yolov8m_seg_mvtec_fp16.engine"
int8_engine  = "/home/vishal/projects/p1_industrial_qa/models/tensorrt/yolov8m_seg_mvtec_int8.engine"

# def benchmark_pure_inference(engine_path, task="segment", n_runs=500, warmup=100):
#     model = YOLO(engine_path, task=task)
    
#     # Create a random tensor on GPU — eliminates all disk I/O from measurement
#     dummy = torch.randn(1, 3, 640, 640, device="cuda").half()
    
#     # Warmup — TRT JIT compiles on first few runs
#     for _ in range(warmup):
#         model.predict(...)
    
#     torch.cuda.synchronize()
#     t0 = time.perf_counter()
#     for _ in range(n_runs):
#         model.predictor.model(dummy)
#     torch.cuda.synchronize()
#     elapsed = time.perf_counter() - t0
    
#     fps = n_runs / elapsed
#     return fps
def benchmark_pure_inference(engine_path, task="segment", n_runs=300, warmup=50):
    model = YOLO(engine_path, task=task)

    # Create dummy image (numpy, since TRT expects image input)
    dummy = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    # Warmup
    for _ in range(warmup):
        model.predict(dummy, imgsz=640, device=0, verbose=False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(n_runs):
        model.predict(dummy, imgsz=640, device=0, verbose=False)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    fps = n_runs / elapsed
    return fps

print("Loading FP16 engine...")
fps_fp16 = benchmark_pure_inference(fp16_engine)
print(f"FP16 pure inference: {fps_fp16:.1f} FPS")

print("Loading INT8 engine...")
fps_int8 = benchmark_pure_inference(int8_engine)
print(f"INT8 pure inference: {fps_int8:.1f} FPS")

print(f"\nSpeedup: {fps_int8/fps_fp16:.2f}x")