"""
Full async dual-stage pipeline:
  Stage 1: YOLOv8-seg + TensorRT INT8 — main thread, real-time
  Stage 2: Qwen2-VL via Ollama — background thread pool

The detection loop is NEVER blocked by VLM latency.
Defect crops are queued and analyzed asynchronously.
Reports are written to logs/ and displayed live with Rich.
"""

import cv2
import numpy as np
import json
import time
import base64
import threading
import queue
import ollama
import os
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.layout import Layout
from rich.text import Text
from ultralytics import YOLO
from loguru import logger

# ── Configuration ────────────────────────────────────────────────────────────
INT8_ENGINE   = "/home/vishal/projects/p1_industrial_qa/models/tensorrt/yolov8m_seg_mvtec_int8.engine"
CONF_THRESH   = 0.45       # minimum detection confidence to route to VLM
IOU_THRESH    = 0.5
VLM_MODEL     = "qwen2.5vl:7b"
VLM_COOLDOWN = 8.0
VLM_THREADS   = 1          # concurrent VLM analyses (limited by VRAM)
LOG_DIR       = Path("logs")
OUTPUT_DIR    = Path("outputs/pipeline_runs")
DEMO_MODE     = True       # True = use saved images, False = webcam

LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

console = Console()


SYSTEM_PROMPT = """You are an industrial quality control analyst. Respond ONLY with a valid JSON object.
No text before or after. No markdown formatting.
Schema: {"defect_type":str,"severity":"low|medium|high|critical","affected_area_pct":float,
"location_description":str,"root_cause_hypothesis":str,"recommended_action":str,
"maintenance_priority":1|2|3,"reject_part":bool}"""


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class Detection:
    frame_id    : int
    timestamp   : float
    category    : str
    confidence  : float
    crop        : np.ndarray   # defect crop (BGR)
    mask_area   : float        # fraction of image area covered by mask
    bbox        : tuple        # (x1, y1, x2, y2)


@dataclass
class MaintenanceReport:
    detection      : Detection
    report         : dict
    vlm_latency_s  : float
    raw_response   : str


# ── VLM Worker ───────────────────────────────────────────────────────────────
class VLMAnalyzer:
    def __init__(self, model_name: str):
        self.model   = model_name
        self.n_calls = 0
        self.lock    = threading.Lock()
        self.last_vlm_submit = 0.0    # timestamp of last queue submission


    def analyze(self, detection: Detection) -> Optional[MaintenanceReport]:

        try:

            _, buf = cv2.imencode(".jpg", detection.crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            img_b64 = base64.b64encode(buf).decode("utf-8")

            user_msg = (
                f"Product category: {detection.category}\n"
                f"Detector confidence: {detection.confidence:.2f}\n"
                f"Estimated mask area: {detection.mask_area*100:.1f}% of image\n"
                f"Analyze this defect and return the JSON report."
            )

            # System prompt goes into messages for qwen2.5vl (newer ollama SDK)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg, "images": [img_b64]},
            ]

            t0 = time.perf_counter()
            response = ollama.chat(
                model   = "qwen2.5vl:7b",   # match your actual model name
                messages= messages,
                options = {
                    "temperature"  : 0.1,
                    "num_predict"  : 512,
                    "num_gpu"      : 99,   # force all layers to GPU
                },
                keep_alive = "5m",         # keep model warm but allow eviction
            )
            latency  = time.perf_counter() - t0
            raw_text = response["message"]["content"].strip()
            raw_text = raw_text.replace("```json", "").replace("```", "").strip()

            report_dict = json.loads(raw_text)

            with self.lock:
                self.n_calls += 1

            return MaintenanceReport(
                detection    = detection,
                report       = report_dict,
                vlm_latency_s= round(latency, 2),
                raw_response = raw_text,
            )

        except json.JSONDecodeError as e:
        
            logger.warning(f"JSON parse failed, raw: {response['message']['content'][:100]}")
            return None
        except Exception as e:
            logger.error(f"VLM error: {e}")
            return None


# ── Report Logger ─────────────────────────────────────────────────────────────
class ReportLogger:
    def __init__(self, session_id: str):
        self.session_file = LOG_DIR / f"session_{session_id}.jsonl"
        self.reports      = []
        self.lock         = threading.Lock()

    def log(self, report: MaintenanceReport):
        entry = {
            "timestamp"    : datetime.fromtimestamp(report.detection.timestamp).isoformat(),
            "frame_id"     : report.detection.frame_id,
            "category"     : report.detection.category,
            "confidence"   : report.detection.confidence,
            "vlm_latency_s": report.vlm_latency_s,
            **report.report,
        }
        with self.lock:
            self.reports.append(entry)
            with open(self.session_file, "a") as f:
                f.write(json.dumps(entry) + "\n")

        # Save annotated crop
        ts  = int(report.detection.timestamp * 1000)
        out = OUTPUT_DIR / f"defect_{report.detection.category}_{ts}.jpg"
        cv2.imwrite(str(out), report.detection.crop)


# ── Main Pipeline ─────────────────────────────────────────────────────────────
class IndustrialQAPipeline:
    def __init__(self):
        console.print("[bold green]Loading TensorRT INT8 engine...[/]")
        self.model   = YOLO(INT8_ENGINE, task="segment")
        self.vlm     = VLMAnalyzer(VLM_MODEL)
        self.session = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logger  = ReportLogger(self.session)

        # Async queue: detections waiting for VLM analysis
        self.defect_queue = queue.Queue(maxsize=20)

        # Stats
        self.frame_count   = 0
        self.detect_count  = 0
        self.report_count  = 0
        self.fps_history   = []
        self.recent_reports = []   # last 5 reports for display
        self.lock          = threading.Lock()
        self.last_vlm_submit = 0.0

        console.print(f"[bold green]Pipeline ready![/] Session: {self.session}")

    def _apply_mask_crop(self, frame: np.ndarray, result) -> tuple:
        """Extract tightly cropped defect region using segmentation mask."""
        if result.masks is None or len(result.masks.data) == 0:
            return None, None, None, None

        # Take the highest-confidence detection
        best_idx   = result.boxes.conf.argmax().item()
        confidence = float(result.boxes.conf[best_idx])
        cls_id     = int(result.boxes.cls[best_idx])
        category   = result.names[cls_id]

        if confidence < 0.7:
            return None, None, None, None

        # Get bounding box for crop
        box  = result.boxes.xyxy[best_idx].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box
        x1, y1 = max(0, x1-5), max(0, y1-5)   # 5px padding
        x2, y2 = min(frame.shape[1], x2+5), min(frame.shape[0], y2+5)

        crop = frame[y1:y2, x1:x2].copy()

        # Mask area fraction
        mask     = result.masks.data[best_idx].cpu().numpy()
        mask_area = mask.sum() / mask.size

        return crop, category, confidence, mask_area

    def _vlm_worker(self):
        """Background thread: dequeues detections and sends to VLM."""
        with ThreadPoolExecutor(max_workers=VLM_THREADS) as executor:
            while True:
                try:
                    detection = self.defect_queue.get(timeout=1.0)
                    if detection is None:   # sentinel: stop signal
                        break

                    future = executor.submit(self.vlm.analyze, detection)

                    def on_done(fut):
                        report = fut.result()
                        if report:
                            self.logger.log(report)
                            with self.lock:
                                self.report_count += 1
                                self.recent_reports.append(report)
                                if len(self.recent_reports) > 5:
                                    self.recent_reports.pop(0)

                    future.add_done_callback(on_done)

                except queue.Empty:
                    continue

    def _build_display(self) -> Layout:
        """Build Rich live display."""
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
        )
        layout["body"].split_row(
            Layout(name="stats", ratio=1),
            Layout(name="reports", ratio=2),
        )

        # Header
        fps = np.mean(self.fps_history[-30:]) if self.fps_history else 0
        layout["header"].update(Panel(
            f"[bold cyan]Industrial QA Pipeline[/] │ "
            f"FPS: [bold yellow]{fps:.1f}[/] │ "
            f"Frames: [green]{self.frame_count}[/] │ "
            f"Defects: [red]{self.detect_count}[/] │ "
            f"Reports: [bold green]{self.report_count}[/]",
            style="bold"
        ))

        # Stats panel
        stats_table = Table(show_header=False, box=None)
        stats_table.add_row("Model",   "[cyan]YOLOv8m-seg INT8[/]")
        stats_table.add_row("Engine",  "[cyan]TensorRT[/]")
        #stats_table.add_row("VLM",     "[cyan]Qwen2-VL:7b[/]")
        stats_table.add_row("VLM", "[cyan]Qwen2.5-VL:7b[/]")
        stats_table.add_row("Queue",   f"[yellow]{self.defect_queue.qsize()}[/]")
        layout["stats"].update(Panel(stats_table, title="System"))

        # Recent reports
        reports_table = Table("Time", "Category", "Severity", "Action", "Latency")
        with self.lock:
            for rep in reversed(self.recent_reports[-5:]):
                severity_color = {
                    "low": "green", "medium": "yellow",
                    "high": "red", "critical": "bold red"
                }.get(rep.report.get("severity", ""), "white")

                reports_table.add_row(
                    datetime.fromtimestamp(rep.detection.timestamp).strftime("%H:%M:%S"),
                    rep.detection.category[:12],
                    f"[{severity_color}]{rep.report.get('severity','?')}[/]",
                    rep.report.get("recommended_action", "?")[:30],
                    f"{rep.vlm_latency_s:.1f}s",
                )
        layout["reports"].update(Panel(reports_table, title="Recent Maintenance Reports"))

        return layout

    def run_demo(self, image_dir: str = "/home/vishal/projects/p1_industrial_qa/data/yolo_mvtec/images/val"):
        """Demo mode: loop through saved images (no camera required)."""
        images = list(Path(image_dir).glob("*.jpg"))
        if not images:
            console.print("[red]No images found![/]")
            return

        # Start VLM background thread
        vlm_thread = threading.Thread(target=self._vlm_worker, daemon=True)
        vlm_thread.start()
        now = time.time()

        with Live(self._build_display(), refresh_per_second=10, console=console) as live:
            for i, img_path in enumerate(images * 3):   # loop 3x for longer demo
                t0    = time.perf_counter()
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue

                # ── Stage 1: YOLOv8 Inference ───────────────────────────────
                results = self.model.predict(
                    frame,
                    imgsz   = 640,
                    conf    = CONF_THRESH,
                    iou     = IOU_THRESH,
                    device  = 0,
                    verbose = False,
                )
                result = results[0]

                self.frame_count += 1
                now= time.time()
                # ── Router: decide if defect needs VLM ──────────────────────
                if result.boxes is not None and len(result.boxes) > 0:
                    crop, category, confidence, mask_area = self._apply_mask_crop(frame, result)

                    if crop is not None and not self.defect_queue.full() and (now - self.last_vlm_submit) > VLM_COOLDOWN:
                        detection = Detection(
                            frame_id   = self.frame_count,
                            timestamp  = time.time(),
                            category   = category,
                            confidence = confidence,
                            crop       = crop,
                            mask_area  = mask_area,
                            bbox       = tuple(result.boxes.xyxy[0].cpu().numpy().astype(int)),
                        )
                        self.defect_queue.put_nowait(detection)
                        self.detect_count += 1
                        self.last_vlm_submit = now

                # FPS tracking
                frame_time = time.perf_counter() - t0
                self.fps_history.append(1.0 / max(frame_time, 1e-6))
                if len(self.fps_history) > 100:
                    self.fps_history.pop(0)

                live.update(self._build_display())
                time.sleep(0.001)   # prevent CPU spin

        # Stop VLM thread
        self.defect_queue.put(None)
        vlm_thread.join(timeout=30)

        console.print(f"\n[bold green]✅ Session complete![/]")
        console.print(f"   Total frames   : {self.frame_count}")
        console.print(f"   Defects routed : {self.detect_count}")
        console.print(f"   Reports written: {self.report_count}")
        console.print(f"   Log file       : logs/session_{self.session}.jsonl")


if __name__ == "__main__":
    pipeline = IndustrialQAPipeline()
    pipeline.run_demo()
