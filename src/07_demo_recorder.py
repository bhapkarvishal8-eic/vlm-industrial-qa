# src/07_demo_recorder.py
"""
Records the split-screen LinkedIn demo video.
LEFT  : Live detection feed with segmentation masks + FPS counter
RIGHT : Maintenance ticket panel updating in real-time

Output: outputs/demo_splitscreen.mp4
"""

import cv2
import numpy as np
import json
import time
import base64
import threading
import queue
import ollama
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# ── Config ───────────────────────────────────────────────────────────────────
INT8_ENGINE   = "/home/vishal/projects/p1_industrial_qa/models/tensorrt/yolov8m_seg_mvtec_int8.engine"
VAL_DIR       = "/home/vishal/projects/p1_industrial_qa/data/yolo_mvtec/images/val"
OUTPUT_VIDEO  = "/home/vishal/projects/p1_industrial_qa/outputs/demo_splitscreen.mp4"
VLM_MODEL     = "qwen2.5vl:7b"
CONF_THRESH   = 0.45
VLM_COOLDOWN  = 8.0       # seconds between submissions — show ~6-8 tickets in 60s
RECORD_SECS   = 75        # record 75 seconds
FPS_TARGET    = 30

PANEL_W, PANEL_H = 640, 480

SYSTEM_PROMPT = """You are an industrial quality control analyst. Respond ONLY with a valid JSON object. No text before or after. No markdown.
Schema: {"defect_type":str,"severity":"low|medium|high|critical","affected_area_pct":float,"recommended_action":str,"maintenance_priority":1|2|3,"reject_part":bool}"""

SEVERITY_COLORS = {
    "low"     : (34, 197, 94),    # green
    "medium"  : (251, 146, 60),   # orange
    "high"    : (239, 68, 68),    # red
    "critical": (185, 28, 28),    # dark red
}


def draw_ticket_panel(reports: list, fps: float, frame_count: int) -> np.ndarray:
    """Render the right-side maintenance ticket panel."""
    panel = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    panel[:] = (15, 17, 26)   # very dark navy background

    # ── Top header bar ───────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, 0), (PANEL_W, 52), (25, 30, 50), -1)
    cv2.line(panel, (0, 52), (PANEL_W, 52), (60, 70, 100), 1)

    cv2.putText(panel, "AI MAINTENANCE REPORTS", (16, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 180, 255), 1)
    cv2.putText(panel, f"Qwen2.5-VL:7b  |  Zero-cloud  |  {len(reports)} tickets",
                (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 100, 140), 1)

    if not reports:
        # Waiting state
        cv2.putText(panel, "Waiting for defect detection...", (16, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 80, 110), 1)
        return panel

    # ── Draw last 3 tickets (most recent at top) ─────────────────────────────
    y_start = 64
    card_h  = 125
    card_gap = 8

    for idx, rep in enumerate(reversed(reports[-3:])):
        y = y_start + idx * (card_h + card_gap)
        if y + card_h > PANEL_H - 10:
            break

        severity = rep.get("severity", "low")
        sev_color = SEVERITY_COLORS.get(severity, (150, 150, 150))

        # Card background
        cv2.rectangle(panel, (8, y), (PANEL_W - 8, y + card_h), (28, 33, 52), -1)
        cv2.rectangle(panel, (8, y), (PANEL_W - 8, y + card_h), (50, 60, 90), 1)

        # Left severity stripe
        cv2.rectangle(panel, (8, y), (14, y + card_h), sev_color, -1)

        # Severity badge (top right)
        badge_txt = severity.upper()
        badge_x   = PANEL_W - 85
        cv2.rectangle(panel, (badge_x, y + 8), (badge_x + 75, y + 26), sev_color, -1)
        cv2.putText(panel, badge_txt, (badge_x + 6, y + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

        # Category + timestamp
        category  = rep.get("category", "unknown")
        ts        = rep.get("timestamp", "")
        cv2.putText(panel, f"{category.upper()}",
                    (20, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 220, 255), 1)
        cv2.putText(panel, ts, (20, y + 37),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (70, 90, 130), 1)

        # Defect type
        defect = rep.get("defect_type", "?")
        cv2.putText(panel, f"Type: {defect[:30]}",
                    (20, y + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 180, 220), 1)

        # Area + priority
        area     = rep.get("affected_area_pct", 0)
        priority = rep.get("maintenance_priority", 3)
        reject   = rep.get("reject_part", False)
        cv2.putText(panel, f"Area: {area:.1f}%   Priority: P{priority}   Reject: {reject}",
                    (20, y + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 140, 180), 1)

        # Action (word-wrap at 55 chars across 2 lines)
        action = rep.get("recommended_action", "")
        cv2.putText(panel, f"Action: {action[:48]}",
                    (20, y + 93), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 220, 140), 1)
        if len(action) > 48:
            cv2.putText(panel, f"        {action[48:96]}",
                        (20, y + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 220, 140), 1)

    # ── Bottom status bar ────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, PANEL_H - 28), (PANEL_W, PANEL_H), (20, 25, 40), -1)
    cv2.putText(panel,
                f"Detection: {fps:.0f} FPS  |  VLM: local GPU  |  Frame: {frame_count}",
                (10, PANEL_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (60, 80, 110), 1)

    return panel


def draw_detection_panel(frame: np.ndarray, result, fps: float, n_reports: int) -> np.ndarray:
    """Render the left-side detection panel with mask overlays."""
    annotated = result.plot(masks=True, boxes=True, labels=True, conf=True)
    annotated = cv2.resize(annotated, (PANEL_W, PANEL_H))

    # FPS counter — prominent top-left
    cv2.rectangle(annotated, (0, 0), (280, 38), (0, 0, 0), -1)
    cv2.putText(annotated, f"TensorRT INT8  {fps:.0f} FPS",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)

    # Report counter — bottom left
    cv2.rectangle(annotated, (0, PANEL_H - 36), (220, PANEL_H), (0, 0, 0), -1)
    cv2.putText(annotated, f"Reports generated: {n_reports}",
                (8, PANEL_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 50), 1)

    # Divider line between panels
    cv2.line(annotated, (PANEL_W - 1, 0), (PANEL_W - 1, PANEL_H), (60, 70, 100), 2)

    return annotated


def run_recorder():
    print("Loading TensorRT INT8 engine...")
    model       = YOLO(INT8_ENGINE, task="segment")
    val_images  = list(Path(VAL_DIR).glob("*.jpg"))
    if not val_images:
        print("No images found!")
        return

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS_TARGET,
        (PANEL_W * 2, PANEL_H),
    )

    reports       = []
    defect_queue  = queue.Queue(maxsize=3)
    fps_values    = []
    frame_count   = 0
    last_submit   = 0.0
    panel_lock    = threading.Lock()

    def vlm_worker():
        while True:
            item = defect_queue.get()
            if item is None:
                break
            crop, category, conf = item
            try:
                _, buf  = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                img_b64 = base64.b64encode(buf).decode()

                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",
                     "content": f"Category: {category} (confidence: {conf:.2f}). Analyze this defect.",
                     "images" : [img_b64]},
                ]

                t0   = time.perf_counter()
                resp = ollama.chat(
                    model   = VLM_MODEL,
                    messages= messages,
                    options = {"temperature": 0.1, "num_predict": 256},
                )
                latency = time.perf_counter() - t0
                raw     = resp["message"]["content"].strip()
                raw     = raw.replace("```json", "").replace("```", "").strip()
                data    = json.loads(raw)
                data["category"]  = category
                data["timestamp"] = datetime.now().strftime("%H:%M:%S")
                data["latency_s"] = round(latency, 1)

                with panel_lock:
                    reports.append(data)

                print(f"  ✓ Report: {category} | {data.get('severity','?')} | {latency:.1f}s")

            except Exception as e:
                print(f"  ✗ VLM error: {e}")

    vlm_t = threading.Thread(target=vlm_worker, daemon=True)
    vlm_t.start()

    target_frames = FPS_TARGET * RECORD_SECS
    print(f"Recording {RECORD_SECS}s demo to: {OUTPUT_VIDEO}")
    print(f"Target frames: {target_frames}")
    print("─" * 50)

    frame_interval = 1.0 / FPS_TARGET

    for img_path in (val_images * 20):
        if frame_count >= target_frames:
            break

        t0    = time.perf_counter()
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        frame   = cv2.resize(frame, (PANEL_W, PANEL_H))
        results = model.predict(frame, imgsz=640, conf=CONF_THRESH,
                                device=0, verbose=False)
        result  = results[0]

        # Queue defect for VLM (non-blocking, with cooldown)
        now = time.time()
        if (result.boxes is not None and len(result.boxes) > 0
                and not defect_queue.full()
                and (now - last_submit) > VLM_COOLDOWN):

            best_idx = result.boxes.conf.argmax().item()
            conf     = float(result.boxes.conf[best_idx])
            cls_id   = int(result.boxes.cls[best_idx])
            category = result.names[cls_id]
            box      = result.boxes.xyxy[best_idx].cpu().numpy().astype(int)
            x1, y1  = max(0, box[0] - 5), max(0, box[1] - 5)
            x2, y2  = min(frame.shape[1], box[2] + 5), min(frame.shape[0], box[3] + 5)
            crop     = frame[y1:y2, x1:x2]

            if crop.size > 0:
                try:
                    defect_queue.put_nowait((crop, category, conf))
                    last_submit = now
                except queue.Full:
                    pass

        # FPS tracking
        elapsed = time.perf_counter() - t0
        current_fps = 1.0 / max(elapsed, 1e-6)
        fps_values.append(current_fps)
        if len(fps_values) > 60:
            fps_values.pop(0)
        avg_fps = np.mean(fps_values)

        # Build composite frame
        with panel_lock:
            rpts_copy = list(reports)

        left_panel  = draw_detection_panel(frame, result, avg_fps, len(rpts_copy))
        right_panel = draw_ticket_panel(rpts_copy, avg_fps, frame_count)
        canvas      = np.hstack([left_panel, right_panel])
        writer.write(canvas)
        frame_count += 1

        # Pace output to target FPS
        loop_time = time.perf_counter() - t0
        sleep_time = frame_interval - loop_time
        if sleep_time > 0:
            time.sleep(sleep_time)

        if frame_count % (FPS_TARGET * 10) == 0:
            secs = frame_count // FPS_TARGET
            print(f"  {secs}s  |  FPS: {avg_fps:.0f}  |  Reports: {len(rpts_copy)}")

    defect_queue.put(None)
    vlm_t.join(timeout=15)
    writer.release()

    print(f"\n✅ Video saved: {OUTPUT_VIDEO}")
    print(f"   Frames recorded : {frame_count}")
    print(f"   Reports captured: {len(reports)}")
    print(f"   Duration        : {frame_count / FPS_TARGET:.1f}s")


if __name__ == "__main__":
    run_recorder()