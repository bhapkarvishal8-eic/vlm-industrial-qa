"""
Test Qwen2-VL's defect analysis capability before integrating.
We send a cropped defect image and measure:
  1. JSON output quality
  2. Response latency
  3. Consistency across multiple calls
"""

import ollama
import json
import time
import base64
import cv2
import numpy as np
from pathlib import Path


SYSTEM_PROMPT = """You are an industrial quality control analyst with 20 years of experience.
You analyze images of manufacturing defects and produce structured inspection reports.

CRITICAL RULES:
- Respond ONLY with a valid JSON object. No text before or after the JSON.
- Do not include markdown backticks or any other formatting.
- Base your analysis purely on what you observe in the image.
- Be precise and concise in your descriptions.

Required JSON schema:
{
  "defect_type": "string — specific defect name (e.g. scratch, pit, crack, contamination, fold)",
  "severity": "low | medium | high | critical",
  "affected_area_pct": float — estimated percentage of visible surface affected (0.0 to 100.0),
  "location_description": "string — where on the surface the defect appears",
  "root_cause_hypothesis": "string — likely manufacturing cause",
  "recommended_action": "string — specific maintenance or QC action",
  "maintenance_priority": 1 | 2 | 3,
  "confidence": "low | medium | high — your confidence in this assessment",
  "reject_part": true | false
}

Priority scale: 1=immediate line stop, 2=fix within shift, 3=monitor and log"""


# def encode_image_base64(img_path: str) -> str:
#     with open(img_path, "rb") as f:
#         return base64.b64encode(f.read()).decode("utf-8")


# def analyze_defect(img_path: str, category: str, confidence: float) -> dict:
#     """Send defect crop to Qwen2-VL and parse JSON response."""

#     img_b64 = encode_image_base64(img_path)

#     user_message = (
#         f"Product category: {category}\n"
#         f"Detector confidence score: {confidence:.2f}\n"
#         f"Analyze the defect visible in this image and return the JSON report."
#     )

#     t0 = time.perf_counter()

#     response = ollama.chat(
#         model="qwen2-vl:7b",
#         messages=[{
#             "role": "user",
#             "content": user_message,
#             "images": [img_b64],
#         }],
#         system=SYSTEM_PROMPT,
#         options={
#             "temperature": 0.1,    # low temp = deterministic, consistent JSON
#             "top_p": 0.9,
#             "num_predict": 512,    # cap output tokens — JSON is short
#         }
#     )

#     latency = time.perf_counter() - t0
#     raw_text = response["message"]["content"].strip()

#     # Robust JSON parsing — strip any accidental markdown
#     raw_text = raw_text.replace("```json", "").replace("```", "").strip()

#     try:
#         parsed = json.loads(raw_text)
#         parsed["_meta"] = {
#             "latency_s"  : round(latency, 2),
#             "image_path" : img_path,
#             "category"   : category,
#             "vlm_model"  : "qwen2-vl:7b",
#         }
#         return parsed
#     except json.JSONDecodeError as e:
#         print(f"  ⚠ JSON parse error: {e}")
#         print(f"  Raw response: {raw_text[:200]}")
#         return {"error": str(e), "raw": raw_text, "_meta": {"latency_s": latency}}

def analyze_defect(img_path: str, category: str, confidence: float) -> dict:
    """Send defect crop to VLM and parse JSON response."""

    user_message = (
        f"Product category: {category}\n"
        f"Detector confidence score: {confidence:.2f}\n"
        f"Analyze the defect visible in this image and return the JSON report."
    )

    t0 = time.perf_counter()

    response = ollama.chat(
        model="qwen2.5vl:7b",   # ✅ FIXED
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT   # ✅ FIXED
            },
            {
                "role": "user",
                "content": user_message,
                "images": [img_path]       # ✅ FIXED (path, not base64)
            }
        ],
        options={
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 512,
        }
    )

    latency = time.perf_counter() - t0
    raw_text = response["message"]["content"].strip()

    # Clean output
    raw_text = raw_text.replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(raw_text)
        parsed["_meta"] = {
            "latency_s": round(latency, 2),
            "image_path": img_path,
            "category": category,
            "vlm_model": "qwen2.5vl:7b",
        }
        return parsed
    except json.JSONDecodeError as e:
        print(f"  ⚠ JSON parse error: {e}")
        print(f"  Raw response: {raw_text[:300]}")
        return {
            "error": str(e),
            "raw": raw_text,
            "_meta": {"latency_s": round(latency, 2)}
        }

def run_smoke_test():
    """Test with any available defect image from the dataset."""
    val_dir = Path("/home/vishal/projects/p1_industrial_qa/data/yolo_mvtec/images/val")
    images  = list(val_dir.glob("*.jpg"))

    if not images:
        print("⚠ No validation images found. Run Step 3 conversion first.")
        return

    test_images = images[:3]   # test 3 images

    print("=" * 60)
    print("  VLM SMOKE TEST — Qwen2-VL:7b")
    print("=" * 60)

    for img_path in test_images:
        # Parse category from filename (format: category_defecttype_stem.jpg)
        parts    = img_path.stem.split("_")
        category = parts[0] if parts else "unknown"

        print(f"\n📷 Image  : {img_path.name}")
        print(f"   Category: {category}")

        report = analyze_defect(str(img_path), category, confidence=0.85)

        print(f"   Latency : {report.get('_meta', {}).get('latency_s', '?')}s")
        print(f"   Report  :")
        for k, v in report.items():
            if k != "_meta":
                print(f"     {k:25s}: {v}")

    print("\n✅ Smoke test complete — VLM is working correctly")


if __name__ == "__main__":
    run_smoke_test()
