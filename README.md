# SAUVC 2027 Perception System — Status & Readiness Report

**Model:** `sauvc_yolo11n_10cls_960` (`best.pt`, 5.5 MB)

**Framework:** Ultralytics YOLO11n + FastAPI (`perception_api.py`, port `8000`)

**Dataset:** `sauvc-v1` V3 (4,500 images: 2,700 train / 900 val / 900 test, 19,575 bounding boxes)

**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)

---

## 1. Executive Summary

* **Synthetic training phase is complete.** The 10-class `yolo11n` model trained for 100 epochs at `imgsz=960` achieves **0.8377 mAP50** and **0.6924 mAP50-95** on the unseen 900-image test split, running at **7.2 ms inference per frame** (~139 FPS raw model speed).
* **API handoff is ready.** `perception_api.py` serves `/health` and `/predict` over HTTP with bounding boxes, normalized steering offsets (`dx`, `dy`), `solvePnP` 3D pose estimation, and HSV color classification for gate markers (red vs. green) and drums (red vs. blue).
* **Not yet competition-ready.** The model is trained strictly on synthetic data (`sauvc-v1`). Real pool footage, underwater camera calibration (`camera_params.json`), and poolside HSV tuning are still required before competition runs.

---

## 2. 10-Class Model Performance (Held-Out Test Split)

| Class ID | Class Name | Images | Instances | Precision (P) | Recall (R) | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| — | **all** | 900 | 3,987 | 0.947 | 0.807 | **0.838** | **0.692** |
| `0` | `gate` | 495 | 540 | 0.904 | 0.967 | **0.988** | 0.928 |
| `1` | `orange_flare` | 72 | 72 | 0.992 | 1.000 | **1.000** | 1.000 |
| `2` | `flare_red` | 216 | 216 | 0.847 | 0.755 | **0.814** | 0.535 |
| `3` | `flare_blue` | 189 | 189 | 0.896 | 0.646 | **0.651** | 0.472 |
| `4` | `flare_yellow` | 225 | 225 | 0.892 | 0.733 | **0.795** | 0.541 |
| `5` | `drum` | 576 | 2,070 | 0.995 | 0.916 | **0.962** | 0.859 |
| `6` | `ball_red` | 225 | 225 | 0.993 | 0.689 | **0.716** | 0.559 |
| `7` | `ball_blue` | 189 | 189 | 0.984 | 0.636 | **0.666** | 0.484 |
| `8` | `ball_yellow` | 225 | 225 | 0.986 | 0.729 | **0.785** | 0.555 |
| `9` | `pinger` | 36 | 36 | 0.986 | 1.000 | **1.000** | 0.990 |

### Pipeline Capabilities Already Implemented

* **Detection:** All 10 labeled objects from `sauvc-v1` V3 (`gate`, `orange_flare`, 3 flare colors, `drum`, 3 golf ball colors, `pinger`).
* **Color Post-Processing (HSV):** Red vs. blue drum classification (`drum_color` + `drum_color_scores`) and red vs. green gate upright strips (`left_side` / `right_side`).
* **Navigation Outputs:** Normalized image-space offsets (`dx`, `dy` in `[-1, +1]`) and `cv2.solvePnP()` 3D pose fields (`offset_x_m`, `offset_y_m`, `distance_z_m`, `yaw_deg`).
* **Service Interface:** FastAPI server with interactive Swagger UI at `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`.

---

## 3. Untrained / Untested Scenarios & Required Actions

| Missing Scenario | Why It Matters | What You Need to Do |
| --- | --- | --- |
| **1. Real Underwater Pool Footage (Domain Shift)** | Training data is 100% synthetic. Real pool tiles, reflections, ripples, bubbles, glare, motion blur, and color cast cause confidence drops and false positives. | Record video with the actual USB underwater camera, extract 200–500 diverse frames, label them, and fine-tune `best.pt` on real + synthetic data (`lr0=0.001`, ~50 epochs). |
| **2. Trained Red vs. Green Gate Markers** | Currently handled via HSV ROI rules; heavy haze or lighting shifts can cause `unknown` outputs. | Label `red_marker` and `green_marker` directly during real pool data collection and fine-tune; keep HSV thresholds as a configurable backup. |
| **3. Heavy Turbidity / Low Visibility & Overcast Water** | `sauvc-v1` covers one pool style and moderate haze; murky water flattens saturation and washes out color. | Mix in `sauvc-synthetic-poolmix-v1` (4,500 imgs) and `sauvc-synthetic-overcast-v1` (5,310 imgs) for robustness, and record murky/shaded real pool footage. |
| **4. Uncalibrated 3D Distance & Yaw** | Currently `camera_calibrated: false`; `distance_z_m` and `yaw_deg` use a guessed ~70° FOV and are approximate only. | Capture 15–20 underwater checkerboard photos, run `calibrate_camera.py` to generate `camera_params.json`, and measure real-world `GATE_WIDTH_M` / `GATE_HEIGHT_M`. |
| **5. Extreme Close-Ups & Partial Cut-Offs** | At < 1 m distance, only part of the gate or drum fits in frame. `solvePnP` requires all 4 corners to remain accurate. | In the API/control layer, fall back from `solvePnP` meters to pure `dx/dy` steering + dead-reckoning when a gate box exceeds ~80% frame width or touches edges. |
| **6. Non-SAUVC Clutter & Hard Negatives** | Pool walls, lane ropes, divers, shadows, and surface reflections were not heavily represented as negative distractors. | Include 15–20% empty pool frames (blank `.txt` label files) during real-data fine-tuning to suppress false positives. |
| **7. Drum Color Edge Cases** | In real water, blue drums can blend into blue pool water and red drums can darken/turn brown past 3–4 m. | Inspect `drum_color_scores` on real pool frames and calibrate `HSV_CONFIG` (`sat_min`, `val_min`, hue ranges) poolside. |

---

## 4. Team Action Plan

### Phase 1: Before Pool Testing

1. Measure physical gate dimensions (center-to-center width and height in meters) and update `GATE_WIDTH_M` and `GATE_HEIGHT_M` in `perception_api.py`.
2. Expose port `8000` on the local network (`ipconfig` + Windows Firewall rule) so the hardware team's ROS 2 / HTTP node can integrate against `POST http://<LAPTOP_IP>:8000/predict`.

### Phase 2: First Pool Session

1. Capture 15–20 underwater photos of a printed 9×6 inner-corner checkerboard using the AUV's actual USB camera.
2. Run `calibrate_camera.py` to generate `camera_params.json` and restart `uvicorn perception_api:app --host 0.0.0.0 --port 8000` (flips `camera_calibrated` to `true`).
3. Record 5–10 minutes of raw underwater video covering all props (gate, flares, drums, balls, pinger) plus empty water/lane ropes.

### Phase 3: Poolside Tuning & Fine-Tuning

1. Extract 1 frame/second using `extract_frames.py` and label 200–500 frames (including 15–20% empty hard negatives) across the 10 classes.
2. Fine-tune from `runs/detect/sauvc_runs/sauvc_yolo11n_10cls_960/weights/best.pt` for 50 epochs (`imgsz=960`, `batch=4`, `lr0=0.001`).
3. Adjust `HSV_CONFIG` in `perception_api.py` using real `drum_color_scores` and gate strip HSV readings, then swap `BEST_PT` to the fine-tuned weights.

---

*Note: `[github.com/Yash22022006-glitch/AUV_v1](https://github.com/Yash22022006-glitch/AUV_v1)` could not be accessed directly during report generation (likely private or restricted). Make the repo public or paste its file tree/README if you want this document cross-checked against the exact repository contents.*
