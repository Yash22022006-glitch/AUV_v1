import json
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO

BEST_PT = os.path.abspath("runs/detect/sauvc_runs/sauvc_yolo11n_10cls_960/weights/best.pt")
CALIB_FILE = os.path.abspath("camera_params.json")

# Real-world SAUVC gate dimensions in meters (update after measuring your physical gate)
GATE_WIDTH_M = 1.50
GATE_HEIGHT_M = 1.20
GATE_OBJ_POINTS = np.array([
    [-GATE_WIDTH_M / 2, -GATE_HEIGHT_M / 2, 0.0],
    [ GATE_WIDTH_M / 2, -GATE_HEIGHT_M / 2, 0.0],
    [ GATE_WIDTH_M / 2,  GATE_HEIGHT_M / 2, 0.0],
    [-GATE_WIDTH_M / 2,  GATE_HEIGHT_M / 2, 0.0],
], dtype=np.float32)

# Calibrate these HSV thresholds poolside for your actual USB camera & pool water
HSV_CONFIG = {
    "sat_min": 50,
    "val_min": 40,
    "min_ratio": 0.05,
}

app = FastAPI(title="SAUVC 2027 Perception API", version="1.1")
model = YOLO(BEST_PT)


def get_camera_matrix(img_w, img_h):
    if os.path.exists(CALIB_FILE):
        with open(CALIB_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return (
            np.array(data["camera_matrix"], dtype=np.float64),
            np.array(data["dist_coeffs"], dtype=np.float64),
            True,
        )
    fx = fy = 0.7 * img_w
    K = np.array([[fx, 0.0, img_w / 2.0], [0.0, fy, img_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, np.zeros((5, 1), dtype=np.float64), False


def estimate_gate_pose(x1, y1, x2, y2, K, dist):
    img_pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(GATE_OBJ_POINTS, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    yaw_deg = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
    return {
        "offset_x_m": round(float(tvec[0, 0]), 3),
        "offset_y_m": round(float(tvec[1, 0]), 3),
        "distance_z_m": round(float(tvec[2, 0]), 3),
        "yaw_deg": round(yaw_deg, 2),
    }


def classify_strip_color(bgr_roi):
    if bgr_roi.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    valid = (s >= HSV_CONFIG["sat_min"]) & (v >= HSV_CONFIG["val_min"])
    total = max(bgr_roi.shape[0] * bgr_roi.shape[1], 1)

    red_ratio = float(np.count_nonzero(valid & ((h <= 12) | (h >= 165)))) / total
    green_ratio = float(np.count_nonzero(valid & (h >= 35) & (h <= 90))) / total

    if red_ratio < 0.02 and green_ratio < 0.02:
        return "unknown"
    if red_ratio > green_ratio * 1.2:
        return "red"
    if green_ratio > red_ratio * 1.2:
        return "green"
    return "unknown"


def classify_drum_color(bgr_roi):
    """Classify a cropped drum box as red, blue, or unknown using inner HSV pixels."""
    if bgr_roi.size == 0:
        return "unknown", {"red": 0.0, "blue": 0.0}

    # Crop inner 70% to avoid background pool water leaking around the edges
    rh, rw = bgr_roi.shape[:2]
    if rh > 10 and rw > 10:
        pad_y, pad_x = int(rh * 0.15), int(rw * 0.15)
        bgr_roi = bgr_roi[pad_y:rh - pad_y, pad_x:rw - pad_x]

    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    valid = (s >= HSV_CONFIG["sat_min"]) & (v >= HSV_CONFIG["val_min"])
    total = max(bgr_roi.shape[0] * bgr_roi.shape[1], 1)

    red_ratio = float(np.count_nonzero(valid & ((h <= 15) | (h >= 160)))) / total
    blue_ratio = float(np.count_nonzero(valid & (h >= 95) & (h <= 135))) / total
    scores = {"red": round(red_ratio, 3), "blue": round(blue_ratio, 3)}

    if red_ratio < HSV_CONFIG["min_ratio"] and blue_ratio < HSV_CONFIG["min_ratio"]:
        return "unknown", scores
    if red_ratio > blue_ratio * 1.2:
        return "red", scores
    if blue_ratio > red_ratio * 1.2:
        return "blue", scores
    return "unknown", scores


@app.get("/health")
def health():
    return {"status": "ok", "model": os.path.basename(BEST_PT), "classes": model.names}


@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = 0.35):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"error": "Invalid image"}

    img_h, img_w = img.shape[:2]
    K, dist, is_calibrated = get_camera_matrix(img_w, img_h)
    results = model.predict(img, imgsz=960, conf=conf, device=0, verbose=False)[0]

    response = {
        "resolution": [img_w, img_h],
        "camera_calibrated": is_calibrated,
        "gate_detected": False,
        "orange_flare_detected": False,
        "detections": [],
    }

    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        cls_name = model.names[cls_id]
        confidence = round(float(box.conf[0].item()), 3)
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)

        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        det = {
            "class": cls_name,
            "confidence": confidence,
            "bbox_xyxy": [x1, y1, x2, y2],
            "center_px": [round(cx, 1), round(cy, 1)],
            "offset_norm": {
                "dx": round((cx - img_w / 2.0) / (img_w / 2.0), 3),
                "dy": round((cy - img_h / 2.0) / (img_h / 2.0), 3),
            },
        }

        if cls_name == "gate":
            response["gate_detected"] = True
            det["pose_3d_est"] = estimate_gate_pose(x1, y1, x2, y2, K, dist)
            strip_w = max(int((x2 - x1) * 0.20), 4)
            det["markers"] = {
                "left_side": classify_strip_color(img[y1:y2, x1:min(x1 + strip_w, x2)]),
                "right_side": classify_strip_color(img[y1:y2, max(x2 - strip_w, x1):x2]),
            }
        elif cls_name == "drum":
            color, scores = classify_drum_color(img[y1:y2, x1:x2])
            det["drum_color"] = color
            det["drum_color_scores"] = scores
        elif cls_name == "orange_flare":
            response["orange_flare_detected"] = True

        response["detections"].append(det)

    return response
