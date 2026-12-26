import glob
import json
import os
import cv2
import numpy as np
from ultralytics import YOLO

BEST_PT = os.path.abspath("runs/detect/sauvc_runs/task1_yolo11n_5cls_960-2/weights/best.pt")
CALIB_FILE = os.path.abspath("camera_params.json")

# Real-world SAUVC gate dimensions in meters (update after measuring your actual gate)
GATE_WIDTH_M = 1.50
GATE_HEIGHT_M = 1.20

# 3D coordinates of the 4 gate corners (center of gate = origin)
GATE_OBJ_POINTS = np.array([
    [-GATE_WIDTH_M / 2, -GATE_HEIGHT_M / 2, 0.0],  # top-left
    [ GATE_WIDTH_M / 2, -GATE_HEIGHT_M / 2, 0.0],  # top-right
    [ GATE_WIDTH_M / 2,  GATE_HEIGHT_M / 2, 0.0],  # bottom-right
    [-GATE_WIDTH_M / 2,  GATE_HEIGHT_M / 2, 0.0],  # bottom-left
], dtype=np.float32)


def get_camera_matrix(img_w, img_h):
    """Load calibrated intrinsics from camera_params.json, or fallback to approximate pinhole K."""
    if os.path.exists(CALIB_FILE):
        with open(CALIB_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        K = np.array(data["camera_matrix"], dtype=np.float64)
        dist = np.array(data["dist_coeffs"], dtype=np.float64)
        return K, dist, True

    # Approximate fallback (assumes ~70 deg horizontal FOV) ONLY until you calibrate the real camera
    fx = fy = 0.7 * img_w
    K = np.array([
        [fx, 0.0, img_w / 2.0],
        [0.0, fy, img_h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.zeros((5, 1), dtype=np.float64)
    return K, dist, False


def estimate_gate_pose(x1, y1, x2, y2, K, dist):
    """Estimate 3D distance (m) and yaw angle (deg) from gate bounding box corners via solvePnP."""
    img_points = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
    ], dtype=np.float32)

    ok, rvec, tvec = cv2.solvePnP(
        GATE_OBJ_POINTS, img_points, K, dist, flags=cv2.SOLVEPNP_IPPE
    )
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    # Yaw angle (degrees) around vertical Y axis
    yaw_deg = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
    return {
        "offset_x_m": round(float(tvec[0, 0]), 3),
        "offset_y_m": round(float(tvec[1, 0]), 3),
        "distance_z_m": round(float(tvec[2, 0]), 3),
        "yaw_deg": round(yaw_deg, 2),
    }


def analyze_frame_3d(model, image_path, conf=0.35):
    img = cv2.imread(image_path)
    img_h, img_w = img.shape[:2]
    K, dist, is_calibrated = get_camera_matrix(img_w, img_h)

    results = model.predict(img, imgsz=960, conf=conf, device=0, verbose=False)[0]
    output = {
        "image": os.path.basename(image_path),
        "camera_calibrated": is_calibrated,
        "gate_detected": False,
        "orange_flare_detected": False,
        "detections": [],
    }

    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        cls_name = model.names[cls_id]
        confidence = round(float(box.conf[0].item()), 3)
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        det = {
            "class": cls_name,
            "confidence": confidence,
            "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
            "offset_norm": {
                "dx": round((cx - img_w / 2.0) / (img_w / 2.0), 3),
                "dy": round((cy - img_h / 2.0) / (img_h / 2.0), 3),
            },
        }

        if cls_name == "gate":
            output["gate_detected"] = True
            det["pose_3d_est"] = estimate_gate_pose(x1, y1, x2, y2, K, dist)
        elif cls_name == "orange_flare":
            output["orange_flare_detected"] = True

        output["detections"].append(det)

    return output


if __name__ == "__main__":
    model = YOLO(BEST_PT)
    sample = "sauvc_yolo_5cls/images/test/layout_004__layout_004_view_00__light_0_haze_0.png"
    res = analyze_frame_3d(model, sample)
    print(json.dumps(res, indent=2))
