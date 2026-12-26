import glob
import json
import os
import cv2
import numpy as np
from ultralytics import YOLO

BEST_PT = os.path.abspath("runs/detect/sauvc_runs/task1_yolo11n/weights/best.pt")
TEST_IMAGES_DIR = os.path.abspath("sauvc_yolo/images/test")
OUT_DIR = os.path.abspath("runs/detect/marker_test")
os.makedirs(OUT_DIR, exist_ok=True)


def classify_strip_color(bgr_roi):
    """Classify a vertical gate-upright strip as red, green, or unknown using HSV."""
    if bgr_roi.size == 0:
        return "unknown", 0.0, 0.0

    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Ignore very dark or washed-out pixels (helps underwater glare/shadows)
    valid_mask = (s >= 60) & (v >= 50)
    total_pixels = max(bgr_roi.shape[0] * bgr_roi.shape[1], 1)

    # Red wraps around the HSV hue circle
    red_mask = valid_mask & (((h >= 0) & (h <= 12)) | ((h >= 165) & (h <= 180)))
    # Green band (slightly wide to tolerate blue-green underwater color shift)
    green_mask = valid_mask & (h >= 35) & (h <= 90)

    red_ratio = float(np.count_nonzero(red_mask)) / total_pixels
    green_ratio = float(np.count_nonzero(green_mask)) / total_pixels

    min_thresh = 0.02  # At least 2% of the strip must match
    if red_ratio < min_thresh and green_ratio < min_thresh:
        return "unknown", red_ratio, green_ratio
    if red_ratio > green_ratio * 1.2:
        return "red", red_ratio, green_ratio
    if green_ratio > red_ratio * 1.2:
        return "green", red_ratio, green_ratio
    return "unknown", red_ratio, green_ratio


def analyze_frame(model, image_path, conf=0.35):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read {image_path}")

    img_h, img_w = img.shape[:2]
    results = model.predict(img, imgsz=640, conf=conf, device=0, verbose=False)[0]

    observations = {
        "image": os.path.basename(image_path),
        "resolution": [img_w, img_h],
        "gate_detected": False,
        "orange_flare_detected": False,
        "detections": [],
    }

    vis = img.copy()

    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        cls_name = model.names[cls_id]
        confidence = round(float(box.conf[0].item()), 3)
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        # Normalized offset from frame center: -1 (left/top) to +1 (right/bottom)
        dx = round((cx - img_w / 2.0) / (img_w / 2.0), 3)
        dy = round((cy - img_h / 2.0) / (img_h / 2.0), 3)

        det = {
            "class": cls_name,
            "confidence": confidence,
            "bbox_xyxy": [x1, y1, x2, y2],
            "center_px": [round(cx, 1), round(cy, 1)],
            "offset_norm": {"dx": dx, "dy": dy},
        }

        if cls_name == "gate":
            observations["gate_detected"] = True
            bw = max(x2 - x1, 1)
            strip_w = max(int(bw * 0.20), 4)

            left_roi = img[y1:y2, x1 : min(x1 + strip_w, x2)]
            right_roi = img[y1:y2, max(x2 - strip_w, x1) : x2]

            left_color, lr, lg = classify_strip_color(left_roi)
            right_color, rr, rg = classify_strip_color(right_roi)

            det["markers"] = {
                "left_side": left_color,
                "right_side": right_color,
                "left_scores": {"red": round(lr, 3), "green": round(lg, 3)},
                "right_scores": {"red": round(rr, 3), "green": round(rg, 3)},
            }

            # Draw gate box + left/right strips on visualization
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.rectangle(vis, (x1, y1), (x1 + strip_w, y2), (0, 0, 255) if left_color == "red" else (0, 255, 0) if left_color == "green" else (180, 180, 180), 2)
            cv2.rectangle(vis, (x2 - strip_w, y1), (x2, y2), (0, 0, 255) if right_color == "red" else (0, 255, 0) if right_color == "green" else (180, 180, 180), 2)
            label = f"gate {confidence:.2f} | L:{left_color} R:{right_color} dx:{dx:+.2f}"
            cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        elif cls_name == "orange_flare":
            observations["orange_flare_detected"] = True
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(vis, f"orange_flare {confidence:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        else:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(vis, f"{cls_name} {confidence:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        observations["detections"].append(det)

    out_img_path = os.path.join(OUT_DIR, os.path.basename(image_path))
    cv2.imwrite(out_img_path, vis)
    return observations, out_img_path


if __name__ == "__main__":
    model = YOLO(BEST_PT)
    # Grab first 5 test images that actually contain a gate label (class 0)
    sample_images = []
    for lbl_path in sorted(glob.glob(os.path.join("sauvc_yolo/labels/test", "*.txt"))):
        with open(lbl_path, "r") as f:
            if any(line.startswith("0 ") for line in f):
                stem = os.path.splitext(os.path.basename(lbl_path))[0]
                matches = glob.glob(os.path.join(TEST_IMAGES_DIR, f"{stem}.*"))
                if matches:
                    sample_images.append(matches[0])
        if len(sample_images) >= 5:
            break

    print(f"Testing gate marker HSV pipeline on {len(sample_images)} images...\n")
    for img_path in sample_images:
        obs, saved = analyze_frame(model, img_path)
        print(json.dumps(obs, indent=2))
        print(f"Saved visual check -> {saved}\n" + "-" * 50)
