import os
from ultralytics import YOLO

if __name__ == "__main__":
    best_pt = os.path.abspath("runs/detect/sauvc_runs/sauvc_yolo11n_10cls_960/weights/best.pt")
    data_yaml = os.path.abspath("sauvc_yolo_10cls/data.yaml")

    model = YOLO(best_pt)
    test_results = model.val(
        data=data_yaml,
        split="test",
        imgsz=960,
        batch=4,
        device=0,
    )

    print(f"\n=== 10-CLASS (960px) TEST SPLIT SUMMARY ===")
    print(f"Overall mAP50:    {test_results.box.map50:.4f}")
    print(f"Overall mAP50-95: {test_results.box.map:.4f}")
    for i, name in model.names.items():
        p, r, map50, map50_95 = test_results.box.class_result(i)
        print(f"Class {i} ({name:12s}) | P: {p:.3f} | R: {r:.3f} | mAP50: {map50:.3f} | mAP50-95: {map50_95:.3f}")
