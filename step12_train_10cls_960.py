import os
from ultralytics import YOLO

if __name__ == "__main__":
    data_yaml = os.path.abspath("sauvc_yolo_10cls/data.yaml")
    model = YOLO("yolo11n.pt")

    model.train(
        data=data_yaml,
        epochs=100,
        imgsz=960,        # Preserves thin flares, small golf balls, and pingers
        batch=4,          # Safe for 4 GB VRAM at 960px (drop to 2 if OOM)
        device=0,
        workers=2,        # Change to 0 if Windows multiprocessing errors occur
        cache=False,
        seed=42,
        patience=20,
        project="sauvc_runs",
        name="sauvc_yolo11n_10cls_960",
        save=True,
        save_period=5,
        plots=True,
        verbose=True,
    )
