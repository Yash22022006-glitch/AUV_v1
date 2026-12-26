import os
from ultralytics import YOLO

if __name__ == "__main__":
    data_yaml = os.path.abspath("sauvc_yolo/data.yaml")
    model = YOLO("yolo11n.pt")

    model.train(
        data=data_yaml,
        epochs=100,
        imgsz=640,
        batch=8,          # Safe for 4 GB VRAM (drop to 4 if CUDA OOM)
        device=0,
        workers=2,        # Change to 0 if Windows multiprocessing errors occur
        cache=False,      # Keeps RAM usage low
        seed=42,
        patience=20,
        project="sauvc_runs",
        name="task1_yolo11n",
        save=True,
        save_period=5,
        plots=True,
        verbose=True,
    )
