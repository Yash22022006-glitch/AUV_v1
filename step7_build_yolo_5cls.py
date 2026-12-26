import glob
import json
import os
import shutil
from collections import Counter

RAW_DIR = os.path.abspath("sauvc_raw")
V3_DIR = os.path.abspath(os.path.join("sauvc_raw", "annotations", "v3"))
YOLO_ROOT = os.path.abspath("sauvc_yolo_5cls")

coco_path = os.path.join(V3_DIR, "annotations.json")
with open(coco_path, "r", encoding="utf-8") as f:
    coco = json.load(f)
coco_by_id = {ann["id"]: ann for ann in coco["annotations"]}

for split in ("train", "val", "test"):
    os.makedirs(os.path.join(YOLO_ROOT, "images", split), exist_ok=True)
    os.makedirs(os.path.join(YOLO_ROOT, "labels", split), exist_ok=True)

def map_class(category, object_id):
    if category == "gate":
        return 0  # gate
    if category == "marker" and object_id == "orange_flare":
        return 1  # orange_flare
    if category == "flare":
        oid = str(object_id)
        if oid == "flare_red/Body":
            return 2  # flare_red
        if oid == "flare_blue/Body":
            return 3  # flare_blue
        if oid == "flare_yellow/Body":
            return 4  # flare_yellow
    return None

class_counts = Counter()
unmapped_flares = Counter()
missing_ids = 0
invalid_labels = 0

with open(os.path.join(RAW_DIR, "metadata.jsonl"), "r", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        split = "val" if rec["split"] == "validation" else rec["split"]
        w, h = rec["width"], rec["height"]

        src_img = os.path.join(RAW_DIR, rec["file_name"])
        img_name = os.path.basename(rec["file_name"])
        stem = os.path.splitext(img_name)[0]

        dst_img = os.path.join(YOLO_ROOT, "images", split, img_name)
        dst_lbl = os.path.join(YOLO_ROOT, "labels", split, f"{stem}.txt")

        if not os.path.exists(dst_img):
            try:
                os.link(src_img, dst_img)
            except OSError:
                shutil.copy2(src_img, dst_img)

        objs = rec.get("objects", {})
        lines = []
        for aid, oid, cat in zip(
            objs.get("annotation_id", []),
            objs.get("object_id", []),
            objs.get("category", []),
        ):
            cls_id = map_class(cat, oid)
            if cls_id is None:
                if cat == "flare":
                    unmapped_flares[str(oid)] += 1
                continue
            ann = coco_by_id.get(aid)
            if ann is None:
                missing_ids += 1
                continue

            bx, by, bw, bh = ann["bbox"]
            xc = (bx + bw / 2.0) / w
            yc = (by + bh / 2.0) / h
            nw, nh = bw / w, bh / h

            if 0 <= xc <= 1 and 0 <= yc <= 1 and 0 < nw <= 1 and 0 < nh <= 1:
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                class_counts[cls_id] += 1
            else:
                invalid_labels += 1

        with open(dst_lbl, "w", encoding="utf-8") as lf:
            lf.write("\n".join(lines))

yolo_root_yaml = YOLO_ROOT.replace("\\", "/")
yaml_content = f"""path: {yolo_root_yaml}
train: images/train
val: images/val
test: images/test

names:
  0: gate
  1: orange_flare
  2: flare_red
  3: flare_blue
  4: flare_yellow
"""
with open(os.path.join(YOLO_ROOT, "data.yaml"), "w", encoding="utf-8") as yf:
    yf.write(yaml_content)

print("\n=== 5-CLASS VERIFICATION ===")
for split in ("train", "val", "test"):
    imgs = len(glob.glob(os.path.join(YOLO_ROOT, "images", split, "*")))
    lbls = len(glob.glob(os.path.join(YOLO_ROOT, "labels", split, "*.txt")))
    print(f"{split.upper()} Images: {imgs} Labels: {lbls}")

print("\nClass counts:", dict(sorted(class_counts.items())))
if unmapped_flares:
    print("Unmapped flare object_ids:", dict(unmapped_flares))
print("Missing V3 annotation IDs skipped:", missing_ids)
print("Invalid labels:", invalid_labels)
print("data.yaml written to:", os.path.join(YOLO_ROOT, "data.yaml"))
