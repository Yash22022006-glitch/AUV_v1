import os
import subprocess
from huggingface_hub import snapshot_download

RAW_DIR = os.path.abspath("sauvc_raw")
V3_DIR = os.path.abspath("sauvc_v3")

print("1. Downloading jack-www/sauvc-v1 (revision v3)...")
snapshot_download(
    repo_id="jack-www/sauvc-v1",
    repo_type="dataset",
    revision="v3",
    local_dir=RAW_DIR,
)

print("2. Materializing V3 annotations...")
subprocess.run([
    "python",
    os.path.join(RAW_DIR, "annotations", "v3", "materialize.py"),
    os.path.join(RAW_DIR, "annotations", "v3"),
    RAW_DIR,
    V3_DIR,
], check=True)

print("Done! V3 annotations ready at:", V3_DIR)
