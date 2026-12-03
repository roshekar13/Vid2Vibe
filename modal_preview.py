"""Generate a small validation-set preview from the trained D-Global model."""

import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-preview")
volume = modal.Volume.from_name("vid2vibe-data")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .add_local_file(ROOT / "src/env/linux-cuda/requirements-train.lock.txt",
                    "/tmp/requirements-train.lock.txt", copy=True)
    .run_commands(
        "pip install uv",
        "uv pip install --system --index-strategy unsafe-best-match "
        "--extra-index-url https://download.pytorch.org/whl/cu126 "
        "-r /tmp/requirements-train.lock.txt",
    )
    .add_local_dir(ROOT / "src", "/app/src")
)


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=1800)
def generate(limit: int):
    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    os.environ["PYTHONUNBUFFERED"] = "1"
    checkpoint = Path("/data/runs/d_global/d_global_modal_s42/checkpoints/best.pt")
    data_config = Path("/data/runs/configs/data_validated.yaml")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing best checkpoint: {checkpoint}")
    if not data_config.is_file():
        raise FileNotFoundError(f"Missing validated data config: {data_config}")
    command = ["python", "-u", "-m", "vid2vibe.inference.generate",
               "--checkpoint", str(checkpoint), "--split", "val", "--limit", str(limit),
               "--data-config", str(data_config), "--device", "cuda",
               "--out-dir", "/data/outputs/d_global_modal_s42/val_preview"]
    try:
        subprocess.run(command, cwd="/app/src", check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(limit: int = 3):
    if not 1 <= limit <= 10:
        raise ValueError("Preview limit must be between 1 and 10")
    generate.remote(limit)
