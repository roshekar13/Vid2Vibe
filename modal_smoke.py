"""Validate Vid2Vibe data and run a small GPU smoke test on Modal.

Run from the repository root: modal run modal_smoke.py --help
"""

from pathlib import Path
import os
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-smoke")
volume = modal.Volume.from_name("vid2vibe-data")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .add_local_file(
        ROOT / "src/env/linux-cuda/requirements-train.lock.txt",
        "/tmp/requirements-train.lock.txt",
        copy=True,
    )
    .run_commands(
        "pip install uv",
        "uv pip install --system --index-strategy unsafe-best-match "
        "--extra-index-url https://download.pytorch.org/whl/cu126 "
        "-r /tmp/requirements-train.lock.txt",
    )
    .add_local_dir(ROOT / "src", "/app/src")
)


def execute(*args):
    subprocess.run(["python", "-m", *args], cwd="/app/src", check=True)


@app.function(image=image, volumes={"/data": volume}, timeout=3600)
def check_data(variant: str, limit: int):
    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    for split in ("train", "val"):
        execute("vid2vibe.data.prepare", "verify", "--split", split, "--variant", variant,
                "--limit", str(limit))
    vae = Path("/data/checkpoints/pretrained/stable-audio-open-1.0")
    for name in ("vae_model.ckpt", "vae_model_config.json"):
        path = vae / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing VAE file: {path}")
    print("Data and VAE file checks passed.")


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=3600)
def gpu_smoke(variant: str):
    import torch

    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    assert torch.cuda.is_available(), "CUDA unavailable"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    smoke_dir = Path("/data/runs/_gpu_smoke") / variant
    if smoke_dir.exists():
        raise FileExistsError(f"Refusing to replace previous smoke results: {smoke_dir}")
    try:
        execute("vid2vibe.training.gpu_smoke", "--variant", variant,
                "--crops", "16", "--sample-steps", "2")
    finally:
        volume.commit()


@app.local_entrypoint()
def main(variant: str = "d_global", gpu: bool = False, limit: int = 16):
    if variant not in ("d_global", "d_seq", "d_temporal"):
        raise ValueError("Choose d_global, d_seq, or d_temporal")
    if limit < 0 or (gpu and 0 < limit < 16):
        raise ValueError("Use --limit 0 (all records) or at least 16 for the GPU smoke test")
    check_data.remote(variant, limit)
    if gpu:
        gpu_smoke.remote(variant)
