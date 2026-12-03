"""Generate held-out benchmark audio for a trained Vid2Vibe variant."""

import os
from pathlib import Path
import subprocess
import threading

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-benchmark-generation")
volume = modal.Volume.from_name("vid2vibe-data")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .add_local_file(ROOT / "src/env/linux-cuda/requirements-train.lock.txt",
                    "/tmp/requirements-train.lock.txt", copy=True)
    .run_commands("pip install uv", "uv pip install --system --index-strategy unsafe-best-match "
                  "--extra-index-url https://download.pytorch.org/whl/cu126 "
                  "-r /tmp/requirements-train.lock.txt")
    .add_local_dir(ROOT / "src", "/app/src")
)


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=3600)
def generate(variant: str):
    if variant not in ("d_global", "d_seq", "d_temporal"):
        raise ValueError(f"Unknown variant: {variant}")
    os.environ.update(VID2VIBE_DATA_ROOT="/data", PYTHONUNBUFFERED="1")
    checkpoint = Path("/data/runs") / variant / f"{variant}_modal_s42" / "checkpoints/best.pt"
    config = Path("/data/runs/configs/data_validated.yaml")
    manifest = Path("/data/v2m_train/manifests/vid2vibe_validated/bench.jsonl")
    for path in (checkpoint, config, manifest):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    out = Path("/data/outputs") / f"{variant}_modal_s42" / "bench"
    command = ["python", "-u", "-m", "vid2vibe.inference.generate",
               "--checkpoint", str(checkpoint), "--split", "bench", "--data-config", str(config),
               "--out-dir", str(out), "--device", "cuda"]
    print("Running:", " ".join(command), flush=True)

    stop = threading.Event()

    def periodic():
        while not stop.wait(120):
            try:
                volume.commit()
                count = len(list(out.glob("*.wav"))) if out.exists() else 0
                print(f"Saved generation progress: {count} WAV files", flush=True)
            except Exception as exc:
                print(f"Progress commit failed: {exc}", flush=True)

    worker = threading.Thread(target=periodic, daemon=True)
    worker.start()
    try:
        subprocess.run(command, cwd="/app/src", check=True)
        print(f"Generation completed for {variant}", flush=True)
    finally:
        stop.set()
        worker.join()
        volume.commit()


@app.local_entrypoint()
def main(variant: str = "d_global"):
    if variant not in ("d_global", "d_seq", "d_temporal"):
        raise ValueError("Choose d_global, d_seq, or d_temporal")
    generate.remote(variant)
