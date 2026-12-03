"""Score generated benchmark audio for synchronization and transition-beat IoU."""

import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-timing-evaluation")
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


@app.function(image=image, volumes={"/data": volume}, cpu=4, memory=8192, timeout=3600)
def score(variant: str):
    if variant not in ("d_global", "d_seq", "d_temporal", "vidmuse"):
        raise ValueError(f"Unknown model: {variant}")
    os.environ.update(VID2VIBE_DATA_ROOT="/data", PYTHONUNBUFFERED="1")
    system = "vidmuse" if variant == "vidmuse" else f"{variant}_modal_s42"
    audio_dir = Path("/data/outputs") / system / "bench"
    config = "/data/runs/configs/data_validated.yaml"
    out = "/data/outputs/metrics_timing"
    command = ["python", "-u", "-m", "vid2vibe.evaluation.evaluate", "score",
               "--system", system, "--audio-dir", str(audio_dir), "--out-root", out,
               "--data-config", config, "--metrics", "sync_gain,transition_beat_iou", "--device", "cpu"]
    print("Running:", " ".join(command), flush=True)
    try:
        subprocess.run(command, cwd="/app/src", check=True)
    finally:
        volume.commit()


@app.function(image=image, volumes={"/data": volume}, cpu=2, memory=4096, timeout=600)
def compare(baseline: bool = False):
    out = "/data/outputs/metrics_timing"
    contrasts = (("d_temporal_modal_s42", "vidmuse"),) if baseline else (
        ("d_temporal_modal_s42", "d_seq_modal_s42"), ("d_seq_modal_s42", "d_global_modal_s42"))
    try:
        for a, b in contrasts:
            command = ["python", "-u", "-m", "vid2vibe.evaluation.evaluate", "compare",
                       "--out-root", out, "--a", a, "--b", b]
            subprocess.run(command, cwd="/app/src", check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(variant: str = "d_global", compare_models: bool = False, compare_baseline: bool = False):
    if compare_models and compare_baseline:
        raise ValueError("Choose a single comparison")
    if compare_models or compare_baseline:
        compare.remote(compare_baseline)
    else:
        score.remote(variant)
