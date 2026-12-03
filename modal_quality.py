"""Score benchmark audio quality (FAD) and semantic fit (ImageBind) on Modal."""

import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-quality-evaluation")
volume = modal.Volume.from_name("vid2vibe-data")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .add_local_file(ROOT / "src/env/linux-cuda/requirements-train.lock.txt",
                    "/tmp/requirements-train.lock.txt", copy=True)
    .run_commands("pip install uv", "uv pip install --system --index-strategy unsafe-best-match "
                  "--extra-index-url https://download.pytorch.org/whl/cu126 "
                  "-r /tmp/requirements-train.lock.txt")
    .run_commands("uv pip install --system --no-deps decord==0.6.0")
    .add_local_dir(ROOT / "src", "/app/src")
)


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", cpu=4, memory=16384, timeout=3600)
def score(system: str, full: bool):
    allowed = ("ground_truth", "d_global", "d_seq", "d_temporal", "vidmuse")
    if system not in allowed:
        raise ValueError(f"Choose a system from {allowed}")
    os.environ.update(VID2VIBE_DATA_ROOT="/data", PYTHONUNBUFFERED="1",
                      HF_HOME="/data/.cache/huggingface", TORCH_HOME="/data/.cache/torch",
                      PYTHONPATH="/app/src")
    name = system if system in ("ground_truth", "vidmuse") else f"{system}_modal_s42"
    out = Path("/data/outputs/metrics_quality" if full else "/data/outputs/metrics_quality_pilot")
    config = "/data/runs/configs/data_validated.yaml"
    cache = Path("/data/.cache/imagebind-work")
    cache.mkdir(parents=True, exist_ok=True)
    if system != "ground_truth" and not (out / "ground_truth/vggish_embeddings.npz").is_file():
        raise FileNotFoundError("Score ground_truth first with the same --full setting")
    command = ["python", "-u", "-m", "vid2vibe.evaluation.evaluate", "score", "--system", name,
               "--metrics", "fad,imagebind", "--out-root", str(out), "--data-config", config,
               "--device", "cuda"]
    if system != "ground_truth":
        command += ["--audio-dir", str(Path("/data/outputs") / name / "bench")]
    if not full:
        command += ["--limit", "3"]
    print("Running:", " ".join(command), flush=True)
    try:
        subprocess.run(command, cwd=str(cache), check=True)
    finally:
        volume.commit()


@app.function(image=image, volumes={"/data": volume}, cpu=4, memory=8192, timeout=3600)
def compare_quality(baseline: bool = False):
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    out = "/data/outputs/metrics_quality"
    systems = ("ground_truth", "d_global_modal_s42", "d_seq_modal_s42", "d_temporal_modal_s42")
    if baseline:
        systems += ("vidmuse",)
    for system in systems:
        root = Path(out) / system
        if not (root / "vggish_embeddings.npz").is_file():
            raise FileNotFoundError(f"Missing full benchmark embeddings for {system}: {root}")
        if system != "ground_truth" and not (root / "per_video.jsonl").is_file():
            raise FileNotFoundError(f"Missing per-video scores for {system}: {root}")
    try:
        contrasts = (("d_temporal_modal_s42", "vidmuse"),) if baseline else (
            ("d_temporal_modal_s42", "d_seq_modal_s42"), ("d_seq_modal_s42", "d_global_modal_s42"))
        for a, b in contrasts:
            subprocess.run(["python", "-u", "-m", "vid2vibe.evaluation.evaluate", "compare",
                            "--out-root", out, "--a", a, "--b", b], cwd="/app/src", check=True)
            volume.commit()
    finally:
        volume.commit()


@app.function(image=image, volumes={"/data": volume}, cpu=4, memory=8192, timeout=3600)
def non_degradation():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    try:
        subprocess.run(["python", "-u", "-m", "vid2vibe.evaluation.non_degradation",
                        "--out-root", "/data/outputs/metrics_quality"], cwd="/app/src", check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(system: str = "ground_truth", full: bool = False, compare_models: bool = False,
         non_degradation_check: bool = False, compare_baseline: bool = False):
    if sum((compare_models, non_degradation_check, compare_baseline)) > 1:
        raise ValueError("Choose a single comparison")
    if non_degradation_check:
        non_degradation.remote()
    elif compare_models or compare_baseline:
        if not full:
            raise ValueError("Comparisons require full benchmark scores: pass --full --compare-models")
        compare_quality.remote(compare_baseline)
    else:
        score.remote(system, full)
