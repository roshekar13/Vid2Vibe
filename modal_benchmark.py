"""Prepare held-out benchmark manifests and conditioning for all three models."""

import os
from pathlib import Path
import subprocess
import sys
import threading

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-benchmark-prep")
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


@app.function(image=image, volumes={"/data": volume}, timeout=1800)
def make_manifest():
    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    sys.path.insert(0, "/app/src")
    from vid2vibe.data.config import load_data_config
    from vid2vibe.data.manifest import (build_bench_records, check_split_integrity,
                                        manifest_hash, read_manifest, write_manifest)
    from vid2vibe.data.splits import load_splits

    cfg_path = Path("/data/runs/configs/data_validated.yaml")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing data config: {cfg_path}")
    cfg = load_data_config(cfg_path)
    split = load_splits(Path("/data/v2m_train/manifests/vid2vibe/splits.json"))
    bench = build_bench_records(cfg, split)
    if not bench:
        raise RuntimeError("No benchmark records found")
    train = read_manifest(cfg.manifests_dir() / "train.jsonl", split="train")
    val = read_manifest(cfg.manifests_dir() / "val.jsonl", split="val")
    check_split_integrity(train=train, val=val, bench_ids=[r.video_id for r in bench])
    target = cfg.manifests_dir() / "bench.jsonl"
    if target.exists():
        if manifest_hash(read_manifest(target)) != manifest_hash(bench):
            raise RuntimeError(f"Existing benchmark manifest differs: {target}")
    else:
        write_manifest(bench, target)
    volume.commit()
    print(f"Benchmark manifest: {len(bench)} held-out videos. Training split unchanged.", flush=True)


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=3600)
def prepare_features():
    os.environ.update(VID2VIBE_DATA_ROOT="/data", HF_HOME="/data/.cache/huggingface",
                      TORCH_HOME="/data/.cache/torch", PYTHONUNBUFFERED="1",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    config = "/data/runs/configs/data_validated.yaml"
    stop = threading.Event()
    lock = threading.Lock()

    def commit():
        with lock:
            volume.commit()

    def periodic():
        while not stop.wait(120):
            try:
                commit()
                print("Saved benchmark preparation progress", flush=True)
            except Exception as exc:
                print(f"Progress commit failed: {exc}", flush=True)

    worker = threading.Thread(target=periodic, daemon=True)
    worker.start()
    try:
        for stage in ("clip", "cuts", "motion", "tracks"):
            command = ["python", "-u", "-m", "vid2vibe.data.prepare", stage,
                       "--split", "bench", "--data-config", config]
            if stage != "tracks":
                command += ["--device", "cuda"]
            print("Running:", " ".join(command), flush=True)
            subprocess.run(command, cwd="/app/src", check=True)
            commit()
        subprocess.run(["python", "-m", "vid2vibe.data.prepare", "verify", "--split", "bench",
                        "--variant", "d_temporal", "--data-config", config],
                       cwd="/app/src", check=True)
        print("Benchmark preparation completed.", flush=True)
    finally:
        stop.set()
        worker.join()
        commit()


@app.local_entrypoint()
def main():
    make_manifest.remote()
    prepare_features.remote()
