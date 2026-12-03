"""Prepare training and validation data on a Modal Volume."""

import os
from pathlib import Path
import subprocess
import sys
import threading

import modal

app = modal.App("vid2vibe-prepare")
ROOT = Path(__file__).resolve().parent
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


@app.function(image=image, volumes={"/data": volume}, timeout=3600)
def prepare_manifests():
    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    os.chdir("/app/src")
    sys.path.insert(0, "/app/src")

    from vid2vibe.data.config import load_data_config
    from vid2vibe.data.splits import build_splits, save_splits
    from vid2vibe.data.manifest import (build_train_val_records, manifest_hash,
                                        read_manifest, write_manifest)
    import stable_audio_tools.models.dit
    import vid2vibe.training.train

    cfg = load_data_config()
    plan = build_splits(cfg)
    print("Usable split counts:", plan.counts(), flush=True)
    for warning in plan.warnings[:20]:
        print("WARNING:", warning, flush=True)
    if not plan.train_ids or not plan.validation_ids:
        raise RuntimeError("No usable training or validation videos; not writing splits.")
    try:
        records = build_train_val_records(cfg, plan)
        for split, rows in records.items():
            path = cfg.manifests_dir() / f"{split}.jsonl"
            if path.exists() and manifest_hash(read_manifest(path)) != manifest_hash(rows):
                raise RuntimeError(f"Existing manifest differs; refusing to overwrite: {path}")
        save_splits(plan, cfg.manifests_dir() / "splits.json")
        for split, rows in records.items():
            path = cfg.manifests_dir() / f"{split}.jsonl"
            if not path.exists():
                write_manifest(rows, path)
            print(f"{split}: {len(rows)} crops -> {path}", flush=True)
    finally:
        volume.commit()


@app.function(image=image, volumes={"/data": volume}, timeout=600)
def exclude_broken_validation():
    """Create separate immutable manifests, excluding a verified short video stream."""
    import json
    import yaml

    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    sys.path.insert(0, "/app/src")
    from vid2vibe.data.manifest import manifest_hash, read_manifest, write_manifest

    root = Path("/data")
    source = root / "v2m_train/manifests/vid2vibe"
    target = root / "v2m_train/manifests/vid2vibe_validated"
    config_path = root / "runs/configs/data_validated.yaml"
    train_run = root / "runs/d_global/d_global_modal_s42"
    train_config = root / "runs/configs/d_global_modal_s42.yaml"
    if train_run.exists() or train_config.exists():
        raise RuntimeError("A training run or config already exists; inspect it before changing manifests.")
    video_id = "HgJQ3UZwTrs"
    video = root / "v2m_train/raw/validation" / f"{video_id}.mp4"
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=duration", "-of", "json", str(video)],
                            capture_output=True, text=True, check=True)
    streams = json.loads(result.stdout).get("streams", [])
    if not streams or float(streams[0].get("duration", 0)) >= 30:
        raise RuntimeError("Cannot confirm the reported short video stream; refusing exclusion.")
    train = read_manifest(source / "train.jsonl", split="train")
    val = read_manifest(source / "val.jsonl", split="val")
    removed = [r for r in val if r.video_id == video_id]
    kept = [r for r in val if r.video_id != video_id]
    if not train or not kept or len(removed) != 1 or any(r.video_id == video_id for r in train):
        raise RuntimeError("Unexpected manifest contents; refusing to alter the split.")
    config = yaml.safe_load(Path("/app/src/vid2vibe/data/data_config.yaml").read_text())
    config["derived"]["manifests_dir"] = "v2m_train/manifests/vid2vibe_validated"
    config_text = yaml.safe_dump(config, sort_keys=False)
    for name, rows in (("train", train), ("val", kept)):
        path = target / f"{name}.jsonl"
        if path.exists() and manifest_hash(read_manifest(path)) != manifest_hash(rows):
            raise RuntimeError(f"Existing validated manifest differs: {path}")
    if config_path.exists() and config_path.read_text() != config_text:
        raise RuntimeError(f"Existing data config differs: {config_path}")
    try:
        target.mkdir(parents=True, exist_ok=True)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        for name, rows in (("train", train), ("val", kept)):
            path = target / f"{name}.jsonl"
            if not path.exists():
                write_manifest(rows, path)
        if not config_path.exists():
            config_path.write_text(config_text)
        (target / "exclusions.json").write_text(json.dumps({
            "source": "v2m_train/manifests/vid2vibe/val.jsonl",
            "excluded_validation_video": video_id,
            "video_stream_duration_s": float(streams[0]["duration"]),
            "reason": "video stream is shorter than the 30-second crop",
            "train_records": len(train), "validation_records": len(kept),
        }, indent=2) + "\n")
        print(f"Validated manifests: {len(train)} train, {len(kept)} validation; excluded {video_id}.")
    finally:
        volume.commit()


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=3600)
def prepare_pilot(limit: int):
    if limit < 0:
        raise ValueError("Use 0 for all videos, or a positive limit")
    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    os.environ["HF_HOME"] = "/data/.cache/huggingface"
    os.environ["TORCH_HOME"] = "/data/.cache/torch"
    vae = Path("/data/checkpoints/pretrained/stable-audio-open-1.0")
    for name in ("vae_model.ckpt", "vae_model_config.json"):
        if not (vae / name).is_file():
            raise FileNotFoundError(f"Missing VAE file: {vae / name}")
    try:
        for split in ("train", "val"):
            for stage in ("audio", "stems", "clip", "latents"):
                command = ["python", "-m", "vid2vibe.data.prepare", stage,
                           "--split", split, "--limit", str(limit)]
                data_config = Path("/data/runs/configs/data_validated.yaml")
                if data_config.is_file():
                    command += ["--data-config", str(data_config)]
                if stage in ("stems", "clip", "latents"):
                    command += ["--device", "cuda"]
                print("Running:", " ".join(command), flush=True)
                subprocess.run(command, cwd="/app/src", check=True)
                volume.commit()
    finally:
        volume.commit()


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=3600)
def prepare_temporal():
    """Compute cut, motion, and aligned temporal tracks for the frozen split."""
    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    os.environ["HF_HOME"] = "/data/.cache/huggingface"
    os.environ["TORCH_HOME"] = "/data/.cache/torch"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    data_config = Path("/data/runs/configs/data_validated.yaml")
    if not data_config.is_file():
        raise FileNotFoundError(f"Missing validated data config: {data_config}")
    done = threading.Event()
    lock = threading.Lock()

    def commit():
        with lock:
            volume.commit()

    def save_periodically():
        while not done.wait(120):
            try:
                commit()
                print("Saved preparation progress to the Volume", flush=True)
            except Exception as exc:
                print(f"Progress commit failed: {exc}", flush=True)

    thread = threading.Thread(target=save_periodically, daemon=True)
    thread.start()
    try:
        for split in ("train", "val"):
            for stage in ("cuts", "motion", "tracks"):
                command = ["python", "-u", "-m", "vid2vibe.data.prepare", stage,
                           "--split", split, "--data-config", str(data_config)]
                if stage in ("cuts", "motion"):
                    command += ["--device", "cuda"]
                print("Running:", " ".join(command), flush=True)
                subprocess.run(command, cwd="/app/src", check=True)
                commit()
        print("Temporal preparation completed for train and validation.", flush=True)
    finally:
        done.set()
        thread.join()
        commit()


@app.local_entrypoint()
def main(pilot: bool = False, limit: int = 2, exclude_broken_val: bool = False,
         temporal: bool = False):
    if sum((pilot, exclude_broken_val, temporal)) > 1:
        raise ValueError("Choose one of --pilot, --exclude-broken-val, or --temporal")
    if exclude_broken_val:
        exclude_broken_validation.remote()
    elif temporal:
        prepare_temporal.remote()
    elif pilot:
        prepare_pilot.remote(limit)
    else:
        prepare_manifests.remote()
