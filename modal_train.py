"""Run or resume a Vid2Vibe training variant on Modal."""

import os
from pathlib import Path
import subprocess
import threading

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-train")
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


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=3600)
def train(resume: bool, max_steps: int, variant: str):
    import yaml

    os.environ["VID2VIBE_DATA_ROOT"] = "/data"
    os.environ["PYTHONUNBUFFERED"] = "1"
    if variant not in ("d_global", "d_seq", "d_temporal"):
        raise ValueError(f"Unknown variant: {variant}")
    run_name = f"{variant}_modal_s42"
    run = Path("/data/runs") / variant / run_name
    config_path = Path("/data/runs/configs") / f"{run_name}.yaml"
    data_config = Path("/data/runs/configs/data_validated.yaml")
    data_args = ["--data-config", str(data_config)] if data_config.is_file() else []
    if resume:
        if not config_path.is_file() or not (run / "checkpoints/latest.json").is_file():
            raise RuntimeError("Cannot resume: existing config or latest checkpoint is missing")
    else:
        if run.exists() or config_path.exists():
            raise FileExistsError("Run or config already exists. Inspect it before using --resume.")

    for split in ("train", "val"):
        subprocess.run(["python", "-m", "vid2vibe.data.prepare", "verify", "--split", split,
                        "--variant", variant, *data_args], cwd="/app/src", check=True)

    if not resume:
        cfg = yaml.safe_load(Path("/app/src/vid2vibe/training/train_config.yaml").read_text())
        if data_args:
            cfg["data"]["train_manifest"] = "v2m_train/manifests/vid2vibe_validated/train.jsonl"
            cfg["data"]["val_manifest"] = "v2m_train/manifests/vid2vibe_validated/val.jsonl"
        cfg["checkpoint"]["every_steps"] = 25
        cfg["validation"]["every_steps"] = 100
        cfg["logging"]["every_steps"] = 5
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        volume.commit()

    stop = threading.Event()

    def save_volume():
        while not stop.wait(120):
            try:
                volume.commit()
                print("Volume checkpoint committed", flush=True)
            except Exception as exc:
                print(f"Volume commit failed: {exc}", flush=True)

    worker = threading.Thread(target=save_volume, daemon=True)
    worker.start()
    command = ["python", "-u", "-m", "vid2vibe.training.train", "--variant", variant,
               "--run-name", run_name, "--train-config", str(config_path),
               "--max-steps", str(max_steps), *data_args]
    if resume:
        command.append("--resume")
    try:
        subprocess.run(command, cwd="/app/src", check=True)
    finally:
        stop.set()
        worker.join()
        volume.commit()


@app.local_entrypoint()
def main(resume: bool = False, max_steps: int = 1000, variant: str = "d_global"):
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if variant not in ("d_global", "d_seq", "d_temporal"):
        raise ValueError("Choose d_global, d_seq, or d_temporal")
    train.remote(resume, max_steps, variant)
