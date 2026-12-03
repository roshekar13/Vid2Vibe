"""Prepare and run the official VidMuse baseline on matched benchmark windows.

Use --stage prepare --limit 3, then --stage generate, before preparing all 300.
Existing outputs are skipped by the upstream inference script.
"""
import json
import os
from pathlib import Path
import subprocess
import threading

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("vid2vibe-vidmuse-baseline")
volume = modal.Volume.from_name("vid2vibe-data")
common = (modal.Image.debian_slim(python_version="3.10")
          .apt_install("git", "ffmpeg", "libsndfile1")
          .add_local_file(ROOT / "src/env/linux-cuda/requirements-train.lock.txt", "/tmp/train.txt", copy=True)
          .run_commands("pip install uv", "uv pip install --system --index-strategy unsafe-best-match "
                        "--extra-index-url https://download.pytorch.org/whl/cu126 -r /tmp/train.txt")
          .add_local_dir(ROOT / "src", "/app/src")
          .add_local_dir(ROOT / "VidMuse", "/app/VidMuse"))
baseline = (modal.Image.debian_slim(python_version="3.10")
            .apt_install("git", "ffmpeg", "libsndfile1", "libgl1", "libglib2.0-0")
            .add_local_file(ROOT / "VidMuse/requirements.txt", "/tmp/vidmuse.txt", copy=True)
            .run_commands("pip install uv", "sed -i 's/^wandb==0.19.7$/wandb==0.16.6/' /tmp/vidmuse.txt", "uv pip install --system --index-strategy unsafe-best-match "
                          "--extra-index-url https://download.pytorch.org/whl/cu118 "
                          "'torch==2.1.0+cu118' 'torchaudio==2.1.0+cu118' "
                          "'torchvision==0.16.0+cu118' 'xformers==0.0.22.post7+cu118' "
                          "'transformers==4.38.2' 'huggingface-hub==0.24.7' "
                          "'gradio==3.36.1' 'gradio-client==0.2.9' 'pydantic<2' 'fastapi==0.99.1' 'setuptools<81' "
                          "-r /tmp/vidmuse.txt")
            .add_local_dir(ROOT / "VidMuse", "/app/VidMuse"))

BASE = Path("/data/outputs/vidmuse")

@app.function(image=common, volumes={"/data": volume}, cpu=4, memory=8192, timeout=3600)
def prepare(limit: int):
    from huggingface_hub import hf_hub_download

    os.environ.update(VID2VIBE_DATA_ROOT="/data", PYTHONPATH="/app/src",
                      HF_HOME="/data/.cache/huggingface", PYTHONUNBUFFERED="1")
    model = Path("/data/checkpoints/vidmuse")
    model.mkdir(parents=True, exist_ok=True)
    for name in ("compression_state_dict.bin", "state_dict.bin"):
        path = model / name
        if not path.is_file() or path.stat().st_size == 0:
            print(f"Downloading {name} from HKUSTAudio/VidMuse", flush=True)
            hf_hub_download(repo_id="HKUSTAudio/VidMuse", filename=name, local_dir=str(model))
            volume.commit()
        print(f"{path}: {path.stat().st_size} bytes", flush=True)
    if (model / "state_dict.bin").stat().st_size < 7_000_000_000:
        raise RuntimeError("VidMuse state_dict.bin is unexpectedly small; inspect the checkpoint before continuing")
    command = ["python", "-u", "-m", "vid2vibe.baselines.vidmuse", "prepare-windows",
               "--data-config", "/data/runs/configs/data_validated.yaml", "--out-dir", str(BASE / "windows"),
               "--limit", str(limit)]
    print("Running:", " ".join(command), flush=True)
    stop = threading.Event()
    def save():
        while not stop.wait(120):
            volume.commit()
            print(f"Saved {len(list((BASE / 'windows').glob('*.mp4')))} prepared windows", flush=True)
    worker = threading.Thread(target=save, daemon=True)
    worker.start()
    try:
        subprocess.run(command, cwd="/app/src", check=True)
        # An interrupted ffmpeg can leave an incomplete temporary clip behind.
        # It must not be interpreted as an extra benchmark video by infer.py.
        for temp_clip in (BASE / "windows").glob("*.tmp.mp4"):
            temp_clip.unlink()
            print(f"Removed incomplete temporary clip: {temp_clip.name}", flush=True)
    finally:
        stop.set()
        worker.join()
        volume.commit()

@app.function(image=baseline, volumes={"/data": volume}, gpu="L40S", cpu=4, memory=24576, timeout=36000)
def generate():
    os.environ.update(PYTHONPATH="/app/VidMuse", PYTHONUNBUFFERED="1", HF_HOME="/data/.cache/huggingface",
                      TORCH_HOME="/data/.cache/torch")
    windows, raw, work = BASE / "windows", BASE / "raw", BASE / "work"
    manifest = windows / "windows.json"
    if not manifest.is_file():
        raise RuntimeError("Window preparation has not completed. Run --stage prepare first.")
    expected = set(json.loads(manifest.read_text())["crops"])
    present = {p.stem for p in windows.glob("*.mp4")}
    if not expected or present != expected:
        raise RuntimeError(f"Prepared videos do not match the manifest: {len(expected - present)} missing, "
                           f"{len(present - expected)} extra. Complete --stage prepare first.")
    raw.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    # VidMuse uses NamedTemporaryFile for WAVs, then renames them to the volume.
    # Put temp files on the same filesystem so that rename does not fail with EXDEV.
    tmp = work / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp)
    subprocess.run(["python", "-c", "import torch, decord, xformers, gradio; "
                    "from demos.VidMuse_app import load_model; "
                    "assert torch.cuda.is_available(); print('Imports OK; GPU:', torch.cuda.get_device_name(0))"],
                   cwd="/app/VidMuse", check=True)
    command = ["python", "-u", "/app/VidMuse/infer.py", "--model_path", "/data/checkpoints/vidmuse",
               "--video_dir", str(windows), "--output_dir", str(raw), "--topk", "250", "--topp", "0.0",
               "--temperature", "1.0", "--cfg_coef", "3.0"]
    stop = threading.Event()
    def save():
        while not stop.wait(120):
            volume.commit()
            print(f"Saved {len(list(raw.glob('*_output.wav')))} generated WAV files", flush=True)
    worker = threading.Thread(target=save, daemon=True)
    worker.start()
    try:
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=str(work), check=True)
    finally:
        stop.set()
        worker.join()
        volume.commit()

@app.function(image=common, volumes={"/data": volume}, cpu=4, memory=8192, timeout=3600)
def collect():
    os.environ.update(VID2VIBE_DATA_ROOT="/data", PYTHONPATH="/app/src")
    windows = {p.stem for p in (BASE / "windows").glob("*.mp4")}
    outputs = {p.name.removesuffix("_output.wav") for p in (BASE / "raw").glob("*_output.wav")}
    if len(windows) != 300 or windows != outputs:
        raise RuntimeError(f"Expected 300 matched windows and WAVs; got {len(windows)} windows, "
                           f"{len(outputs)} WAVs, {len(windows - outputs)} missing. Continue generation first.")
    command = ["python", "-u", "-m", "vid2vibe.baselines.vidmuse", "collect", "--raw-dir", str(BASE / "raw"),
               "--out-dir", str(BASE / "bench")]
    try:
        subprocess.run(command, cwd="/app/src", check=True)
    finally:
        volume.commit()

@app.local_entrypoint()
def main(stage: str = "prepare", limit: int = 3):
    if limit < 0:
        raise ValueError("limit must be nonnegative; 0 means all windows")
    if stage == "prepare":
        prepare.remote(limit)
    elif stage == "generate":
        generate.remote()
    elif stage == "collect":
        collect.remote()
    else:
        raise ValueError("Choose --stage prepare, generate, or collect")
