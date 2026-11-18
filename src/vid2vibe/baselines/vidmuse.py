"""Run the official VidMuse checkpoint (vendored source in ``VidMuse/``) on the benchmark.

VidMuse needs its own environment (Python 3.9, torch 2.1.0, audiocraft 1.2.0, xformers,
decord); it is invoked as a subprocess and never imported here. Its ``infer.py`` ignores
the ``duration=30`` it passes and generates the full length of each input video at
32 kHz mono, loudness-normalized. So:

* **Common-window protocol** (cross-model comparison): cut each benchmark video to its
  fixed 30 s window (silent, re-encoded), run ``infer.py`` on those clips, then trim to
  the shared 29.954 s evaluation window during scoring.
* **Full-length replication** (VidMuse paper protocol): run ``infer.py`` on the original
  benchmark videos and score them separately; never mix the two protocols.

Commands (from ``src/``)::

    python -m vid2vibe.baselines.vidmuse prepare-windows --out-dir <data_root>/outputs/vidmuse/windows
    python -m vid2vibe.baselines.vidmuse infer --python <vidmuse-env>/bin/python \
        --model-dir <data_root>/checkpoints/vidmuse --video-dir <...>/windows --raw-dir <...>/raw
    python -m vid2vibe.baselines.vidmuse collect --raw-dir <...>/raw --out-dir <data_root>/outputs/vidmuse/bench
    python -m vid2vibe.baselines.vidmuse check-model-dir --model-dir <data_root>/checkpoints/vidmuse
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from ..common.contracts import MissingArtifactError
from ..data.artifacts import save_json
from ..data.config import load_data_config
from ..data.manifest import read_manifest
from ..data.media import cut_video_window, probe, read_wav

REPO_ROOT = Path(__file__).resolve().parents[3]
VIDMUSE_DIR = REPO_ROOT / "VidMuse"
WINDOW_SECONDS = 30.0
REQUIRED_WEIGHTS = ("state_dict.bin", "compression_state_dict.bin")
VIDMUSE_SAMPLE_RATE = 32_000


def upstream_commit() -> str:
    text = (VIDMUSE_DIR / "UPSTREAM_COMMIT.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("Commit") and ":" in line:
            return line.split(":", 1)[1].strip()
    raise MissingArtifactError("VidMuse/UPSTREAM_COMMIT.txt has no commit line")


def check_model_dir(model_dir: Path) -> None:
    missing = [name for name in REQUIRED_WEIGHTS if not (Path(model_dir) / name).is_file()]
    if missing:
        raise MissingArtifactError(
            f"VidMuse weights missing in {model_dir}: {missing}. Download (public, CC-BY-4.0 model card):\n"
            f"  hf download HKUSTAudio/VidMuse state_dict.bin compression_state_dict.bin --local-dir {model_dir}"
        )


def prepare_windows(args) -> int:
    data_cfg = load_data_config(args.data_config)
    records = read_manifest(data_cfg.manifests_dir() / "bench.jsonl", split="bench")
    if args.limit:
        records = records[: args.limit]
    out_dir = Path(args.out_dir)
    made = 0
    for record in records:
        target = out_dir / f"{record.crop_id}.mp4"
        if target.is_file():
            continue
        cut_video_window(data_cfg.resolve(record.video_path), target, start_s=record.crop_start_s,
                         duration_s=WINDOW_SECONDS)
        info = probe(target)
        if info.has_audio or abs(info.duration_s - WINDOW_SECONDS) > 0.1:
            raise RuntimeError(f"{target}: expected a silent {WINDOW_SECONDS}s clip, got {info}")
        made += 1
    save_json(out_dir / "windows.json", {"protocol": "common 30 s window (bench manifest crop start)",
                                          "crops": [r.crop_id for r in records], "window_s": WINDOW_SECONDS})
    print(f"{made} new windows ({len(records)} total) in {out_dir}")
    return 0


def run_infer(args) -> int:
    check_model_dir(args.model_dir)
    infer = VIDMUSE_DIR / "infer.py"
    if not infer.is_file():
        raise MissingArtifactError(f"vendored VidMuse source not found at {VIDMUSE_DIR}")
    work = Path(args.work_dir or Path(args.raw_dir).parent / "vidmuse_work")
    work.mkdir(parents=True, exist_ok=True)  # infer.py writes ./demo_result here, not in the repository
    Path(args.raw_dir).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(VIDMUSE_DIR) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    cmd = [str(args.python), str(infer), "--model_path", str(Path(args.model_dir).resolve()),
           "--video_dir", str(Path(args.video_dir).resolve()), "--output_dir", str(Path(args.raw_dir).resolve()),
           "--topk", "250", "--topp", "0.0", "--temperature", "1.0", "--cfg_coef", "3.0"]
    print("running:", " ".join(cmd))
    start = time.time()
    with (Path(args.raw_dir) / "vidmuse_infer.log").open("a", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    save_json(Path(args.raw_dir) / "vidmuse_run.json", {
        "command": cmd, "returncode": proc.returncode, "seconds": time.time() - start,
        "vidmuse_commit": upstream_commit(), "settings": {"top_k": 250, "top_p": 0.0, "temperature": 1.0,
                                                          "cfg_coef": 3.0},
        "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    })
    print(f"VidMuse exited with {proc.returncode} after {time.time() - start:.0f}s (log: {args.raw_dir}/vidmuse_infer.log)")
    return proc.returncode


def collect(args) -> int:
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for wav in sorted(raw.glob("*_output.wav")):
        name = wav.name[: -len("_output.wav")]
        audio, sr = read_wav(wav)
        if sr != VIDMUSE_SAMPLE_RATE:
            raise RuntimeError(f"{wav}: sample rate {sr}, expected {VIDMUSE_SAMPLE_RATE}")
        shutil.copy2(wav, out / f"{name}.wav")
        rows.append({"name": name, "sample_rate": sr, "channels": int(audio.shape[0]),
                     "seconds": audio.shape[1] / sr})
    save_json(out / "collected.json", {"source": str(raw), "files": rows, "vidmuse_commit": upstream_commit()})
    print(f"collected {len(rows)} VidMuse outputs into {out}")
    return 0 if rows else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vid2vibe.baselines.vidmuse")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare-windows")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-config", type=Path, default=None)
    p.add_argument("--limit", type=int, default=0)
    i = sub.add_parser("infer")
    i.add_argument("--python", type=Path, required=True, help="python of the VidMuse environment")
    i.add_argument("--model-dir", type=Path, required=True)
    i.add_argument("--video-dir", type=Path, required=True)
    i.add_argument("--raw-dir", type=Path, required=True)
    i.add_argument("--work-dir", type=Path, default=None)
    c = sub.add_parser("collect")
    c.add_argument("--raw-dir", type=Path, required=True)
    c.add_argument("--out-dir", type=Path, required=True)
    m = sub.add_parser("check-model-dir")
    m.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare-windows":
        return prepare_windows(args)
    if args.command == "infer":
        return run_infer(args)
    if args.command == "collect":
        return collect(args)
    check_model_dir(args.model_dir)
    print(f"VidMuse weights present in {args.model_dir}; vendored commit {upstream_commit()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
