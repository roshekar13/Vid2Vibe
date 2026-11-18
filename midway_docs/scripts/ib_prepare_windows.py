"""Write the fixed V2M-bench evaluation windows (video and reference audio) for ImageBind.

Project environment, from ``src/``, VID2VIBE_DATA_ROOT = scratch root (see run_e1.sh).
Uses the repository's own window helpers unchanged (the same calls as evaluate.py:96-104):
``cut_video_window`` for the silent [0, 29.954 s) video and ``load_reference_window`` +
``write_wav`` for the reference music. Output goes to the data root, never to Git.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from vid2vibe.data.config import load_data_config
from vid2vibe.data.manifest import read_manifest
from vid2vibe.data.media import cut_video_window, write_wav
from vid2vibe.evaluation.audio import load_reference_window
from vid2vibe.inference.duration import EVAL_WINDOW_SECONDS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_data_config(None)
    records = read_manifest(cfg.manifests_dir() / "bench.jsonl", split="bench")
    t0, failures, index = time.time(), {}, []
    for r in records:
        video = args.out_dir / "video" / f"{r.crop_id}.mp4"
        audio = args.out_dir / "audio" / f"{r.crop_id}.wav"
        try:
            if not video.is_file():
                cut_video_window(cfg.resolve(r.video_path), video, start_s=r.crop_start_s, duration_s=EVAL_WINDOW_SECONDS)
            if not audio.is_file():
                wav, sr = load_reference_window(r, cfg)
                write_wav(audio, wav, sr)
            index.append({"video_id": r.video_id, "crop_id": r.crop_id, "video": str(video), "audio": str(audio)})
        except Exception as exc:
            failures[r.video_id] = f"{type(exc).__name__}: {exc}"
    (args.out_dir / "index.json").write_text(json.dumps({"windows": index, "failures": failures,
                                                         "window_s": EVAL_WINDOW_SECONDS,
                                                         "seconds": round(time.time() - t0, 1)}, indent=1))
    print(f"windows={len(index)} failures={len(failures)} in {time.time() - t0:.1f}s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
