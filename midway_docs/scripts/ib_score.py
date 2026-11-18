"""ImageBind reference rows on V2M-bench: ground-truth music vs. mismatched music.

Run with the separate ImageBind environment from a working directory outside the repo
(ImageBind caches its checkpoint in ./.checkpoints). Protocol: E1_PROTOCOL.md, Addendum A.
The score is the same computation as the repository's ``ImageBindScorer.score``
(src/vid2vibe/evaluation/metrics.py:128-133): cosine similarity between the ImageBind vision
embedding of the video window and the audio embedding of the music window. Embeddings are
computed once per window and reused, because ImageBind embeds each modality independently.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata as md
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

MISMATCH_SEED = 3


def derangement(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def bootstrap(diff: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n": int(diff.size), "mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "ci": 0.95, "n_boot": n_boot, "excludes_zero": bool(lo > 0 or hi < 0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=Path, required=True, help="index.json from ib_prepare_windows.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--summary-dir", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from imagebind import data
    from imagebind.models import imagebind_model
    from imagebind.models.imagebind_model import ModalityType as M

    windows = json.loads(args.windows.read_text())["windows"]
    if args.limit:
        windows = windows[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "ib_embeddings.npz"
    cache = dict(np.load(cache_path)) if cache_path.is_file() else {}
    t0 = time.time()
    model = imagebind_model.imagebind_huge(pretrained=True).eval().to(args.device)
    t_load = time.time() - t0
    t1 = time.time()
    for k, w in enumerate(windows):
        kv, ka = f"v__{w['crop_id']}", f"a__{w['crop_id']}"
        if kv in cache and ka in cache:
            continue
        with torch.no_grad():
            emb = model({M.VISION: data.load_and_transform_video_data([w["video"]], args.device),
                         M.AUDIO: data.load_and_transform_audio_data([w["audio"]], args.device)})
        cache[kv] = emb[M.VISION][0].float().cpu().numpy()
        cache[ka] = emb[M.AUDIO][0].float().cpu().numpy()
        if (k + 1) % 25 == 0:
            np.savez(cache_path, **cache)
            print(f"{k + 1}/{len(windows)} {time.time() - t1:.0f}s", flush=True)
    np.savez(cache_path, **cache)
    t_embed = time.time() - t1

    def cos(v: np.ndarray, a: np.ndarray) -> float:
        return float(torch.nn.functional.cosine_similarity(torch.from_numpy(v)[None], torch.from_numpy(a)[None],
                                                           dim=1, eps=1e-6)[0])

    perm = derangement(len(windows), MISMATCH_SEED)
    rows = []
    for k, w in enumerate(windows):
        partner = windows[perm[k]]
        v = cache[f"v__{w['crop_id']}"]
        rows.append({"video_id": w["video_id"], "crop_id": w["crop_id"],
                     "gt_imagebind": cos(v, cache[f"a__{w['crop_id']}"]),
                     "mismatch_music_id": partner["video_id"],
                     "mismatched_imagebind": cos(v, cache[f"a__{partner['crop_id']}"])})
    with (args.out_dir / "imagebind_per_video.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    gt = np.array([r["gt_imagebind"] for r in rows])
    mm = np.array([r["mismatched_imagebind"] for r in rows])
    summary = [{"condition": "ground_truth", "n_windows": int(gt.size), "imagebind_mean": float(gt.mean()),
                "imagebind_median": float(np.median(gt)), "imagebind_std": float(gt.std(ddof=1))},
               {"condition": "mismatched_ground_truth", "n_windows": int(mm.size), "imagebind_mean": float(mm.mean()),
                "imagebind_median": float(np.median(mm)), "imagebind_std": float(mm.std(ddof=1))}]
    boot = bootstrap(gt - mm)
    with (args.summary_dir / "imagebind_reference.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)
    run = {"n_windows": len(rows), "mismatch_seed": MISMATCH_SEED, "summary": summary,
           "bootstrap_gt_minus_mismatched": boot, "device": args.device,
           "runtime_s": {"model_load": round(t_load, 1), "embed": round(t_embed, 1)},
           "versions": {p: md.version(p) for p in ("torch", "torchvision", "torchaudio", "imagebind", "pytorchvideo",
                                                   "timm", "eva-decord")},
           "imagebind_commit": "53680b02d7e37b19b124fa37bae4b6c98c38f5be",
           "python": sys.version.split()[0], "platform": platform.platform()}
    (args.out_dir / "imagebind_run.json").write_text(json.dumps(run, indent=1))
    (args.summary_dir / "imagebind_run.json").write_text(json.dumps(run, indent=1))
    print(json.dumps({k: run[k] for k in ("n_windows", "summary", "bootstrap_gt_minus_mismatched", "runtime_s")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
