"""E1: Sync Gain on V2M-bench ground truth versus shifted and mismatched controls.

Protocol: midway_docs/results/E1_PROTOCOL.md (frozen before any benchmark computation).
Run with the project environment from ``src/`` and VID2VIBE_DATA_ROOT set to the scratch
root (see run_e1.sh). Reuses the repository's own functions unchanged:

* cuts:   TransNet V2 JSON files written by ``vid2vibe.data.prepare cuts`` (window-restricted
          with ``evaluation.evaluate.window_cuts``)
* onsets: ``evaluation.metrics.detect_onsets`` on ``evaluation.audio.load_reference_window``
* score:  ``evaluation.sync_gain.sync_gain`` (tau 0.1 s, 1000 shifts, seed 0, >= 5 cuts)
* stats:  ``evaluation.metrics.paired_bootstrap`` / ``summarize``

Writes per-video CSV and onset cache to --out-dir (data root, outside Git) and small
summary CSVs to --summary-dir. Nothing here selects a setting; all settings are frozen.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.metadata as md
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from vid2vibe.data.config import load_data_config
from vid2vibe.data.manifest import read_manifest
from vid2vibe.evaluation.audio import load_reference_window
from vid2vibe.evaluation.evaluate import window_cuts
from vid2vibe.evaluation.metrics import detect_onsets, onset_protocol, paired_bootstrap, summarize
from vid2vibe.evaluation.sync_gain import MIN_CUTS, N_SHIFTS, SEED, SHIFT_MARGIN_S, TAU_S, hit_rate_vs_lag, sync_gain
from vid2vibe.inference.duration import EVAL_WINDOW_SECONDS

L = EVAL_WINDOW_SECONDS
SHIFT_CONTROL_SEED = 1
MISMATCH_SEED = 2
LAGS = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.02), 4)


def derangement(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--summary-dir", type=Path, required=True)
    ap.add_argument("--metrics-dir", type=Path, default=None,
                    help="evaluate.py out-root; if given, cross-check GT gains against ground_truth/per_video.jsonl")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_data_config(None)
    records = read_manifest(cfg.manifests_dir() / "bench.jsonl", split="bench")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cuts and onsets per benchmark window (onsets cached; same detector for every condition)
    onset_cache = args.out_dir / "gt_onsets.json"
    onsets = json.loads(onset_cache.read_text()) if onset_cache.is_file() else {}
    cuts, failures = {}, {}
    for r in records:
        try:
            cuts[r.video_id] = window_cuts(r, cfg)
            if r.video_id not in onsets:
                audio, sr = load_reference_window(r, cfg)
                onsets[r.video_id] = detect_onsets(audio, sr).tolist()
        except Exception as exc:  # recorded, never silently dropped
            failures[r.video_id] = f"{type(exc).__name__}: {exc}"
    onset_cache.write_text(json.dumps(onsets))
    t_onsets = time.time() - t0

    # 2. Conditions
    shift_rng = np.random.default_rng(SHIFT_CONTROL_SEED)
    shift_of = {r.video_id: float(shift_rng.uniform(SHIFT_MARGIN_S, L - SHIFT_MARGIN_S)) for r in records}
    rows = []
    for r in records:
        v = r.video_id
        if v in failures:
            rows.append({"video_id": v, "error": failures[v]})
            continue
        c, o = np.asarray(cuts[v]), np.asarray(onsets[v])
        gt = sync_gain(c, o, L)
        sh = sync_gain((c + shift_of[v]) % L, o, L)
        rows.append({"video_id": v, "crop_id": r.crop_id, "n_cuts": gt.n_cuts, "n_onsets": gt.n_onsets,
                     "onsets_per_s": gt.n_onsets / L, "qualified": gt.qualified,
                     "gt_sync_gain": gt.gain, "gt_raw_hit": gt.raw_hit_rate, "gt_null_mean": gt.null_mean,
                     "shift_s": shift_of[v], "shifted_sync_gain": sh.gain, "shifted_raw_hit": sh.raw_hit_rate,
                     "error": ""})
    qual = [row for row in rows if row.get("qualified")]
    perm = derangement(len(qual), MISMATCH_SEED)
    for k, row in enumerate(qual):
        partner = qual[perm[k]]["video_id"]
        mm = sync_gain(np.asarray(cuts[row["video_id"]]), np.asarray(onsets[partner]), L)
        row.update({"mismatch_music_id": partner, "mismatched_sync_gain": mm.gain, "mismatched_raw_hit": mm.raw_hit_rate,
                    "mismatched_null_mean": mm.null_mean})

    # 3. Per-video CSV (data root)
    fields = ["video_id", "crop_id", "n_cuts", "n_onsets", "onsets_per_s", "qualified", "gt_sync_gain", "gt_raw_hit",
              "gt_null_mean", "shift_s", "shifted_sync_gain", "shifted_raw_hit", "mismatch_music_id",
              "mismatched_sync_gain", "mismatched_raw_hit", "mismatched_null_mean", "error"]
    with (args.out_dir / "e1_per_video.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})

    # 4. Summaries
    def col(name):
        return [row[name] for row in qual]

    summary = []
    for cond, sg, raw in (("ground_truth", "gt_sync_gain", "gt_raw_hit"),
                          ("shifted_control", "shifted_sync_gain", "shifted_raw_hit"),
                          ("mismatched_control", "mismatched_sync_gain", "mismatched_raw_hit")):
        s, rr = summarize(col(sg)), summarize(col(raw))
        summary.append({"condition": cond, "n_windows": s["n"], "sync_gain_mean": s["mean"],
                        "sync_gain_median": s["median"], "sync_gain_std": s["std"],
                        "frac_positive": float(np.mean(np.asarray(col(sg)) > 0)),
                        "raw_hit_mean": rr["mean"]})
    null_gt = summarize(col("gt_null_mean"))
    boot = []
    for name, other in (("ground_truth_minus_shifted", "shifted_sync_gain"),
                        ("ground_truth_minus_mismatched", "mismatched_sync_gain")):
        b = paired_bootstrap(col("gt_sync_gain"), col(other), n_boot=10_000, seed=0)
        boot.append({"contrast": name, **b})
    with (args.summary_dir / "e1_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with (args.summary_dir / "e1_bootstrap.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(boot[0]))
        w.writeheader()
        w.writerows(boot)

    # 5. Small per-window CSV for the figure (no media; IDs + scores only)
    with (args.summary_dir / "e1_windows.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "n_cuts", "gt_sync_gain", "shifted_sync_gain", "mismatched_sync_gain"])
        for row in qual:
            w.writerow([row["video_id"], row["n_cuts"], f"{row['gt_sync_gain']:.6f}",
                        f"{row['shifted_sync_gain']:.6f}", f"{row['mismatched_sync_gain']:.6f}"])

    # 6. Descriptive lag curve (mean raw hit rate vs. cut lag, no wrap-around); not used to set anything
    lag_gt = np.mean([hit_rate_vs_lag(cuts[r["video_id"]], onsets[r["video_id"]], L, LAGS) for r in qual], axis=0)
    lag_mm = np.mean([hit_rate_vs_lag(cuts[r["video_id"]], onsets[r["mismatch_music_id"]], L, LAGS) for r in qual],
                     axis=0)
    with (args.summary_dir / "e1_lag_curve.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lag_s", "gt_mean_hit", "mismatched_mean_hit"])
        for lag, a, b in zip(LAGS, lag_gt, lag_mm):
            w.writerow([f"{lag:.2f}", f"{a:.6f}", f"{b:.6f}"])

    # 7. Cross-check against the repository CLI's ground-truth scores, if available
    crosscheck = None
    if args.metrics_dir is not None:
        pv = args.metrics_dir / "ground_truth" / "per_video.jsonl"
        if pv.is_file():
            cli = {j["video_id"]: j["sync_gain"] for j in map(json.loads, pv.read_text().splitlines()) if j}
            diffs = [abs(cli[r["video_id"]]["gain"] - r["gt_sync_gain"]) for r in qual if r["video_id"] in cli]
            n_qual_cli = sum(1 for v in cli.values() if v["qualified"])
            crosscheck = {"n_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
                          "cli_qualified": n_qual_cli}

    cut_counts = [row["n_cuts"] for row in rows if "n_cuts" in row]
    run = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "n_records": len(records), "n_failed": len(failures), "failures": failures,
        "n_qualified": len(qual), "min_cuts": MIN_CUTS, "tau_s": TAU_S, "n_shifts": N_SHIFTS, "seed": SEED,
        "window_s": L, "shift_control_seed": SHIFT_CONTROL_SEED, "mismatch_seed": MISMATCH_SEED,
        "cuts_per_window": summarize(cut_counts), "windows_with_zero_cuts": int(sum(c == 0 for c in cut_counts)),
        "gt_null_mean": null_gt, "onsets_per_s": summarize([r["onsets_per_s"] for r in qual]),
        "onset_protocol": onset_protocol(), "summary": summary, "bootstrap": boot, "crosscheck_cli": crosscheck,
        "runtime_s": {"onsets": round(t_onsets, 1), "total": round(time.time() - t0, 1)},
        "versions": {p: md.version(p) for p in ("numpy", "librosa", "soxr", "torch", "transnetv2-pytorch")},
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
    }
    (args.out_dir / "e1_run.json").write_text(json.dumps(run, indent=1))
    (args.summary_dir / "e1_run.json").write_text(json.dumps({k: v for k, v in run.items() if k != "failures"} |
                                                              {"failed_ids": sorted(failures)}, indent=1))
    print(json.dumps({k: run[k] for k in ("n_records", "n_failed", "n_qualified", "summary", "bootstrap",
                                          "crosscheck_cli", "runtime_s")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
