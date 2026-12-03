"""Score one system on the fixed benchmark windows, or compare two scored systems.

    # ground truth (reference music) first: it also caches the reference embeddings
    python -m vid2vibe.evaluation.evaluate score --system ground_truth --out-root <data_root>/outputs/metrics
    python -m vid2vibe.evaluation.evaluate score --system d_temporal_s42 \
        --audio-dir <data_root>/outputs/d_temporal_s42/bench --out-root <data_root>/outputs/metrics
    python -m vid2vibe.evaluation.evaluate score --system vidmuse --audio-dir <data_root>/outputs/vidmuse/bench ...
    python -m vid2vibe.evaluation.evaluate compare --out-root ... --a d_temporal_s42 --b d_seq_s42

Every system goes through the same preprocessing (``evaluation.audio``), the same cut
files (TransNet V2 outputs from data preparation), the same onset detector, the same
VGGish and ImageBind settings, and the same seeds. Per-video scores are written before
any aggregate. Missing outputs fail the run unless ``--allow-missing`` is passed; the
evaluated subset is then recorded explicitly.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..data.artifacts import artifact_relpath, load_json, save_json
from ..data.config import DataConfig, load_data_config
from ..data.manifest import ManifestRecord, read_manifest
from ..data.media import cut_video_window, write_wav
from ..inference.duration import EVAL_WINDOW_SECONDS
from .audio import LOUDNESS_POLICY, find_system_file, load_reference_window, load_system_window
from .metrics import (
    ImageBindScorer,
    VGGishEmbedder,
    bootstrap_fad_difference,
    detect_onsets,
    fad_from_embeddings,
    onset_protocol,
    paired_bootstrap,
    summarize,
)
from .sync_gain import MIN_CUTS, N_SHIFTS, SEED, TAU_S, sync_gain
from .transition_beat import TOLERANCE_S, beat_protocol, detect_beats, transition_beat_iou

GROUND_TRUTH = "ground_truth"
METRICS = ("sync_gain", "fad", "imagebind", "transition_beat_iou")


def window_cuts(record: ManifestRecord, data_cfg: DataConfig) -> List[float]:
    path = data_cfg.derived_root("bench") / artifact_relpath("cuts", record.video_id)
    cuts = load_json(path)["cut_times_s"]
    return [c - record.crop_start_s for c in cuts if record.crop_start_s <= c < record.crop_start_s + EVAL_WINDOW_SECONDS]


def score_system(args) -> int:
    data_cfg = load_data_config(args.data_config)
    records = read_manifest(data_cfg.manifests_dir() / "bench.jsonl", split="bench")
    if args.limit:
        records = records[: args.limit]
    metrics = [m for m in args.metrics.split(",") if m]
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise SystemExit(f"unknown metrics {sorted(unknown)}")
    out = Path(args.out_root) / args.system
    out.mkdir(parents=True, exist_ok=True)

    # Resolve audio for every record
    sources: Dict[str, Optional[Path]] = {}
    for record in records:
        sources[record.crop_id] = None if args.system == GROUND_TRUTH else find_system_file(Path(args.audio_dir), record)
    missing = [cid for cid, path in sources.items() if args.system != GROUND_TRUTH and path is None]
    if missing and not args.allow_missing:
        print(f"{len(missing)} of {len(records)} outputs missing (e.g. {missing[:3]}); pass --allow-missing "
              "to score the common subset")
        return 1
    records = [r for r in records if r.crop_id not in missing]

    embedder = VGGishEmbedder() if "fad" in metrics else None
    scorer = ImageBindScorer(device=args.device) if "imagebind" in metrics else None
    per_video: List[dict] = []
    embeddings: Dict[str, np.ndarray] = {}
    for record in records:
        if args.system == GROUND_TRUTH:
            audio, sr = load_reference_window(record, data_cfg)
        else:
            audio, sr = load_system_window(sources[record.crop_id])
        row = {"crop_id": record.crop_id, "video_id": record.video_id, "crop_start_s": record.crop_start_s,
               "source": str(sources[record.crop_id] or record.audio_path), "sample_rate": sr,
               "channels": int(audio.shape[0])}
        cuts = window_cuts(record, data_cfg) if {"sync_gain", "transition_beat_iou"} & set(metrics) else None
        if "sync_gain" in metrics:
            result = sync_gain(cuts, detect_onsets(audio, sr), EVAL_WINDOW_SECONDS)
            row["sync_gain"] = result.as_dict()
        if "transition_beat_iou" in metrics:
            row["transition_beat_iou"] = transition_beat_iou(cuts, detect_beats(audio, sr), EVAL_WINDOW_SECONDS)
        if embedder is not None:
            embeddings[record.crop_id] = embedder.embed(audio, sr)
        if scorer is not None:
            cache = Path(args.out_root) / "_cache"
            video = cache / "video_windows" / f"{record.crop_id}.mp4"
            if not video.is_file():
                cut_video_window(data_cfg.resolve(record.video_path), video, start_s=record.crop_start_s,
                                 duration_s=EVAL_WINDOW_SECONDS)
            wav = cache / "audio_windows" / args.system / f"{record.crop_id}.wav"
            write_wav(wav, audio, sr)
            row["imagebind"] = scorer.score(str(video), str(wav))
        per_video.append(row)
        if len(per_video) % 25 == 0:
            print(f"[{args.system}] scored {len(per_video)}/{len(records)} windows", flush=True)

    with (out / "per_video.jsonl").open("w", encoding="utf-8") as handle:
        for row in per_video:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    aggregate = {
        "system": args.system, "n_windows": len(per_video), "missing": missing,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": {"window_s": EVAL_WINDOW_SECONDS, "window_policy": "bench manifest crop start, latent-grid length",
                     "loudness": LOUDNESS_POLICY, "onsets": onset_protocol(),
                     "sync_gain": {"tau_s": TAU_S, "n_shifts": N_SHIFTS, "seed": SEED, "min_cuts": MIN_CUTS,
                                   "cuts": "TransNet V2 files from data preparation"}},
    }
    if "sync_gain" in metrics:
        gains = [r["sync_gain"]["gain"] for r in per_video if r["sync_gain"]["qualified"]]
        aggregate["sync_gain"] = {**summarize(gains), "qualified_windows": len(gains)}
        aggregate["raw_hit_rate"] = summarize([r["sync_gain"]["raw_hit_rate"] for r in per_video
                                               if r["sync_gain"]["qualified"]])
    if "transition_beat_iou" in metrics:
        scores = [r["transition_beat_iou"]["score"] for r in per_video]
        aggregate["transition_beat_iou"] = summarize(scores)
        aggregate["protocol"]["transition_beat_iou"] = {"source": "VeM-inspired adaptation; not a verified reproduction",
            "tolerance_s": TOLERANCE_S, "matching": "maximum-cardinality one-to-one, sorted greedy",
            "cuts": "TransNet V2 files from data preparation", "beats": beat_protocol(),
            "empty_union": "undefined; excluded from aggregate", "chance_correction": False}
    if embedder is not None:
        np.savez_compressed(out / "vggish_embeddings.npz", **embeddings)
        aggregate["fad_protocol"] = VGGishEmbedder.protocol()
        ref_path = Path(args.out_root) / GROUND_TRUTH / "vggish_embeddings.npz"
        if args.system == GROUND_TRUTH:
            aggregate["fad"] = 0.0
        elif ref_path.is_file():
            ref = np.load(ref_path)
            common = [cid for cid in embeddings if cid in ref.files]
            aggregate["fad"] = fad_from_embeddings([ref[c] for c in common], [embeddings[c] for c in common])
            aggregate["fad_n_windows"] = len(common)
        else:
            aggregate["fad"] = None
            aggregate["fad_note"] = "score --system ground_truth first to cache reference embeddings"
    if scorer is not None:
        aggregate["imagebind"] = summarize([r["imagebind"] for r in per_video])
    save_json(out / "aggregate.json", aggregate)
    print(json.dumps({k: aggregate[k] for k in aggregate if k in ("system", "n_windows", "sync_gain", "fad",
                                                                   "imagebind", "transition_beat_iou")}, indent=1))
    return 0


def _load_rows(out_root: Path, system: str) -> Dict[str, dict]:
    path = out_root / system / "per_video.jsonl"
    if not path.is_file():
        raise SystemExit(f"no per-video scores for {system}: {path}")
    return {row["crop_id"]: row for row in map(json.loads, path.read_text().splitlines()) if row}


def compare_systems(args) -> int:
    out_root = Path(args.out_root)
    a, b = _load_rows(out_root, args.a), _load_rows(out_root, args.b)
    common = sorted(set(a) & set(b))
    report = {"a": args.a, "b": args.b, "n_common": len(common)}
    sg_ids = [c for c in common if a[c].get("sync_gain", {}).get("qualified") and b[c].get("sync_gain", {}).get("qualified")]
    if len(sg_ids) >= 2:
        report["sync_gain"] = paired_bootstrap([a[c]["sync_gain"]["gain"] for c in sg_ids],
                                               [b[c]["sync_gain"]["gain"] for c in sg_ids], seed=args.seed)
    tb_ids = [c for c in common if a[c].get("transition_beat_iou", {}).get("score") is not None
              and b[c].get("transition_beat_iou", {}).get("score") is not None]
    if len(tb_ids) >= 2:
        report["transition_beat_iou"] = paired_bootstrap(
            [a[c]["transition_beat_iou"]["score"] for c in tb_ids],
            [b[c]["transition_beat_iou"]["score"] for c in tb_ids], seed=args.seed)
    ib_ids = [c for c in common if "imagebind" in a[c] and "imagebind" in b[c]]
    if len(ib_ids) >= 2:
        report["imagebind"] = paired_bootstrap([a[c]["imagebind"] for c in ib_ids], [b[c]["imagebind"] for c in ib_ids],
                                               seed=args.seed)
    paths = [out_root / s / "vggish_embeddings.npz" for s in (GROUND_TRUTH, args.a, args.b)]
    if all(p.is_file() for p in paths):
        ref, ea, eb = (np.load(p) for p in paths)
        ids = [c for c in common if c in ref.files and c in ea.files and c in eb.files]
        report["fad"] = bootstrap_fad_difference([ref[c] for c in ids], [ea[c] for c in ids], [eb[c] for c in ids],
                                                 n_boot=args.fad_boot, seed=args.seed)
    save_json(out_root / f"compare_{args.a}_vs_{args.b}.json", report)
    print(json.dumps(report, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vid2vibe.evaluation.evaluate")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score")
    s.add_argument("--system", required=True)
    s.add_argument("--audio-dir", type=Path, default=None)
    s.add_argument("--out-root", type=Path, required=True)
    s.add_argument("--metrics", default="sync_gain,fad,imagebind,transition_beat_iou")
    s.add_argument("--data-config", type=Path, default=None)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--device", default="cuda")
    s.add_argument("--allow-missing", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--out-root", type=Path, required=True)
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--fad-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.command == "score":
        if args.system != GROUND_TRUTH and args.audio_dir is None:
            parser.error("--audio-dir is required unless --system ground_truth")
        return score_system(args)
    return compare_systems(args)


if __name__ == "__main__":
    sys.exit(main())
