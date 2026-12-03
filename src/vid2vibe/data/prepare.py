"""Resumable, logged data preparation (MODEL_TRAINING.md §3).

Usage (from ``src/``)::

    python -m vid2vibe.data.prepare splits                 # freeze train/val split (benchmark excluded)
    python -m vid2vibe.data.prepare manifests              # crop-level train/val/bench manifests
    python -m vid2vibe.data.prepare audio  --split train   # extract 44.1 kHz stereo audio
    python -m vid2vibe.data.prepare stems  --split train   # Demucs no_vocals (training target)
    python -m vid2vibe.data.prepare clip   --split bench   # CLIP 2 FPS sequence + 32 global frames
    python -m vid2vibe.data.prepare cuts   --split bench   # TransNet V2
    python -m vid2vibe.data.prepare motion --split bench   # RAFT 8 FPS
    python -m vid2vibe.data.prepare tracks --split bench   # [2, 645] D-Temporal tracks
    python -m vid2vibe.data.prepare latents --split train  # frozen VAE (needs the gated checkpoint)
    python -m vid2vibe.data.prepare verify --split train --variant d_temporal
    python -m vid2vibe.data.prepare status

Every stage skips outputs that already exist (``--overwrite`` to redo), continues
past per-item failures, logs them to ``<manifests_dir>/logs/<stage>_<split>.jsonl``,
and exits non-zero if anything failed. ``--limit N`` and ``--ids`` bound a run.
Nothing is downloaded except model weights fetched by the extractor libraries.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import torch

from ..common import contracts as C
from .artifacts import artifact_relpath, load_artifact, load_json, save_artifact, save_json
from .config import DataConfig, load_data_config
from .manifest import (
    REQUIRED_KINDS,
    ManifestRecord,
    build_bench_records,
    build_train_val_records,
    check_split_integrity,
    manifest_hash,
    missing_artifacts,
    read_manifest,
    write_manifest,
)
from .media import extract_audio_wav
from .splits import SPLITS_FILENAME, build_splits, load_splits, save_splits

STAGES = ("splits", "manifests", "audio", "stems", "clip", "cuts", "motion", "tracks", "latents", "verify", "status")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class StageRunner:
    def __init__(self, cfg: DataConfig, stage: str, split: str, *, overwrite: bool = False) -> None:
        self.cfg, self.stage, self.split, self.overwrite = cfg, stage, split, overwrite
        self.log_path = cfg.manifests_dir() / "logs" / f"{stage}_{split}.jsonl"
        self.done = self.skipped = 0
        self.failures: List[dict] = []

    def run(self, items: Iterable, key: Callable[[object], str], output: Callable[[object], Path],
            work: Callable[[object], None]) -> int:
        start = time.time()
        for item in items:
            name = key(item)
            if output(item).exists() and not self.overwrite:
                self.skipped += 1
                continue
            try:
                work(item)
                self.done += 1
            except Exception as exc:  # keep going; every failure is logged with its reason
                self.failures.append({"item": name, "error": f"{type(exc).__name__}: {exc}",
                                      "trace": traceback.format_exc(limit=3), "time": _now()})
            processed = self.done + len(self.failures)
            if processed and processed % 25 == 0:
                print(f"[{self.stage}:{self.split}] processed={processed} "
                      f"skipped_existing={self.skipped} failed={len(self.failures)} "
                      f"elapsed_s={time.time() - start:.0f}", flush=True)
        if self.failures:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                for failure in self.failures:
                    handle.write(json.dumps({"stage": self.stage, "split": self.split, **failure}) + "\n")
        print(f"[{self.stage}:{self.split}] done={self.done} skipped_existing={self.skipped} "
              f"failed={len(self.failures)} in {time.time() - start:.1f}s"
              + (f" (failures logged to {self.log_path})" if self.failures else ""))
        for failure in self.failures[:5]:
            print(f"  FAILED {failure['item']}: {failure['error'][:200]}")
        return 1 if self.failures else 0


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def manifest_path(cfg: DataConfig, split: str) -> Path:
    return cfg.manifests_dir() / f"{split}.jsonl"


def load_records(cfg: DataConfig, split: str, args) -> List[ManifestRecord]:
    records = read_manifest(manifest_path(cfg, split), split=split)
    if args.ids:
        wanted = set(args.ids.split(","))
        records = [r for r in records if r.video_id in wanted or r.crop_id in wanted]
    if args.limit:
        videos: List[str] = []
        for r in records:
            if r.video_id not in videos:
                videos.append(r.video_id)
        keep = set(videos[: args.limit])
        records = [r for r in records if r.video_id in keep]
    return records


def unique_videos(records: Sequence[ManifestRecord]) -> List[ManifestRecord]:
    seen, out = set(), []
    for r in records:
        if r.video_id not in seen:
            seen.add(r.video_id)
            out.append(r)
    return out


def video_artifact(cfg: DataConfig, split: str, kind: str, video_id: str) -> Path:
    return cfg.derived_root(split) / artifact_relpath(kind, video_id)


def crop_meta(kind: str, record: ManifestRecord, **extra) -> dict:
    return {"kind": kind, "crop_id": record.crop_id, "video_id": record.video_id,
            "crop_start_s": record.crop_start_s, "crop_duration_s": record.crop_duration_s,
            "created_utc": _now(), **extra}


# --------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------


def stage_splits(cfg: DataConfig, args) -> int:
    plan = build_splits(cfg)
    path = save_splits(plan, cfg.manifests_dir() / SPLITS_FILENAME, overwrite=args.overwrite)
    print(json.dumps(plan.counts(), indent=1))
    for warning in plan.warnings[:20]:
        print("WARNING:", warning)
    reasons: Dict[str, int] = {}
    for pool, items in plan.excluded.items():
        for item in items:
            label = f"{pool}:{item['reason'].split(':')[0].split(' (')[0]}"
            reasons[label] = reasons.get(label, 0) + 1
    print("excluded by reason:", json.dumps(reasons, sort_keys=True))
    print(f"split frozen at {path} (ids sha256 {plan.ids_hash()[:16]})")
    return 0


def stage_manifests(cfg: DataConfig, args) -> int:
    plan = load_splits(cfg.manifests_dir() / SPLITS_FILENAME)
    records = build_train_val_records(cfg, plan)
    records["bench"] = build_bench_records(cfg, plan)
    check_split_integrity(train=records["train"], val=records["val"], bench_ids=[r.video_id for r in records["bench"]])
    for split, recs in records.items():
        if not recs:
            print(f"[manifests] {split}: no records (skipped)")
            continue
        path = manifest_path(cfg, split)
        if path.exists() and not args.overwrite:
            existing = read_manifest(path)
            if manifest_hash(existing) != manifest_hash(recs):
                print(f"[manifests] {split}: {path} exists and differs; refusing to overwrite (use --overwrite "
                      "only before training has started)")
                return 1
        write_manifest(recs, path)
        save_json(path.with_suffix(".meta.json"), {
            "split": split, "records": len(recs), "videos": len({r.video_id for r in recs}),
            "manifest_sha256": manifest_hash(recs), "splits_sha256": plan.ids_hash(), "created_utc": _now(),
            "crop_policy": cfg.crops.bench_policy if split == "bench" else cfg.crops.train_policy,
            "crops_per_video": 1 if split == "bench" else cfg.crops.crops_per_video,
        })
        print(f"[manifests] {split}: {len(recs)} crops from {len({r.video_id for r in recs})} videos -> {path}")
    return 0


def stage_audio(cfg, args) -> int:
    if args.split == "bench":
        print("bench reference audio is used as-is from v2m_bench/audio; nothing to extract")
        return 0
    records = unique_videos(load_records(cfg, args.split, args))
    runner = StageRunner(cfg, "audio", args.split, overwrite=args.overwrite)
    return runner.run(records, key=lambda r: r.video_id,
                      output=lambda r: video_artifact(cfg, args.split, "audio", r.video_id),
                      work=lambda r: extract_audio_wav(cfg.resolve(r.video_path),
                                                       video_artifact(cfg, args.split, "audio", r.video_id)))


def stage_stems(cfg, args) -> int:
    from .extract import separate_no_vocals

    records = unique_videos(load_records(cfg, args.split, args))
    runner = StageRunner(cfg, "stems", args.split, overwrite=args.overwrite)
    return runner.run(records, key=lambda r: r.video_id,
                      output=lambda r: video_artifact(cfg, args.split, "stem", r.video_id),
                      work=lambda r: separate_no_vocals(video_artifact(cfg, args.split, "audio", r.video_id),
                                                        video_artifact(cfg, args.split, "stem", r.video_id),
                                                        device=args.device if args.device != "auto" else "cpu"))


def stage_clip(cfg, args) -> int:
    from .extract import ClipFeatureExtractor

    records = load_records(cfg, args.split, args)
    extractor = ClipFeatureExtractor(device=args.device)

    def work(r: ManifestRecord) -> None:
        video = cfg.resolve(r.video_path)
        seq = extractor.sequence(video, r.window)
        glob = extractor.global_frames(video, r.window)
        save_artifact(cfg.resolve(r.artifacts["clip_sequence"]), torch.from_numpy(seq).half(),
                      crop_meta("clip_sequence", r, fps=C.SEQ_CLIP_FPS, num_frames=C.SEQ_CLIP_TOKENS, **extractor.meta()))
        save_artifact(cfg.resolve(r.artifacts["clip_global"]), torch.from_numpy(glob).half(),
                      crop_meta("clip_global", r, span="crop", num_frames=C.GLOBAL_CLIP_FRAMES,
                                rate_hz=C.GLOBAL_CLIP_FRAMES / r.crop_duration_s, **extractor.meta()))

    runner = StageRunner(cfg, "clip", args.split, overwrite=args.overwrite)
    return runner.run(records, key=lambda r: r.crop_id,
                      output=lambda r: cfg.resolve(r.artifacts["clip_global"]), work=work)


def stage_cuts(cfg, args) -> int:
    from .extract import CutDetector

    records = unique_videos(load_records(cfg, args.split, args))
    detector = CutDetector(device=args.device if args.device != "auto" else "cpu")
    runner = StageRunner(cfg, "cuts", args.split, overwrite=args.overwrite)
    return runner.run(records, key=lambda r: r.video_id,
                      output=lambda r: video_artifact(cfg, args.split, "cuts", r.video_id),
                      work=lambda r: save_json(video_artifact(cfg, args.split, "cuts", r.video_id),
                                               {"video_id": r.video_id, **detector.detect(cfg.resolve(r.video_path))}))


def stage_motion(cfg, args) -> int:
    from .extract import MotionExtractor

    records = unique_videos(load_records(cfg, args.split, args))
    extractor = MotionExtractor(device=args.device)

    def work(r: ManifestRecord) -> None:
        log_speed, meta = extractor.extract(cfg.resolve(r.video_path))
        save_artifact(video_artifact(cfg, args.split, "motion", r.video_id), torch.from_numpy(log_speed),
                      {"kind": "motion", "video_id": r.video_id, "created_utc": _now(), **meta})

    runner = StageRunner(cfg, "motion", args.split, overwrite=args.overwrite)
    return runner.run(records, key=lambda r: r.video_id,
                      output=lambda r: video_artifact(cfg, args.split, "motion", r.video_id), work=work)


def stage_tracks(cfg, args) -> int:
    from .extract import motion_sample_times
    from .tracks import build_temporal_track

    records = load_records(cfg, args.split, args)
    spec = C.TemporalTrackSpec()

    def work(r: ManifestRecord) -> None:
        cuts = load_json(video_artifact(cfg, args.split, "cuts", r.video_id))
        motion, motion_meta = load_artifact(video_artifact(cfg, args.split, "motion", r.video_id))
        track = build_temporal_track(
            cut_times_abs=cuts["cut_times_s"], motion_times_abs=motion_sample_times(motion.numel(), motion_meta),
            motion_log_speed=motion.numpy(), crop_start_s=r.crop_start_s, spec=spec,
        )
        save_artifact(cfg.resolve(r.artifacts["temporal_track"]), torch.from_numpy(track),
                      crop_meta("temporal_track", r, rate_hz=spec.rate_hz, num_frames=spec.num_frames,
                                track_spec=spec.as_metadata(), cut_detector=cuts.get("detector"),
                                motion_extractor=motion_meta.get("extractor")))

    runner = StageRunner(cfg, "tracks", args.split, overwrite=args.overwrite)
    return runner.run(records, key=lambda r: r.crop_id,
                      output=lambda r: cfg.resolve(r.artifacts["temporal_track"]), work=work)


def stage_latents(cfg, args) -> int:
    from ..common.config import SharedBackendConfig
    from ..common.vae_interface import FrozenStableAudioOpenVAE
    from .extract import encode_latent, load_target_crop, resolve_device

    if args.split == "bench":
        print("bench latents are not needed (generation is conditioned on video features only)")
        return 0
    records = load_records(cfg, args.split, args)
    try:
        vae = FrozenStableAudioOpenVAE.from_pretrained(SharedBackendConfig())
    except C.MissingArtifactError as exc:
        print(f"[latents] BLOCKED: {exc}")
        return 2
    device = resolve_device(args.device)
    vae = vae.to(device)

    def work(r: ManifestRecord) -> None:
        audio, loudness = load_target_crop(video_artifact(cfg, args.split, "stem", r.video_id), r.window)
        z = encode_latent(vae, audio, device)
        save_artifact(cfg.resolve(r.artifacts["latent"]), z,
                      crop_meta("latent", r, rate_hz=C.LATENT_RATE_HZ, num_frames=C.LATENT_FRAMES,
                                samples=C.LATENT_GRID_SAMPLES, vae="stabilityai/stable-audio-open-1.0 vae_model.ckpt",
                                loudness=loudness, source="demucs htdemucs no_vocals"))

    runner = StageRunner(cfg, "latents", args.split, overwrite=args.overwrite)
    return runner.run(records, key=lambda r: r.crop_id, output=lambda r: cfg.resolve(r.artifacts["latent"]), work=work)


def stage_verify(cfg, args) -> int:
    from .dataset import ManifestDataset

    records = load_records(cfg, args.split, args)
    variant = C.Variant.parse(args.variant)
    with_latents = args.split != "bench"
    kinds = REQUIRED_KINDS[variant] if with_latents else tuple(k for k in REQUIRED_KINDS[variant] if k != "latent")
    problems = missing_artifacts(records, kinds, cfg)
    if problems:
        print(f"[verify] {len(problems)} missing artifacts, e.g.:")
        for p in problems[:10]:
            print("  ", p)
        return 1
    dataset = ManifestDataset(records, variant, cfg, feature_dim=args.feature_dim, with_latents=with_latents)
    bad = []
    for record in records:
        try:
            dataset.load_item(record)
        except Exception as exc:
            bad.append(f"{record.crop_id}: {exc}")
    print(f"[verify] {variant.value}/{args.split}: {len(records) - len(bad)}/{len(records)} crops valid")
    for line in bad[:10]:
        print("  ", line)
    return 1 if bad else 0


def stage_status(cfg, args) -> int:
    for split in ("train", "val", "bench"):
        path = manifest_path(cfg, split)
        if not path.exists():
            print(f"{split}: no manifest yet ({path})")
            continue
        records = read_manifest(path)
        videos = unique_videos(records)
        counts = {kind: sum(cfg.resolve(r.artifacts[kind]).is_file() for r in records)
                  for kind in ("clip_sequence", "clip_global", "temporal_track", "latent")}
        per_video = {kind: sum(video_artifact(cfg, split, kind, r.video_id).is_file() for r in videos)
                     for kind in ("audio", "stem", "cuts", "motion")}
        print(f"{split}: {len(records)} crops / {len(videos)} videos | per-crop {counts} | per-video {per_video}")
    return 0


HANDLERS = {"splits": stage_splits, "manifests": stage_manifests, "audio": stage_audio, "stems": stage_stems,
            "clip": stage_clip, "cuts": stage_cuts, "motion": stage_motion, "tracks": stage_tracks,
            "latents": stage_latents, "verify": stage_verify, "status": stage_status}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vid2vibe.data.prepare", description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--split", choices=("train", "val", "bench"), default="train")
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="process at most N videos")
    parser.add_argument("--ids", default="", help="comma-separated video or crop IDs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--variant", default="d_temporal", help="for verify")
    parser.add_argument("--feature-dim", type=int, default=512, help="CLIP width, for verify")
    args = parser.parse_args(argv)
    cfg = load_data_config(args.data_config)
    print(f"data root: {cfg.data_root()}")
    return HANDLERS[args.stage](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
