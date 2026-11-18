"""Reproducible train/validation split with hard benchmark exclusion (MODEL_TRAINING.md §15.3).

Order of operations:

1. Read the V2M-20K, benchmark, train-candidate and validation-candidate ID lists;
   malformed IDs are skipped and logged.
2. Remove every V2M-bench ID and every ID outside V2M-20K from both candidate pools.
3. Remove validation candidates from the training pool (validation wins).
4. Keep candidates whose media exists locally and passes the filters (readable,
   video and audio streams, duration >= 30 s).
5. Validation = the first ``validation_size`` usable candidates in list order (the
   list order is the original seeded sample, then replacements).
6. Training = every usable training candidate, or a seeded subset when
   ``max_train_videos`` caps it.

The result is written once to ``splits.json``. Rebuilding refuses to overwrite
it unless forced, so an example can never silently move between splits after
training starts.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

from ..common.contracts import ContractError
from .config import DataConfig
from .media import MediaError, MediaInfo, check_ids_disjoint, discover_videos, probe, read_id_list

SPLITS_FILENAME = "splits.json"
ProbeFn = Callable[[Path], MediaInfo]


@dataclass
class SplitPlan:
    validation_ids: List[str]
    train_ids: List[str]
    bench_ids: List[str]
    media: Dict[str, dict]  # id -> {"path": relative, "info": MediaInfo dict}
    excluded: Dict[str, List[dict]] = field(default_factory=dict)  # pool -> [{id, reason}]
    warnings: List[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    created_utc: str = ""

    def ids_hash(self) -> str:
        payload = json.dumps(
            {"train": self.train_ids, "validation": self.validation_ids, "bench": sorted(self.bench_ids)},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def validate(self) -> None:
        for name, ids in (("train", self.train_ids), ("validation", self.validation_ids)):
            if len(ids) != len(set(ids)):
                raise ContractError(f"duplicate IDs in the {name} split")
        check_ids_disjoint({"train": self.train_ids, "validation": self.validation_ids, "bench": self.bench_ids})

    def counts(self) -> dict:
        return {
            "train": len(self.train_ids),
            "validation": len(self.validation_ids),
            "bench": len(self.bench_ids),
            "excluded": {pool: len(items) for pool, items in self.excluded.items()},
        }

    def to_json(self) -> dict:
        out = asdict(self)
        out["counts"] = self.counts()
        out["ids_sha256"] = self.ids_hash()
        return out


def _usable(video_id: str, path: Optional[Path], cfg: DataConfig, probe_fn: ProbeFn):
    """Return ``(MediaInfo, None)`` if usable, else ``(None, reason)``."""
    if path is None:
        return None, "not_downloaded"
    try:
        info = probe_fn(path)
    except (MediaError, OSError) as exc:
        return None, f"probe_failed: {str(exc)[:120]}"
    if not info.has_video:
        return None, "no_video_stream"
    if cfg.split.require_audio_stream and not info.has_audio:
        return None, "no_audio_stream"
    if info.duration_s + 1e-6 < cfg.split.min_duration_s:
        return None, f"too_short ({info.duration_s:.2f}s)"
    return info, None


def build_splits(
    cfg: DataConfig, *, probe_fn: ProbeFn = probe, environ: Optional[Mapping[str, str]] = None
) -> SplitPlan:
    src = cfg.sources
    excluded: Dict[str, List[dict]] = {"validation": [], "train": []}
    warnings: List[str] = []

    bench_ids, bench_bad = read_id_list(cfg.resolve(src.bench_ids, environ))
    v20k_ids, _ = read_id_list(cfg.resolve(src.v2m_20k_ids, environ))
    v20k = set(v20k_ids)
    bench = set(bench_ids)
    if bench_bad:
        warnings.append(f"{len(bench_bad)} malformed benchmark ID lines ignored")

    val_candidates: List[str] = []
    for rel in src.val_candidate_ids:
        ids, bad = read_id_list(cfg.resolve(rel, environ))
        excluded["validation"] += [{"id": line, "reason": "malformed_id"} for line in bad]
        val_candidates += [i for i in ids if i not in val_candidates]
    train_candidates, bad = read_id_list(cfg.resolve(src.train_candidate_ids, environ))
    excluded["train"] += [{"id": line, "reason": "malformed_id"} for line in bad]

    def screen(pool: str, ids: List[str], also_exclude=frozenset()) -> List[str]:
        kept = []
        for vid in ids:
            if vid in bench:
                excluded[pool].append({"id": vid, "reason": "benchmark_overlap"})
            elif vid not in v20k:
                excluded[pool].append({"id": vid, "reason": "not_in_v2m_20k"})
            elif vid in also_exclude:
                excluded[pool].append({"id": vid, "reason": "validation_candidate"})
            else:
                kept.append(vid)
        return kept

    val_candidates = screen("validation", val_candidates)
    train_candidates = screen("train", train_candidates, also_exclude=frozenset(val_candidates))

    val_files, val_unrecognized = discover_videos(cfg.resolve(d, environ) for d in src.val_video_dirs)
    train_files, train_unrecognized = discover_videos(cfg.resolve(d, environ) for d in src.train_video_dirs)
    for name in val_unrecognized + train_unrecognized:
        warnings.append(f"unrecognized file ignored: {name}")

    media: Dict[str, dict] = {}

    def accept(pool: str, vid: str, files: Dict[str, Path]) -> bool:
        info, reason = _usable(vid, files.get(vid), cfg, probe_fn)
        if info is None:
            excluded[pool].append({"id": vid, "reason": reason})
            return False
        media[vid] = {"path": cfg.relative(files[vid], environ), "info": info.as_dict()}
        return True

    validation: List[str] = []
    for vid in val_candidates:
        if len(validation) >= cfg.split.validation_size:
            excluded["validation"].append({"id": vid, "reason": "validation_surplus_unused"})
            continue
        if accept("validation", vid, val_files):
            validation.append(vid)
    if len(validation) < cfg.split.validation_size:
        warnings.append(f"only {len(validation)} usable validation videos (target {cfg.split.validation_size})")

    usable_train = [vid for vid in train_candidates if accept("train", vid, train_files)]
    cap = cfg.split.max_train_videos
    if cap and len(usable_train) > cap:
        chosen = set(random.Random(cfg.split.seed).sample(usable_train, cap))
        for vid in usable_train:
            if vid not in chosen:
                excluded["train"].append({"id": vid, "reason": "over_train_cap"})
                media.pop(vid, None)
        usable_train = [vid for vid in usable_train if vid in chosen]
    if not usable_train:
        warnings.append("no usable training videos found (train media not downloaded?)")

    plan = SplitPlan(
        validation_ids=validation,
        train_ids=usable_train,
        bench_ids=sorted(bench),
        media=media,
        excluded=excluded,
        warnings=warnings,
        settings={"split": asdict(cfg.split), "sources": asdict(cfg.sources)},
        created_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    )
    plan.validate()
    return plan


def save_splits(plan: SplitPlan, path: Path, *, overwrite: bool = False) -> Path:
    plan.validate()
    path = Path(path)
    if path.exists() and not overwrite:
        existing = load_splits(path)
        if existing.ids_hash() == plan.ids_hash():
            return path
        raise ContractError(
            f"{path} exists with different split membership (hash {existing.ids_hash()[:12]} vs "
            f"{plan.ids_hash()[:12]}). Splits are frozen; pass overwrite=True only before any training run."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan.to_json(), indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    return path


def load_splits(path: Path) -> SplitPlan:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    plan = SplitPlan(
        validation_ids=list(raw["validation_ids"]),
        train_ids=list(raw["train_ids"]),
        bench_ids=list(raw["bench_ids"]),
        media=dict(raw["media"]),
        excluded=dict(raw.get("excluded", {})),
        warnings=list(raw.get("warnings", [])),
        settings=dict(raw.get("settings", {})),
        created_utc=raw.get("created_utc", ""),
    )
    plan.validate()
    if raw.get("ids_sha256") and raw["ids_sha256"] != plan.ids_hash():
        raise ContractError(f"{path}: ids_sha256 does not match its ID lists (file edited by hand?)")
    return plan
