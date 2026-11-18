"""Crop-level JSONL manifests (MODEL_TRAINING.md §3 step 13).

One record per fixed 30-second crop. Paths are relative to the data root. Records
are validated strictly on read (malformed lines, missing or extra fields, wrong
types, duplicate crops, crops outside the source, and split values), and the
manifest hash is recorded by every training run so a changed split cannot be
resumed silently.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from ..common import contracts as C
from .artifacts import artifact_relpath
from .config import DataConfig
from .crops import crop_id as make_crop_id
from .crops import plan_crops
from .media import check_ids_disjoint, is_valid_id, probe
from .splits import SplitPlan

SPLITS = ("train", "val", "bench")
REQUIRED_KINDS: Dict[C.Variant, tuple] = {
    C.Variant.D_GLOBAL: ("latent", "clip_global"),
    C.Variant.D_SEQ: ("latent", "clip_sequence"),
    C.Variant.D_TEMPORAL: ("latent", "clip_sequence", "temporal_track"),
}
CONDITIONING_KINDS: Dict[C.Variant, tuple] = {v: tuple(k for k in kinds if k != "latent") for v, kinds in REQUIRED_KINDS.items()}


class ManifestError(C.ContractError):
    """A manifest file or record is malformed."""


@dataclass(frozen=True)
class ManifestRecord:
    crop_id: str
    video_id: str
    split: str
    video_path: str
    source_duration_s: float
    crop_start_s: float
    crop_duration_s: float = C.CROP_SECONDS
    source_fps: Optional[float] = None
    audio_path: Optional[str] = None  # reference music (bench) or Demucs stem (train/val)
    artifacts: Dict[str, str] = field(default_factory=dict)

    @property
    def window(self) -> C.CropWindow:
        return C.CropWindow(self.video_id, self.crop_start_s, self.crop_duration_s)

    def validate(self, where: str = "") -> None:
        loc = f"{where}{self.crop_id}: "
        if self.split not in SPLITS:
            raise ManifestError(f"{loc}split {self.split!r} not in {SPLITS}")
        if not is_valid_id(self.video_id):
            raise ManifestError(f"{loc}malformed video_id {self.video_id!r}")
        if self.crop_id != make_crop_id(self.video_id, self.crop_start_s):
            raise ManifestError(f"{loc}crop_id does not match video_id and crop_start_s")
        if not math.isclose(self.crop_duration_s, C.CROP_SECONDS):
            raise ManifestError(f"{loc}crop_duration_s must be {C.CROP_SECONDS}")
        if not (math.isfinite(self.crop_start_s) and self.crop_start_s >= 0):
            raise ManifestError(f"{loc}crop_start_s must be finite and >= 0")
        if self.crop_start_s + self.crop_duration_s > self.source_duration_s + 1e-3:
            raise ManifestError(
                f"{loc}crop [{self.crop_start_s}, {self.crop_start_s + self.crop_duration_s}) exceeds source "
                f"duration {self.source_duration_s}"
            )
        for kind, path in self.artifacts.items():
            if Path(path).is_absolute() or ".." in Path(path).parts:
                raise ManifestError(f"{loc}artifact {kind} path must be relative to the data root: {path}")

    def to_json(self) -> dict:
        return asdict(self)


_FIELDS = {f for f in ManifestRecord.__dataclass_fields__}
_REQUIRED = {"crop_id", "video_id", "split", "video_path", "source_duration_s", "crop_start_s"}
_TYPES = {
    "crop_id": str, "video_id": str, "split": str, "video_path": str, "source_duration_s": (int, float),
    "crop_start_s": (int, float), "crop_duration_s": (int, float), "source_fps": (int, float, type(None)),
    "audio_path": (str, type(None)), "artifacts": dict,
}


def record_from_json(obj: Mapping, where: str = "") -> ManifestRecord:
    if not isinstance(obj, Mapping):
        raise ManifestError(f"{where}record must be a JSON object")
    missing = sorted(_REQUIRED - set(obj))
    extra = sorted(set(obj) - _FIELDS)
    if missing or extra:
        raise ManifestError(f"{where}missing fields {missing}, unknown fields {extra}")
    for key, value in obj.items():
        if isinstance(value, bool) or not isinstance(value, _TYPES[key]):
            raise ManifestError(f"{where}field {key!r} has type {type(value).__name__}")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in obj.get("artifacts", {}).items()):
        raise ManifestError(f"{where}artifacts must map kind -> relative path")
    values = dict(obj)
    for key in ("source_duration_s", "crop_start_s", "crop_duration_s", "source_fps"):
        if values.get(key) is not None:
            values[key] = float(values[key])
    values["artifacts"] = dict(values.get("artifacts", {}))
    record = ManifestRecord(**values)
    record.validate(where)
    return record


def write_manifest(records: Sequence[ManifestRecord], path: Path) -> Path:
    check_unique(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            record.validate()
            handle.write(json.dumps(record.to_json(), sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def read_manifest(path: Path, *, split: Optional[str] = None) -> List[ManifestRecord]:
    path = Path(path)
    if not path.is_file():
        raise C.MissingArtifactError(f"manifest not found: {path}")
    records = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name}:{lineno}: "
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"{where}invalid JSON ({exc.msg})") from exc
        record = record_from_json(obj, where)
        if split is not None and record.split != split:
            raise ManifestError(f"{where}split {record.split!r}, expected {split!r}")
        records.append(record)
    if not records:
        raise ManifestError(f"{path}: manifest is empty")
    check_unique(records)
    return records


def check_unique(records: Iterable[ManifestRecord]) -> None:
    seen = set()
    for record in records:
        if record.crop_id in seen:
            raise ManifestError(f"duplicate crop_id {record.crop_id}")
        seen.add(record.crop_id)


def manifest_hash(records: Sequence[ManifestRecord]) -> str:
    canonical = "\n".join(json.dumps(r.to_json(), sort_keys=True) for r in records)
    return hashlib.sha256(canonical.encode()).hexdigest()


def check_split_integrity(
    *, train: Sequence[ManifestRecord] = (), val: Sequence[ManifestRecord] = (), bench_ids: Iterable[str] = ()
) -> None:
    """No video may appear in two of {train, val, benchmark}."""
    check_ids_disjoint({
        "train": sorted({r.video_id for r in train}),
        "val": sorted({r.video_id for r in val}),
        "bench": sorted(set(bench_ids)),
    })


def missing_artifacts(
    records: Sequence[ManifestRecord], kinds: Sequence[str], cfg: DataConfig,
    environ: Optional[Mapping[str, str]] = None,
) -> List[str]:
    problems = []
    for record in records:
        for kind in kinds:
            rel = record.artifacts.get(kind)
            if rel is None:
                problems.append(f"{record.crop_id}: no {kind} entry in manifest")
            elif not cfg.resolve(rel, environ).is_file():
                problems.append(f"{record.crop_id}: {kind} file missing ({rel})")
    return problems


def require_artifacts(records, kinds, cfg, environ=None, *, context: str = "") -> None:
    problems = missing_artifacts(records, kinds, cfg, environ)
    if problems:
        head = "\n  ".join(problems[:10])
        raise C.MissingArtifactError(
            f"{context}{len(problems)} missing artifacts (run `python -m vid2vibe.data.prepare` stages first):\n  {head}"
            + ("\n  ..." if len(problems) > 10 else "")
        )


# --------------------------------------------------------------------------------------
# Building manifests from a frozen split plan
# --------------------------------------------------------------------------------------


def _crop_artifacts(cfg: DataConfig, split: str, cid: str, environ=None) -> Dict[str, str]:
    root = cfg.derived_root(split, environ)
    return {kind: cfg.relative(root / artifact_relpath(kind, cid), environ)
            for kind in ("latent", "clip_sequence", "clip_global", "temporal_track")}


def build_train_val_records(cfg: DataConfig, plan: SplitPlan, environ=None) -> Dict[str, List[ManifestRecord]]:
    out = {"train": [], "val": []}
    for split, ids in (("train", plan.train_ids), ("val", plan.validation_ids)):
        root = cfg.derived_root(split, environ)
        for vid in ids:
            media = plan.media[vid]
            info = media["info"]
            for window in plan_crops(vid, info["duration_s"], policy=cfg.crops.train_policy,
                                     count=cfg.crops.crops_per_video):
                cid = make_crop_id(vid, window.start_s)
                out[split].append(ManifestRecord(
                    crop_id=cid, video_id=vid, split=split, video_path=media["path"],
                    source_duration_s=float(info["duration_s"]), crop_start_s=window.start_s,
                    source_fps=info.get("fps"),
                    audio_path=cfg.relative(root / artifact_relpath("stem", vid), environ),
                    artifacts=_crop_artifacts(cfg, split, cid, environ),
                ))
    check_split_integrity(train=out["train"], val=out["val"], bench_ids=plan.bench_ids)
    return out


def build_bench_records(cfg: DataConfig, plan: SplitPlan, *, probe_fn=probe, environ=None) -> List[ManifestRecord]:
    video_dir = cfg.resolve(cfg.sources.bench_video_dir, environ)
    audio_dir = cfg.resolve(cfg.sources.bench_audio_dir, environ)
    records = []
    for vid in plan.bench_ids:
        video = video_dir / f"{vid}.mp4"
        audio = audio_dir / f"{vid}.wav"
        if not video.is_file() or not audio.is_file():
            raise C.MissingArtifactError(f"benchmark pair incomplete for {vid}: {video.name} / {audio.name}")
        info = probe_fn(video)
        (window,) = plan_crops(vid, info.duration_s, policy=cfg.crops.bench_policy, count=1)
        cid = make_crop_id(vid, window.start_s)
        records.append(ManifestRecord(
            crop_id=cid, video_id=vid, split="bench", video_path=cfg.relative(video, environ),
            source_duration_s=info.duration_s, crop_start_s=window.start_s, source_fps=info.fps,
            audio_path=cfg.relative(audio, environ), artifacts=_crop_artifacts(cfg, "bench", cid, environ),
        ))
    return records
