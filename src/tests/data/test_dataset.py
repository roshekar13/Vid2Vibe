"""Manifest dataset: valid loading per variant and explicit failures for bad artifacts."""

from __future__ import annotations

import pytest
import torch

from vid2vibe.common import contracts as C
from vid2vibe.data.artifacts import ArtifactError, load_artifact, save_artifact
from vid2vibe.data.config import load_data_config
from vid2vibe.data.dataset import ManifestDataset, collate, conditioning_batch
from vid2vibe.data.manifest import read_manifest
from vid2vibe.training.synthetic import write_synthetic_root


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(tmp_path))
    write_synthetic_root(tmp_path, num_train=3, num_val=1)
    return tmp_path


@pytest.fixture
def cfg(root):
    return load_data_config()


@pytest.fixture
def records(cfg):
    return read_manifest(cfg.manifests_dir() / "train.jsonl", split="train")


@pytest.mark.parametrize("variant,keys", [
    ("d_global", {"audio_latent", "clip_global"}),
    ("d_seq", {"audio_latent", "clip_sequence"}),
    ("d_temporal", {"audio_latent", "clip_sequence", "temporal_track"}),
])
def test_items_and_batches_per_variant(cfg, records, variant, keys):
    ds = ManifestDataset(records, variant, cfg, feature_dim=512)
    item = ds[0]
    assert set(item) == keys | {"crop_id", "crop_start_s"}
    assert item["audio_latent"].shape == (64, 645) and item["audio_latent"].dtype == torch.float32
    batch = collate([ds[0], ds[1]])
    assert batch["crop_id"] == [records[0].crop_id, records[1].crop_id]
    cond = conditioning_batch(batch)
    assert "audio_latent" not in cond and "crop_id" not in cond
    from vid2vibe import build_model  # noqa: F401  (inputs_from_batch is a static method)
    from vid2vibe.d_global.conditioner import GlobalCLIPConditioner
    from vid2vibe.d_seq.conditioner import SequentialCLIPConditioner
    from vid2vibe.d_temporal.conditioner import TemporalConditioner

    builder = {"d_global": GlobalCLIPConditioner, "d_seq": SequentialCLIPConditioner,
               "d_temporal": TemporalConditioner}[variant]
    inputs = builder.inputs_from_batch(cond)
    inputs.validate(512)


def test_conditioning_only_mode_skips_latents(cfg, records):
    for path in (cfg.resolve(r.artifacts["latent"]) for r in records):
        path.unlink()
    with pytest.raises(C.MissingArtifactError, match="3 missing artifacts"):
        ManifestDataset(records, "d_seq", cfg, feature_dim=512)
    ds = ManifestDataset(records, "d_seq", cfg, feature_dim=512, with_latents=False)
    assert "audio_latent" not in ds[0]


def test_missing_file_fails_at_init_with_crop_id(cfg, records):
    cfg.resolve(records[1].artifacts["temporal_track"]).unlink()
    with pytest.raises(C.MissingArtifactError) as info:
        ManifestDataset(records, "d_temporal", cfg, feature_dim=512)
    assert records[1].crop_id in str(info.value)
    ManifestDataset(records, "d_seq", cfg, feature_dim=512)  # D-Seq does not need the track


def _rewrite(cfg, record, artifact, *, data=None, meta_changes=None):
    path = cfg.resolve(record.artifacts[artifact])
    tensor, meta = load_artifact(path)
    meta.update(meta_changes or {})
    save_artifact(path, tensor if data is None else data, meta)


@pytest.mark.parametrize("kind,data,meta,match", [
    ("latent", torch.zeros(64, 644), {}, "shape"),
    ("latent", torch.zeros(32, 645), {}, "shape"),
    ("latent", torch.full((64, 645), float("nan")), {}, "NaN"),
    ("latent", torch.zeros(64, 645, dtype=torch.int32), {}, "floating"),
    ("latent", None, {"crop_id": "otherxxxxxx_00000000"}, "does not match"),
    ("latent", None, {"crop_start_s": 0.0}, "stale or misaligned"),
    ("latent", None, {"rate_hz": 21.0}, "rate_hz"),
    ("clip_sequence", torch.zeros(30, 512), {}, "shape"),
    ("clip_sequence", torch.zeros(60, 768), {}, "shape"),
    ("clip_sequence", None, {"fps": 1.0}, "fps"),
    ("temporal_track", torch.zeros(3, 645), {}, "shape"),
    ("temporal_track", torch.zeros(645, 2), {}, "shape"),
    ("temporal_track", None, {"track_spec": {**C.TemporalTrackSpec().as_metadata(), "cut_pulse_sigma_s": 0.1}},
     "cut_pulse_sigma_s"),
    ("temporal_track", None, {"kind": "latent"}, "meta.kind"),
])
def test_malformed_artifacts_raise(cfg, records, kind, data, meta, match):
    _rewrite(cfg, records[0], kind, data=data, meta_changes=meta)
    ds = ManifestDataset(records, "d_temporal", cfg, feature_dim=512)
    with pytest.raises(ArtifactError, match=match):
        ds[0]
    ds[1]  # other items are unaffected


def test_corrupt_file_raises(cfg, records):
    cfg.resolve(records[0].artifacts["latent"]).write_bytes(b"not a torch file")
    ds = ManifestDataset(records, "d_seq", cfg, feature_dim=512)
    with pytest.raises(ArtifactError, match="cannot read"):
        ds[0]


def test_collate_rejects_mixed_items(cfg, records):
    a = ManifestDataset(records, "d_seq", cfg, feature_dim=512)[0]
    b = ManifestDataset(records, "d_global", cfg, feature_dim=512)[1]
    with pytest.raises(C.ContractError):
        collate([a, b])
    with pytest.raises(C.ContractError):
        collate([])
