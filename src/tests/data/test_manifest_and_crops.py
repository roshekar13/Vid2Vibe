"""Crop policies and strict manifest validation."""

from __future__ import annotations

import json

import pytest

from vid2vibe.common.contracts import ContractError, MissingArtifactError
from vid2vibe.data.config import DataConfig
from vid2vibe.data.crops import crop_id, plan_crops
from vid2vibe.data.manifest import (
    ManifestError,
    ManifestRecord,
    check_split_integrity,
    manifest_hash,
    read_manifest,
    require_artifacts,
    write_manifest,
)

VID = "abcdefghijk"


def rec(start=10.0, split="train", vid=VID, **kw) -> ManifestRecord:
    base = dict(crop_id=crop_id(vid, start), video_id=vid, split=split, video_path=f"raw/{vid}.mp4",
                source_duration_s=100.0, crop_start_s=start,
                artifacts={"latent": f"latents/{crop_id(vid, start)}.pt"})
    base.update(kw)
    return ManifestRecord(**base)


@pytest.mark.parametrize("policy,count,duration,starts", [
    ("start", 1, 100.0, [0.0]),
    ("center", 1, 100.0, [35.0]),
    ("evenly_spaced", 1, 100.0, [35.0]),
    ("evenly_spaced", 3, 100.0, [0.0, 35.0, 70.0]),
    ("evenly_spaced", 3, 30.0, [0.0]),
    ("center", 1, 30.0004, [0.0]),
])
def test_crop_policies(policy, count, duration, starts):
    windows = plan_crops(VID, duration, policy=policy, count=count)
    assert [w.start_s for w in windows] == pytest.approx(starts)
    for w in windows:
        assert w.duration_s == 30.0 and w.start_s + 30.0 <= duration + 1e-6


def test_crop_too_short_and_bad_policy():
    with pytest.raises(ContractError, match="shorter"):
        plan_crops(VID, 29.0, policy="start")
    with pytest.raises(ContractError, match="policy"):
        plan_crops(VID, 60.0, policy="random")


def test_crop_id_format():
    assert crop_id(VID, 12.3456) == f"{VID}_00012346"


def test_round_trip_and_hash(tmp_path):
    records = [rec(10.0), rec(50.0)]
    path = write_manifest(records, tmp_path / "train.jsonl")
    loaded = read_manifest(path, split="train")
    assert loaded == records
    assert manifest_hash(loaded) == manifest_hash(records)
    assert manifest_hash([rec(10.0)]) != manifest_hash(records)


def _write_lines(tmp_path, lines):
    path = tmp_path / "m.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_malformed_json_line_is_located(tmp_path):
    good = json.dumps(rec().to_json())
    with pytest.raises(ManifestError, match=r"m.jsonl:2: invalid JSON"):
        read_manifest(_write_lines(tmp_path, [good, "{not json"]))


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.pop("crop_start_s"), "missing fields"),
    (lambda d: d.update(extra=1), "unknown fields"),
    (lambda d: d.update(crop_start_s="10"), "type"),
    (lambda d: d.update(split="test"), "split"),
    (lambda d: d.update(video_id="bad"), "malformed video_id"),
    (lambda d: d.update(crop_start_s=11.0), "crop_id does not match"),
    (lambda d: d.update(crop_duration_s=20.0), "crop_duration_s"),
    (lambda d: d.update(source_duration_s=30.0), "exceeds source duration"),
    (lambda d: d.update(artifacts={"latent": "/abs/path.pt"}), "relative"),
    (lambda d: d.update(artifacts={"latent": "../escape.pt"}), "relative"),
    (lambda d: d.update(artifacts={"latent": 3}), "artifacts must map"),
])
def test_malformed_records_are_rejected(tmp_path, mutate, match):
    obj = rec().to_json()
    mutate(obj)
    with pytest.raises(ManifestError, match=match):
        read_manifest(_write_lines(tmp_path, [json.dumps(obj)]))


def test_duplicates_empty_and_split_mismatch(tmp_path):
    line = json.dumps(rec().to_json())
    with pytest.raises(ManifestError, match="duplicate"):
        read_manifest(_write_lines(tmp_path, [line, line]))
    with pytest.raises(ManifestError, match="empty"):
        read_manifest(_write_lines(tmp_path, [""]))
    with pytest.raises(ManifestError, match="expected 'val'"):
        read_manifest(_write_lines(tmp_path, [line]), split="val")
    with pytest.raises(MissingArtifactError):
        read_manifest(tmp_path / "nope.jsonl")


def test_split_integrity_blocks_benchmark_leakage():
    train = [rec(10.0, vid="aaaaaaaaaaa")]
    val = [rec(10.0, split="val", vid="bbbbbbbbbbb")]
    check_split_integrity(train=train, val=val, bench_ids=["ccccccccccc"])
    with pytest.raises(ContractError, match="train and bench"):
        check_split_integrity(train=train, val=val, bench_ids=["aaaaaaaaaaa"])
    with pytest.raises(ContractError, match="train and val"):
        check_split_integrity(train=train, val=[rec(10.0, split="val", vid="aaaaaaaaaaa")])


def test_require_artifacts_lists_missing_files(tmp_path, monkeypatch):
    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(tmp_path))
    records = [rec(10.0), rec(50.0)]
    (tmp_path / "latents").mkdir()
    (tmp_path / records[0].artifacts["latent"]).write_bytes(b"x")
    with pytest.raises(MissingArtifactError, match="1 missing artifacts") as info:
        require_artifacts(records, ["latent"], DataConfig())
    assert records[1].crop_id in str(info.value)
    with pytest.raises(MissingArtifactError, match="no clip_sequence entry"):
        require_artifacts(records[:1], ["clip_sequence"], DataConfig())
