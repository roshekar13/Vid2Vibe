"""Split construction: benchmark exclusion, filters, determinism, and freezing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vid2vibe.common.contracts import ContractError
from vid2vibe.data.config import DataConfig, SplitConfig
from vid2vibe.data.media import MediaError, MediaInfo, check_ids_disjoint, read_id_list
from vid2vibe.data.splits import build_splits, load_splits, save_splits

BENCH = ["benchAAAAAA", "benchBBBBBB"]


def vid(i: int, p: str = "v") -> str:
    return f"{p}{i:010d}"


def _info(duration=60.0, audio=True, video=True) -> MediaInfo:
    return MediaInfo(duration_s=duration, has_video=video, has_audio=audio, fps=24.0, width=640, height=360,
                     audio_sample_rate=44100 if audio else None, audio_channels=2 if audio else None)


def _root(tmp_path: Path, *, val, train, v20k_extra=(), files=None, bad_lines=()):
    root = tmp_path / "data"
    (root / "v2m_metadata").mkdir(parents=True)
    (root / "v2m_metadata/V2M-bench.txt").write_text("\n".join(BENCH) + "\n")
    v20k = set(val) | set(train) | set(v20k_extra)
    (root / "v2m_metadata/V2M-20k.txt").write_text("\n".join(sorted(v20k)) + "\n")
    man = root / "v2m_train/manifests"
    man.mkdir(parents=True)
    (man / "validation_ids.txt").write_text("\n".join(list(val) + list(bad_lines)) + "\n")
    (man / "validation_replacement_ids.txt").write_text("")
    (man / "train_candidate_ids.txt").write_text("\n".join(train) + "\n")
    for split, ids in (("validation", val), ("train", train)):
        d = root / f"v2m_train/raw/{split}"
        d.mkdir(parents=True)
        for i in (files if files is not None else ids):
            if i in ids:
                (d / f"{i}.mp4").write_bytes(b"x")
    (root / "v2m_train/raw/validation/partial.f251.webm.part").write_bytes(b"x")
    return root


@pytest.fixture
def env(tmp_path, monkeypatch):
    def make(**kwargs):
        root = _root(tmp_path, **kwargs)
        monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(root))
        return root
    return make


def _cfg(**split) -> DataConfig:
    return DataConfig(split=SplitConfig(**{"validation_size": 2, "max_train_videos": 0, **split}))


def test_read_id_list_skips_malformed_and_dedups(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("abcdefghijk\nshort\nabcdefghijk\nyoutube ABCDEFGHIJK\n# comment\n\n!!!!!!!!!!!\n")
    ids, bad = read_id_list(p)
    assert ids == ["abcdefghijk", "ABCDEFGHIJK"]
    assert bad == ["short", "!!!!!!!!!!!"]


def test_benchmark_ids_never_enter_train_or_validation(env):
    val = [vid(1), BENCH[0], vid(2), vid(3)]
    train = [vid(10), BENCH[1], vid(11)]
    env(val=val, train=train, v20k_extra=BENCH)
    plan = build_splits(_cfg(), probe_fn=lambda p: _info())
    assert plan.validation_ids == [vid(1), vid(2)]
    assert plan.train_ids == [vid(10), vid(11)]
    assert not set(BENCH) & (set(plan.train_ids) | set(plan.validation_ids))
    reasons = {(e["id"], e["reason"]) for e in plan.excluded["validation"] + plan.excluded["train"]}
    assert (BENCH[0], "benchmark_overlap") in reasons and (BENCH[1], "benchmark_overlap") in reasons
    assert (vid(3), "validation_surplus_unused") in reasons


def test_validation_has_priority_and_filters_apply(env):
    val = [vid(1), vid(2), vid(3), vid(4)]
    train = [vid(2), vid(10), vid(11), vid(12), vid(13)]
    env(val=val, train=train)
    infos = {vid(1): _info(20.0), vid(2): _info(), vid(3): _info(audio=False), vid(4): _info(),
             vid(10): _info(), vid(11): _info(29.9), vid(12): _info(video=False)}

    def probe_fn(path: Path):
        if path.stem == vid(13):
            raise MediaError("corrupt")
        return infos[path.stem]

    plan = build_splits(_cfg(), probe_fn=probe_fn)
    assert plan.validation_ids == [vid(2), vid(4)]
    assert plan.train_ids == [vid(10)]
    reasons = {e["id"]: e["reason"] for e in plan.excluded["validation"] + plan.excluded["train"]}
    assert reasons[vid(1)].startswith("too_short") and reasons[vid(3)] == "no_audio_stream"
    assert reasons[vid(11)].startswith("too_short") and reasons[vid(12)] == "no_video_stream"
    assert reasons[vid(13)].startswith("probe_failed")
    assert any(e == {"id": vid(2), "reason": "validation_candidate"} for e in plan.excluded["train"])
    assert any("partial.f251.webm.part" in w for w in plan.warnings)


def test_ids_outside_v2m_20k_are_excluded(env, tmp_path):
    root = env(val=[vid(1), vid(2)], train=[vid(10)])
    (root / "v2m_metadata/V2M-20k.txt").write_text(f"{vid(1)}\n{vid(10)}\n")
    plan = build_splits(_cfg(), probe_fn=lambda p: _info())
    assert plan.validation_ids == [vid(1)]
    assert {"id": vid(2), "reason": "not_in_v2m_20k"} in plan.excluded["validation"]


def test_missing_media_is_recorded(env):
    env(val=[vid(1), vid(2)], train=[vid(10), vid(11)], files=[vid(1), vid(10)])
    plan = build_splits(_cfg(), probe_fn=lambda p: _info())
    assert plan.validation_ids == [vid(1)] and plan.train_ids == [vid(10)]
    assert {"id": vid(11), "reason": "not_downloaded"} in plan.excluded["train"]
    assert any("only 1 usable validation" in w for w in plan.warnings)


def test_train_cap_is_seeded_and_deterministic(env):
    train = [vid(i) for i in range(10, 30)]
    env(val=[vid(1), vid(2)], train=train)
    a = build_splits(_cfg(max_train_videos=5, seed=7), probe_fn=lambda p: _info())
    b = build_splits(_cfg(max_train_videos=5, seed=7), probe_fn=lambda p: _info())
    c = build_splits(_cfg(max_train_videos=5, seed=8), probe_fn=lambda p: _info())
    assert a.train_ids == b.train_ids and len(a.train_ids) == 5
    assert a.train_ids != c.train_ids
    assert a.train_ids == [i for i in train if i in set(a.train_ids)], "selection keeps list order"
    assert a.ids_hash() == b.ids_hash() != c.ids_hash()


def test_splits_are_frozen_once_saved(env, tmp_path):
    env(val=[vid(1), vid(2)], train=[vid(10), vid(11), vid(12)])
    plan = build_splits(_cfg(), probe_fn=lambda p: _info())
    path = tmp_path / "splits.json"
    save_splits(plan, path)
    save_splits(plan, path)  # identical membership is a no-op
    loaded = load_splits(path)
    assert loaded.train_ids == plan.train_ids and loaded.ids_hash() == plan.ids_hash()
    changed = build_splits(_cfg(max_train_videos=2), probe_fn=lambda p: _info())
    with pytest.raises(ContractError, match="frozen"):
        save_splits(changed, path)
    raw = json.loads(path.read_text())
    raw["train_ids"].append(BENCH[0])
    path.write_text(json.dumps(raw))
    with pytest.raises(ContractError):
        load_splits(path)


def test_disjointness_check():
    check_ids_disjoint({"a": ["x"], "b": ["y"]})
    with pytest.raises(ContractError, match="both a and b"):
        check_ids_disjoint({"a": ["x", "z"], "b": ["z"]})
