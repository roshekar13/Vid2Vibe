"""Vendored VidMuse snapshot and the wrapper steps that do not need the VidMuse environment."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from vid2vibe.baselines import vidmuse
from vid2vibe.common.contracts import MissingArtifactError
from vid2vibe.data.media import probe, write_wav

from .._media import make_long_video, requires_ffmpeg

PINNED = "1e9296e78a85c4a3f291be37a2d6de42c1d26222"


def test_vendored_snapshot_is_clean_and_attributed():
    root = vidmuse.VIDMUSE_DIR
    assert root.is_dir() and not (root / ".git").exists()
    assert vidmuse.upstream_commit() == PINNED
    license_text = (root / "LICENSE").read_text()
    assert "Attribution-NonCommercial 4.0 International" in license_text
    notes = (root / "UPSTREAM_COMMIT.txt").read_text()
    assert "https://github.com/ZeyueT/VidMuse" in notes and "EXCLUDED" in notes
    for required in ("infer.py", "demos/VidMuse_app.py", "audiocraft/models/vidmuse.py", "requirements.txt"):
        assert (root / required).is_file(), required
    media = [p for p in root.rglob("*") if p.suffix.lower() in {".mp4", ".wav", ".mp3", ".bin", ".pt", ".th"}]
    assert media == []


def test_missing_weights_explain_how_to_get_them(tmp_path):
    with pytest.raises(MissingArtifactError, match="hf download HKUSTAudio/VidMuse"):
        vidmuse.check_model_dir(tmp_path)
    args = SimpleNamespace(model_dir=tmp_path, python="python", video_dir=tmp_path, raw_dir=tmp_path / "raw",
                           work_dir=None)
    with pytest.raises(MissingArtifactError):
        vidmuse.run_infer(args)


@requires_ffmpeg
def test_prepare_windows_makes_silent_30s_clips(tmp_path, monkeypatch):
    from vid2vibe.data.config import load_data_config
    from vid2vibe.data.manifest import build_bench_records, write_manifest
    from vid2vibe.data.splits import SplitPlan

    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(tmp_path))
    cfg = load_data_config()
    vid = "benchAAAAAA"
    (tmp_path / "v2m_bench/video").mkdir(parents=True)
    (tmp_path / "v2m_bench/audio").mkdir(parents=True)
    make_long_video(tmp_path / f"v2m_bench/video/{vid}.mp4", seconds=40.0)
    write_wav(tmp_path / f"v2m_bench/audio/{vid}.wav", np.zeros((2, 44_100), np.float32), 44_100)
    plan = SplitPlan(validation_ids=[], train_ids=[], bench_ids=[vid], media={})
    write_manifest(build_bench_records(cfg, plan), cfg.manifests_dir() / "bench.jsonl")
    out = tmp_path / "windows"
    assert vidmuse.prepare_windows(SimpleNamespace(data_config=None, limit=0, out_dir=out)) == 0
    clip = out / f"{vid}_00000000.mp4"
    info = probe(clip)
    assert not info.has_audio and info.duration_s == pytest.approx(30.0, abs=0.1)
    assert json.loads((out / "windows.json").read_text())["crops"] == [f"{vid}_00000000"]


def test_collect_renames_and_checks_sample_rate(tmp_path):
    raw = tmp_path / "raw"
    write_wav(raw / "benchAAAAAA_00000000_output.wav", np.zeros((1, 32_000 * 30), np.float32), 32_000)
    out = tmp_path / "bench"
    assert vidmuse.collect(SimpleNamespace(raw_dir=raw, out_dir=out)) == 0
    assert (out / "benchAAAAAA_00000000.wav").is_file()
    meta = json.loads((out / "collected.json").read_text())
    assert meta["files"][0]["sample_rate"] == 32_000 and meta["vidmuse_commit"] == PINNED
    write_wav(raw / "bad_output.wav", np.zeros((1, 100), np.float32), 44_100)
    with pytest.raises(RuntimeError, match="sample rate"):
        vidmuse.collect(SimpleNamespace(raw_dir=raw, out_dir=out))
