"""End-to-end scoring on a synthetic mini-benchmark (generated media, known cut times)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vid2vibe.data.artifacts import artifact_relpath, save_json
from vid2vibe.data.config import load_data_config
from vid2vibe.data.manifest import build_bench_records, write_manifest
from vid2vibe.data.media import write_wav
from vid2vibe.data.splits import SplitPlan
from vid2vibe.evaluation.evaluate import main as evaluate_main

from .._media import VGGISH_CACHED, click_track, make_long_video, requires_ffmpeg

pytestmark = requires_ffmpeg
IDS = ["benchAAAAAA", "benchBBBBBB", "benchCCCCCC"]
CUTS = [2.0, 5.5, 9.0, 13.0, 17.5, 22.0, 26.0]


@pytest.fixture(scope="module")
def bench_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench_root")
    mp = pytest.MonkeyPatch()
    mp.setenv("VID2VIBE_DATA_ROOT", str(root))
    cfg = load_data_config()
    (root / "v2m_bench/video").mkdir(parents=True)
    (root / "v2m_bench/audio").mkdir(parents=True)
    for vid in IDS:
        make_long_video(root / f"v2m_bench/video/{vid}.mp4", seconds=32.0, with_audio=False)
        write_wav(root / f"v2m_bench/audio/{vid}.wav", click_track(CUTS, seconds=32.0), 44_100)
        save_json(cfg.derived_root("bench") / artifact_relpath("cuts", vid),
                  {"video_id": vid, "cut_times_s": CUTS, "detector": "synthetic ground truth"})
    plan = SplitPlan(validation_ids=[], train_ids=[], bench_ids=IDS, media={})
    write_manifest(build_bench_records(cfg, plan), cfg.manifests_dir() / "bench.jsonl")
    yield root, cfg
    mp.undo()


def _system_dir(root, name, times):
    out = root / "outputs" / name
    for vid in IDS:
        write_wav(out / f"{vid}_00000000.wav", click_track(times, seconds=30.0)[:, :1_320_960], 44_100)
    return out


def test_score_and_compare(bench_root, monkeypatch):
    root, cfg = bench_root
    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(root))
    metrics = "sync_gain,fad" if VGGISH_CACHED else "sync_gain"
    out_root = root / "outputs/metrics"
    assert evaluate_main(["score", "--system", "ground_truth", "--out-root", str(out_root), "--metrics", metrics]) == 0
    aligned = _system_dir(root, "aligned", CUTS)
    rng = np.random.default_rng(0)
    shuffled = _system_dir(root, "random", sorted(rng.uniform(0.5, 29.0, size=len(CUTS))))
    for name, path in (("aligned", aligned), ("random", shuffled)):
        assert evaluate_main(["score", "--system", name, "--audio-dir", str(path), "--out-root", str(out_root),
                              "--metrics", metrics]) == 0
    gt = json.loads((out_root / "ground_truth/aggregate.json").read_text())
    good = json.loads((out_root / "aligned/aggregate.json").read_text())
    bad = json.loads((out_root / "random/aggregate.json").read_text())
    assert gt["n_windows"] == 3 and gt["sync_gain"]["qualified_windows"] == 3
    assert gt["protocol"]["window_s"] == pytest.approx(29.95374, abs=1e-5)
    assert good["sync_gain"]["mean"] > 0.5 and good["sync_gain"]["mean"] > bad["sync_gain"]["mean"] + 0.3
    rows = [json.loads(l) for l in (out_root / "aligned/per_video.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(r["sync_gain"]["n_cuts"] == len(CUTS) for r in rows)
    if VGGISH_CACHED:
        assert good["fad"] == pytest.approx(0.0, abs=0.5) and good["fad_n_windows"] == 3
    assert evaluate_main(["compare", "--out-root", str(out_root), "--a", "aligned", "--b", "random",
                          "--fad-boot", "20"]) == 0
    report = json.loads((out_root / "compare_aligned_vs_random.json").read_text())
    assert report["n_common"] == 3 and report["sync_gain"]["mean_diff"] > 0.3


def test_missing_outputs_fail_unless_allowed(bench_root, monkeypatch, tmp_path):
    root, _ = bench_root
    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(root))
    partial = tmp_path / "partial"
    write_wav(partial / f"{IDS[0]}_00000000.wav", click_track(CUTS, seconds=30.0), 44_100)
    out_root = tmp_path / "metrics"
    assert evaluate_main(["score", "--system", "p", "--audio-dir", str(partial), "--out-root", str(out_root),
                          "--metrics", "sync_gain"]) == 1
    assert evaluate_main(["score", "--system", "p", "--audio-dir", str(partial), "--out-root", str(out_root),
                          "--metrics", "sync_gain", "--allow-missing"]) == 0
    agg = json.loads((out_root / "p/aggregate.json").read_text())
    assert agg["n_windows"] == 1 and len(agg["missing"]) == 2


def test_transition_beat_score_and_compare(bench_root, monkeypatch):
    root, _ = bench_root
    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(root))
    monkeypatch.setattr("vid2vibe.evaluation.evaluate.detect_beats", lambda audio, sr: np.array(CUTS))
    out_root = root / "outputs/tb_metrics"
    for name in ("a", "b"):
        audio_dir = _system_dir(root, name, CUTS)
        assert evaluate_main(["score", "--system", name, "--audio-dir", str(audio_dir), "--out-root",
                              str(out_root), "--metrics", "transition_beat_iou"]) == 0
    agg = json.loads((out_root / "a/aggregate.json").read_text())
    assert agg["transition_beat_iou"]["mean"] == 1.0
    assert agg["protocol"]["transition_beat_iou"]["chance_correction"] is False
    rows = [json.loads(line) for line in (out_root / "a/per_video.jsonl").read_text().splitlines()]
    assert all(row["transition_beat_iou"]["n_matches"] == len(CUTS) for row in rows)
    assert evaluate_main(["compare", "--out-root", str(out_root), "--a", "a", "--b", "b"]) == 0
    report = json.loads((out_root / "compare_a_vs_b.json").read_text())
    assert report["transition_beat_iou"]["mean_diff"] == 0.0
