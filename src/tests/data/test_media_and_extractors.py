"""Real ffmpeg, TransNet V2, RAFT, CLIP, and Demucs on synthetic media (no dataset media)."""

from __future__ import annotations

import numpy as np
import pytest

from vid2vibe.common import contracts as C
from vid2vibe.data.media import (
    cut_video_window,
    decode_audio,
    decode_frames,
    discover_videos,
    extract_audio_wav,
    probe,
    read_wav,
    write_wav,
)

from .._media import CLIP_CACHED, HTDEMUCS_CACHED, RAFT_CACHED, make_cut_video, make_long_video, \
    make_static_then_moving, requires_ffmpeg

pytestmark = requires_ffmpeg


@pytest.fixture(scope="module")
def cut_video(tmp_path_factory):
    return make_cut_video(tmp_path_factory.mktemp("media") / "cuts.mp4")


@pytest.fixture(scope="module")
def long_video(tmp_path_factory):
    return make_long_video(tmp_path_factory.mktemp("media") / "abcdefghijk.mp4")


def test_probe(cut_video, tmp_path):
    info = probe(cut_video)
    assert info.duration_s == pytest.approx(10.0, abs=0.05)
    assert info.has_video and info.has_audio and info.fps == 25.0 and (info.width, info.height) == (160, 90)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"garbage")
    with pytest.raises(C.ContractError, match="ffprobe failed"):
        probe(bad)
    with pytest.raises(C.MissingArtifactError):
        probe(tmp_path / "missing.mp4")


def test_decode_frames_counts_and_crop(long_video):
    frames = decode_frames(long_video, start_s=10.25, duration_s=30.0, fps=2.0, size=(224, 224), max_frames=60,
                           crop_square=True)
    assert frames.shape == (60, 224, 224, 3) and frames.dtype == np.uint8
    few = decode_frames(long_video, start_s=0.0, duration_s=1.0, fps=8.0, size=(64, 36))
    assert few.shape == (8, 36, 64, 3)


def test_audio_decode_extract_and_wav_io(long_video, tmp_path):
    audio = decode_audio(long_video, sample_rate=44_100, channels=2, start_s=5.0, duration_s=2.0)
    # ffmpeg's sine source has amplitude 1/8; after AAC the peak is about 0.09 (non-silent is what matters)
    assert audio.shape == (2, 88_200) and audio.dtype == np.float32 and np.abs(audio).max() > 0.05
    wav = extract_audio_wav(long_video, tmp_path / "a.wav")
    data, sr = read_wav(wav)
    assert sr == 44_100 and data.shape[0] == 2 and abs(data.shape[1] / sr - 45.0) < 0.1
    out = write_wav(tmp_path / "w.wav", audio, 44_100)
    back, sr2 = read_wav(out)
    np.testing.assert_allclose(back, audio, atol=1e-6)


def test_window_cut_is_silent_and_exact(long_video, tmp_path):
    clip = cut_video_window(long_video, tmp_path / "w.mp4", start_s=7.5, duration_s=30.0)
    info = probe(clip)
    assert not info.has_audio and info.duration_s == pytest.approx(30.0, abs=0.1)


def test_discover_videos(tmp_path):
    (tmp_path / "abcdefghijk.mp4").write_bytes(b"x")
    (tmp_path / "abcdefghijk.f251.webm.part").write_bytes(b"x")
    (tmp_path / "toolong12345.mp4").write_bytes(b"x")
    found, odd = discover_videos([tmp_path, tmp_path / "missing"])
    assert list(found) == ["abcdefghijk"] and len(odd) == 2


def test_transnetv2_finds_synthetic_cuts(cut_video):
    from vid2vibe.data.extract import CutDetector

    result = CutDetector().detect(cut_video)
    assert result["cut_times_s"] == pytest.approx([4.0, 7.0], abs=1 / 25 + 1e-6)
    assert result["fps"] == 25.0 and result["detector"].startswith("transnetv2")


@pytest.mark.skipif(not RAFT_CACHED, reason="RAFT-small weights not cached (torchvision downloads 4 MB)")
def test_raft_motion_is_higher_for_moving_content(tmp_path):
    from vid2vibe.data.extract import MotionExtractor, motion_sample_times

    video = make_static_then_moving(tmp_path / "motion.mp4")
    log_speed, meta = MotionExtractor(device="cpu", batch_size=8).extract(video)
    times = motion_sample_times(log_speed.size, meta)
    assert log_speed.size == 8 * 8 - 1 and meta["fps"] == 8.0
    static = log_speed[times < 3.8].mean()
    moving = log_speed[times > 4.2].mean()
    assert moving > static + 1.0


@pytest.mark.skipif(not CLIP_CACHED, reason="CLIP ViT-B/32 weights not cached")
def test_clip_features_shape_and_norm(long_video):
    from vid2vibe.data.extract import ClipFeatureExtractor

    extractor = ClipFeatureExtractor(device="cpu")
    crop = C.CropWindow("abcdefghijk", 5.0)
    seq = extractor.sequence(long_video, crop)
    glob = extractor.global_frames(long_video, crop)
    assert seq.shape == (60, 512) and glob.shape == (32, 512)
    np.testing.assert_allclose(np.linalg.norm(seq, axis=1), 1.0, atol=1e-4)
    assert not np.allclose(seq[0], seq[-1])


@pytest.mark.skipif(not HTDEMUCS_CACHED, reason="htdemucs weights not cached")
def test_demucs_two_stem_separation(tmp_path):
    from vid2vibe.data.extract import separate_no_vocals

    rng = np.random.default_rng(0)
    audio = (0.1 * rng.standard_normal((2, 44_100 * 4))).astype(np.float32)
    wav = write_wav(tmp_path / "mix.wav", audio, 44_100)
    stem = separate_no_vocals(wav, tmp_path / "stem.wav", device="cpu")
    data, sr = read_wav(stem)
    assert sr == 44_100 and data.shape == audio.shape


def test_loudness_normalization():
    from vid2vibe.data.extract import normalize_loudness

    t = np.arange(44_100 * 5) / 44_100
    tone = np.stack([0.01 * np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32)
    out, info = normalize_loudness(tone, 44_100)
    assert info["gain_db"] > 0 and np.abs(out).max() <= 0.99 + 1e-6
    silent, info2 = normalize_loudness(np.zeros((2, 44_100), np.float32), 44_100)
    assert info2["gain_db"] == 0.0 and not silent.any()
