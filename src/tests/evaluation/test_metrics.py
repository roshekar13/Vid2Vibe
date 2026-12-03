"""FAD math, bootstrap statistics, onset detection, VGGish, and the ImageBind dependency gate."""

from __future__ import annotations

import numpy as np
import pytest

from vid2vibe.common.contracts import BackendUnavailableError
from vid2vibe.evaluation.metrics import (
    bootstrap_fad_difference,
    detect_onsets,
    fad_from_embeddings,
    frechet_distance,
    paired_bootstrap,
    summarize,
)

from .._media import VGGISH_CACHED, click_track


def test_frechet_distance_closed_forms():
    assert frechet_distance(np.array([1.0]), np.array([[4.0]]), np.array([3.0]), np.array([[9.0]])) == \
        pytest.approx((1 - 3) ** 2 + 4 + 9 - 2 * 6)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4000, 8))
    assert fad_from_embeddings([x[:2000]], [x[:2000]]) == pytest.approx(0.0, abs=1e-6)
    shifted = fad_from_embeddings([x[:2000]], [x[:2000] + 0.5])
    assert shifted == pytest.approx(8 * 0.25, rel=1e-3)


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    base = rng.standard_normal(300)
    clear = paired_bootstrap(base + 0.5 + 0.1 * rng.standard_normal(300), base)
    assert clear["excludes_zero"] and clear["ci_low"] > 0.4 and clear["n"] == 300
    null = paired_bootstrap(base + 0.1 * rng.standard_normal(300), base)
    assert not null["excludes_zero"]
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0])


def test_fad_bootstrap_orders_systems():
    rng = np.random.default_rng(2)
    ref = [rng.standard_normal((30, 4)) for _ in range(40)]
    close = [r + 0.05 * rng.standard_normal(r.shape) for r in ref]
    far = [r + 1.0 for r in ref]
    result = bootstrap_fad_difference(ref, close, far, n_boot=200)
    assert result["fad_diff"] < 0 and result["excludes_zero"]


def test_fad_bootstrap_applies_relative_margin(monkeypatch):
    monkeypatch.setattr("vid2vibe.evaluation.metrics.fad_from_embeddings",
                        lambda ref, gen: float(np.mean([x[0, 0] for x in gen])))
    ref = [np.zeros((1, 1)) for _ in range(4)]
    temporal = [np.array([[2.0]]) for _ in ref]
    sequential = [np.array([[2.0]]) for _ in ref]
    result = bootstrap_fad_difference(ref, temporal, sequential, n_boot=20, baseline_scale=1.1)
    assert result["fad_diff"] == pytest.approx(-0.2)
    assert result["ci_high"] == pytest.approx(-0.2)


def test_summarize_ignores_missing():
    s = summarize([1.0, None, 3.0, float("nan")])
    assert s["n"] == 2 and s["mean"] == 2.0
    assert summarize([])["n"] == 0


def test_onsets_found_at_click_times():
    times = [1.0, 2.5, 4.0, 6.2, 8.8]
    onsets = detect_onsets(click_track(times, seconds=10.0), 44_100)
    assert len(onsets) == len(times)
    assert np.max(np.abs(np.sort(onsets) - np.array(times))) < 0.05


@pytest.mark.skipif(not VGGISH_CACHED, reason="VGGish weights not cached (torch.hub harritaylor/torchvggish)")
def test_vggish_embeddings_and_fad_plumbing():
    from vid2vibe.evaluation.metrics import VGGishEmbedder

    embedder = VGGishEmbedder()
    t = np.arange(16_000 * 10) / 16_000
    tone = np.sin(2 * np.pi * 440 * t)[None].astype(np.float32)
    noise = np.random.default_rng(3).standard_normal((1, t.size)).astype(np.float32) * 0.3
    a, b = embedder.embed(tone, 16_000), embedder.embed(noise, 16_000)
    assert a.shape[1] == 128 and 9 <= a.shape[0] <= 11
    assert fad_from_embeddings([a, a], [a, a]) == pytest.approx(0.0, abs=1e-3)
    assert fad_from_embeddings([a], [b]) > 1.0


def test_imagebind_is_gated_with_instructions():
    try:
        import imagebind  # noqa: F401
    except ImportError:
        from vid2vibe.evaluation.metrics import ImageBindScorer

        with pytest.raises(BackendUnavailableError, match="ImageBind is not installed"):
            ImageBindScorer(device="cpu")
    else:  # pragma: no cover - only on machines with ImageBind
        pytest.skip("ImageBind installed; scorer runs on the GPU machine")
