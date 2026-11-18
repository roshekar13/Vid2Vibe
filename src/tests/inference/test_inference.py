"""Duration policy, checkpoint reload, latent sampling, and the blocked decode path."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vid2vibe.common import contracts as C
from vid2vibe.data.config import load_data_config
from vid2vibe.inference.duration import (
    EVAL_WINDOW_SECONDS,
    eval_window_samples,
    fit_to_duration,
    requested_samples,
    trim_to_eval_window,
)
from vid2vibe.inference.generate import generate_latents, load_trained_model, main as generate_main
from vid2vibe.training.config import load_train_config, train_config_from_dict
from vid2vibe.training.synthetic import tiny_train_config_dict, tiny_variant_config, write_synthetic_root
from vid2vibe.training.trainer import Trainer


def test_latent_grid_is_shorter_than_thirty_seconds():
    assert EVAL_WINDOW_SECONDS == pytest.approx(29.95374, abs=1e-5)
    assert eval_window_samples(44_100) == C.LATENT_GRID_SAMPLES == 1_320_960
    assert eval_window_samples(32_000) == 958_519
    assert eval_window_samples(16_000) == 479_259
    assert requested_samples(30.0) == 1_323_000


def test_fit_to_duration_pads_with_fade_and_trims():
    audio = np.ones((2, C.LATENT_GRID_SAMPLES), dtype=np.float32)
    padded = fit_to_duration(audio, requested_samples(30.0))
    assert padded.shape == (2, 1_323_000)
    assert np.all(padded[:, C.LATENT_GRID_SAMPLES:] == 0)
    assert padded[0, C.LATENT_GRID_SAMPLES - 1] == pytest.approx(0.0, abs=1e-6)  # end of the 10 ms fade
    assert padded[0, C.LATENT_GRID_SAMPLES - 441] == pytest.approx(1.0, abs=1e-2)
    assert np.all(padded[:, : C.LATENT_GRID_SAMPLES - 441] == 1)
    trimmed = fit_to_duration(padded, 44_100)
    assert trimmed.shape == (2, 44_100)
    with pytest.raises(C.ShapeError):
        fit_to_duration(np.ones(10), 5)


def test_trim_to_eval_window():
    assert trim_to_eval_window(np.ones((1, 960_000)), 32_000).shape == (1, 958_519)
    assert trim_to_eval_window(np.ones((1, 958_000)), 32_000).shape == (1, 958_519)  # <50 ms short: padded
    with pytest.raises(C.ShapeError):
        trim_to_eval_window(np.ones((1, 900_000)), 32_000)


@pytest.fixture
def trained(tmp_path, monkeypatch):
    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(tmp_path))
    write_synthetic_root(tmp_path, num_train=4, num_val=2)
    cfg = train_config_from_dict(tiny_train_config_dict(load_train_config().to_dict(), steps=2))
    t = Trainer(model_config=tiny_variant_config(C.Variant.D_TEMPORAL), train_config=cfg,
                data_config=load_data_config(), run_dir=tmp_path / "runs/r", log=False)
    t.train()
    return tmp_path, t


def test_checkpoint_reload_and_seeded_sampling(trained):
    root, t = trained
    model, state = load_trained_model(root / "runs/r/checkpoints/best.pt", device="cpu")
    for k, v in t.ema.model.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k
    records = t.val_records
    data_cfg = load_data_config()
    a = [z for _, z, _ in generate_latents(model, records, data_cfg, steps=3, guidance=3.0, seed=7)]
    b = [z for _, z, _ in generate_latents(model, records, data_cfg, steps=3, guidance=3.0, seed=7)]
    c = [z for _, z, _ in generate_latents(model, records, data_cfg, steps=3, guidance=3.0, seed=8)]
    assert a[0].shape == (64, 645) and all(torch.isfinite(z).all() for z in a)
    assert torch.equal(a[0], b[0]) and not torch.equal(a[0], c[0]) and not torch.equal(a[0], a[1])
    full_state, _ = load_trained_model(root / "runs/r/checkpoints/step_0000002.pt", weights="model", device="cpu")
    assert full_state.variant is C.Variant.D_TEMPORAL


def test_generate_cli_reports_blocked_decode(trained, tmp_path, capsys):
    root, _ = trained
    from vid2vibe.common.config import SharedBackendConfig
    from vid2vibe.common.vae_interface import vae_artifacts_present

    if vae_artifacts_present(SharedBackendConfig()):
        pytest.skip("VAE checkpoint present; the blocked path does not apply")
    code = generate_main(["--checkpoint", str(root / "runs/r/checkpoints/best.pt"), "--split", "val",
                          "--out-dir", str(tmp_path / "out"), "--steps", "2", "--device", "cpu"])
    assert code == 2
    assert "BLOCKED" in capsys.readouterr().out
    assert not list((tmp_path / "out").glob("*.wav"))
