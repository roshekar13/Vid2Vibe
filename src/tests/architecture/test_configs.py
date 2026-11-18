"""Configuration loading, proposal defaults, and cross-variant consistency."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from vid2vibe.common import contracts as C
from vid2vibe.common.config import (
    ConfigError,
    SharedBackendConfig,
    assert_shared_backend_identical,
    config_from_dict,
    config_to_dict,
    default_config_path,
    load_variant_config,
)

SHARED_SECTIONS = ("paths", "audio_latent", "vae", "dit", "diffusion", "sampling")


def _raw(variant: C.Variant) -> dict:
    return yaml.safe_load(default_config_path(variant).read_text())


def test_all_three_configs_load(configs):
    assert set(configs) == set(C.Variant)
    for variant, cfg in configs.items():
        assert cfg.variant is variant
        assert Path(cfg.source_path).parent.name == variant.value


def test_proposal_defaults_are_recorded(configs):
    for cfg in configs.values():
        backend = cfg.backend
        assert (backend.dit.depth, backend.dit.embed_dim, backend.dit.num_heads) == (12, 768, 12)
        assert backend.diffusion.objective == "v"
        assert backend.diffusion.cfg_dropout_prob == pytest.approx(0.1)
        assert backend.sampling.sampler == "ddim" and backend.sampling.steps == 250
        assert backend.sampling.guidance_scale == pytest.approx(3.0)
        assert backend.vae.frozen is True
        assert backend.vae.pretrained_repo == "stabilityai/stable-audio-open-1.0"
        assert backend.audio_latent.latent_channels == 64
        assert backend.audio_latent.latent_frames == 645
        assert backend.audio_latent.latent_rate_hz == pytest.approx(21.533203125)
        assert backend == SharedBackendConfig()


def test_shared_backend_identical_across_variants(configs):
    assert_shared_backend_identical(configs.values())
    raws = {v: _raw(v) for v in C.Variant}
    for section in SHARED_SECTIONS:
        values = [raws[v][section] for v in C.Variant]
        assert values[0] == values[1] == values[2], f"shared section {section!r} differs between YAML files"


def test_variant_conditioning_values(configs):
    g = configs[C.Variant.D_GLOBAL].conditioning
    assert (g.num_frames, g.pooling) == (32, "mean")
    s = configs[C.Variant.D_SEQ].conditioning
    assert (s.num_tokens, s.fps, s.crop_seconds) == (60, 2.0, 30.0)
    t = configs[C.Variant.D_TEMPORAL].conditioning
    assert (t.num_tokens, t.fps) == (60, 2.0)
    assert tuple(t.track.channel_names) == ("scene_cut_pulse", "log_motion_speed")
    assert t.track.cut_pulse_sigma_s == pytest.approx(0.05)
    assert t.track.motion_source_fps == pytest.approx(8.0)
    assert t.track.rate_hz == pytest.approx(44100 / 2048)
    assert t.temporal_branch.in_channels == 2 and t.temporal_branch.zero_init_projection


def test_d_seq_and_d_temporal_share_sequence_settings(configs):
    seq = configs[C.Variant.D_SEQ].conditioning
    temporal = configs[C.Variant.D_TEMPORAL].conditioning
    for name in ("clip_feature_dim", "num_tokens", "fps", "crop_seconds", "frame_convention", "positional_encoding"):
        assert getattr(seq, name) == getattr(temporal, name), name


def test_unknown_key_is_rejected():
    raw = _raw(C.Variant.D_SEQ)
    raw["dit"]["depht"] = 12
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_dict(raw)


def test_missing_section_is_rejected():
    raw = _raw(C.Variant.D_SEQ)
    del raw["sampling"]
    with pytest.raises(ConfigError, match="missing required sections"):
        config_from_dict(raw)


def test_type_mismatch_is_rejected():
    raw = _raw(C.Variant.D_SEQ)
    raw["dit"]["depth"] = "12"
    with pytest.raises(ConfigError, match="integer"):
        config_from_dict(raw)


def test_one_token_per_second_is_rejected():
    raw = _raw(C.Variant.D_SEQ)
    raw["conditioning"]["num_tokens"] = 30
    with pytest.raises(ConfigError, match="num_tokens"):
        config_from_dict(raw)
    raw = _raw(C.Variant.D_SEQ)
    raw["conditioning"]["fps"] = 1.0
    with pytest.raises(ConfigError, match="fps"):
        config_from_dict(raw)


def test_d_global_cannot_carry_temporal_settings():
    raw = _raw(C.Variant.D_GLOBAL)
    raw["conditioning"]["track"] = _raw(C.Variant.D_TEMPORAL)["conditioning"]["track"]
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_dict(raw)


def test_temporal_channel_count_is_fixed():
    raw = _raw(C.Variant.D_TEMPORAL)
    raw["conditioning"]["track"]["channel_names"] = ["scene_cut_pulse", "log_motion_speed", "onsets"]
    with pytest.raises(C.ContractError):
        config_from_dict(raw)
    raw = _raw(C.Variant.D_TEMPORAL)
    raw["conditioning"]["temporal_branch"]["in_channels"] = 3
    with pytest.raises(ConfigError, match="in_channels"):
        config_from_dict(raw)


def test_temporal_rate_must_match_latent_rate():
    raw = _raw(C.Variant.D_TEMPORAL)
    raw["conditioning"]["track"]["rate_hz"] = 8.0
    with pytest.raises(C.ContractError, match="latent rate"):
        config_from_dict(raw)


def test_latent_frames_must_match_crop_geometry():
    raw = _raw(C.Variant.D_SEQ)
    raw["audio_latent"]["latent_frames"] = 646
    with pytest.raises(ConfigError, match="645"):
        config_from_dict(raw)


def test_changed_shared_default_is_rejected(tmp_path):
    raw = _raw(C.Variant.D_SEQ)
    raw["dit"]["depth"] = 24
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="proposal defaults"):
        load_variant_config(path)
    assert load_variant_config(path, enforce_proposal_defaults=False).backend.dit.depth == 24


def test_cross_variant_drift_is_detected(configs):
    drifted = copy.deepcopy(_raw(C.Variant.D_TEMPORAL))
    drifted["sampling"]["guidance_scale"] = 4.0
    cfg = config_from_dict(drifted)
    with pytest.raises(ConfigError, match="guidance_scale"):
        assert_shared_backend_identical([configs[C.Variant.D_SEQ], cfg])


def test_vae_cannot_be_unfrozen():
    raw = _raw(C.Variant.D_SEQ)
    raw["vae"]["frozen"] = False
    with pytest.raises(ConfigError, match="frozen"):
        config_from_dict(raw)


def test_config_round_trips_through_dict(configs):
    for cfg in configs.values():
        rebuilt = config_from_dict(config_to_dict(cfg))
        assert rebuilt.backend == cfg.backend and rebuilt.conditioning == cfg.conditioning


def test_data_paths_resolve_under_data_root(configs, tmp_path):
    paths = configs[C.Variant.D_SEQ].backend.paths
    env = {"VID2VIBE_DATA_ROOT": str(tmp_path)}
    assert paths.data_root(env) == tmp_path.resolve()
    assert paths.vae_dir(env) == tmp_path.resolve() / "checkpoints/pretrained/stable-audio-open-1.0"
    repo_root = Path(__file__).resolve().parents[3]
    default_root = paths.data_root({})
    assert repo_root not in default_root.parents, "default data root must be outside the repository"
