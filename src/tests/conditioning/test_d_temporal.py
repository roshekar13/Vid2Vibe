"""D-Temporal: 60 tokens + exactly two latent-rate channels; zero-init equals D-Seq;
a controlled nonzero branch responds to temporal structure."""

from __future__ import annotations

import pytest
import torch

from vid2vibe.common import contracts as C

from .. import _helpers as H


def _enable_branch(model, seed: int = 30, std: float = 0.05):
    """Controlled test setup: give the zero-initialized projection nonzero weights."""
    with torch.no_grad():
        g = H.generator(seed)
        proj = model.temporal_branch.projection
        proj.weight.copy_(torch.randn(proj.weight.shape, generator=g) * std)
        proj.bias.copy_(torch.randn(proj.bias.shape, generator=g) * std)
    return model


@pytest.fixture(scope="module")
def active_temporal(active_pair):
    return _enable_branch(H.clone(active_pair[1]))


def test_accepts_sixty_tokens_and_two_channels(d_temporal_model):
    cond = d_temporal_model.condition(H.temporal_inputs(2))
    assert cond.tokens.shape == (2, 60, 768) and cond.mask.shape == (2, 60)
    assert cond.temporal_track.shape == (2, 2, 645)
    assert d_temporal_model.num_semantic_tokens == 60


@pytest.mark.parametrize("shape", [(2, 1, 645), (2, 3, 645), (2, 645, 2), (2, 2, 644), (2, 2, 646), (2, 2, 60), (2, 645)])
def test_wrong_track_shape_fails(d_temporal_model, shape):
    inputs = C.TemporalConditioningInputs(clip=H.clip_sequence(2), track=C.TemporalTrack(values=torch.zeros(shape)))
    with pytest.raises(C.ShapeError):
        d_temporal_model.condition(inputs)


def test_track_batch_must_match_tokens(d_temporal_model):
    inputs = C.TemporalConditioningInputs(clip=H.clip_sequence(2), track=C.TemporalTrack(values=torch.zeros(3, 2, 645)))
    with pytest.raises(C.ShapeError):
        d_temporal_model.condition(inputs)


def test_track_metadata_must_match_config(d_temporal_model):
    for change in ({"cut_pulse_sigma_s": 0.1}, {"motion_normalization": C.MotionNormalization.PER_CROP}, {"motion_source_fps": 4.0}):
        spec = C.TemporalTrackSpec(**change)
        inputs = C.TemporalConditioningInputs(
            clip=H.clip_sequence(1), track=C.TemporalTrack(values=H.temporal_track(1), spec=spec)
        )
        with pytest.raises(C.ContractError, match="metadata"):
            d_temporal_model.condition(inputs)


def test_track_spec_rejects_wrong_channels_or_rate():
    with pytest.raises(C.ContractError):
        C.TemporalTrackSpec(channel_names=("scene_cut_pulse",))
    with pytest.raises(C.ContractError):
        C.TemporalTrackSpec(channel_names=("scene_cut_pulse", "log_motion_speed", "onsets"))
    with pytest.raises(C.ContractError, match="latent rate"):
        C.TemporalTrackSpec(rate_hz=8.0)
    with pytest.raises(C.ContractError):
        C.TemporalTrackSpec(num_frames=30)


def test_rejects_d_seq_only_inputs_and_forbidden_signals(d_temporal_model):
    with pytest.raises(C.ContractError):
        d_temporal_model.condition(H.clip_sequence(1))
    for key in ("onsets", "reference_audio", "sync_gain", "beats"):
        batch = {"clip_sequence": torch.zeros(1, 60, 512), "temporal_track": torch.zeros(1, 2, 645), key: 0}
        with pytest.raises(C.ForbiddenInputError):
            d_temporal_model.conditioner.inputs_from_batch(batch)
    ok = {"clip_sequence": torch.zeros(1, 60, 512), "temporal_track": torch.zeros(1, 2, 645)}
    assert d_temporal_model.conditioner.inputs_from_batch(ok).track.values.shape == (1, 2, 645)


def test_state_dict_is_d_seq_plus_temporal_branch(d_seq_model, d_temporal_model):
    seq_keys = set(d_seq_model.state_dict())
    temporal_keys = set(d_temporal_model.state_dict())
    assert seq_keys < temporal_keys
    assert all(k.startswith("temporal_branch.") for k in temporal_keys - seq_keys)
    assert {k for k in temporal_keys - seq_keys} == {
        "temporal_branch.conv.weight",
        "temporal_branch.conv.bias",
        "temporal_branch.projection.weight",
        "temporal_branch.projection.bias",
    }


def test_branch_architecture(d_temporal_model):
    branch = d_temporal_model.temporal_branch
    assert branch.conv.in_channels == 2 and branch.conv.out_channels == 128
    assert branch.conv.kernel_size == (5,) and branch.conv.padding == (2,) and branch.conv.stride == (1,)
    assert branch.projection.in_features == 128 and branch.projection.out_features == 768
    assert branch.projection_is_zero
    out = branch(H.temporal_track(2))
    assert out.shape == (2, 645, 768) and bool((out == 0).all())


def test_zero_initialized_branch_matches_d_seq_exactly(active_pair):
    d_seq, d_temporal = active_pair
    assert d_temporal.temporal_branch.projection_is_zero
    z, t = H.latents(2), H.timesteps(2)
    seq_inputs = H.clip_sequence(2)
    temporal_inputs = C.TemporalConditioningInputs(clip=seq_inputs, track=C.TemporalTrack(values=H.temporal_track(2) * 5))
    with torch.no_grad():
        v_seq = d_seq(z, t, seq_inputs)
        v_temporal = d_temporal(z, t, temporal_inputs)
        g_seq = d_seq.guided_velocity(z, t, d_seq.condition(seq_inputs))
        g_temporal = d_temporal.guided_velocity(z, t, d_temporal.condition(temporal_inputs))
    assert torch.equal(v_seq, v_temporal)
    assert torch.equal(g_seq, g_temporal)


def test_branch_receives_gradient_at_initialization(active_pair):
    """Zero init must not block learning: the projection gets a nonzero gradient."""
    d_temporal = H.clone(active_pair[1]).train()
    z0, eps, t = H.latents(1, seed=40), H.latents(1, seed=41), H.timesteps(1)
    z_t = d_temporal.objective.add_noise(z0, eps, t)
    loss = d_temporal.objective.loss(d_temporal(z_t, t, H.temporal_inputs(1)), d_temporal.objective.target(z0, eps, t))
    loss.backward()
    proj = d_temporal.temporal_branch.projection
    assert proj.weight.grad is not None and proj.weight.grad.abs().sum() > 0
    assert proj.bias.grad.abs().sum() > 0
    # Upstream through a zero matrix is exactly zero at step 0; it becomes nonzero after the first update.
    assert d_temporal.temporal_branch.conv.weight.grad.abs().sum() == 0


def test_permuting_temporal_features_changes_the_response(active_temporal):
    branch = active_temporal.temporal_branch
    track = H.temporal_track(1)
    perm = torch.randperm(645, generator=H.generator(31))
    permuted = track[:, :, perm]
    with torch.no_grad():
        response = branch(track)
        permuted_response = branch(permuted)
        z, t, clip = H.latents(1), H.timesteps(1), H.clip_sequence(1)
        v = active_temporal(z, t, C.TemporalConditioningInputs(clip=clip, track=C.TemporalTrack(values=track)))
        v_perm = active_temporal(z, t, C.TemporalConditioningInputs(clip=clip, track=C.TemporalTrack(values=permuted)))
    assert (response - permuted_response).abs().max() > 1e-3
    assert (v - v_perm).abs().max() > 1e-4


def test_swapping_channels_changes_the_response(active_temporal):
    track = H.temporal_track(1)
    with torch.no_grad():
        a = active_temporal.temporal_branch(track)
        b = active_temporal.temporal_branch(track.flip(1))
    assert (a - b).abs().max() > 1e-3


def test_response_is_frame_aligned_and_shift_equivariant(active_temporal):
    """A cut pulse moved by s frames moves the branch response by s frames (interior)."""
    branch = active_temporal.temporal_branch
    silent_motion = torch.zeros(645)
    at_10s = torch.stack([H.cut_pulse_track([10.0]), silent_motion])[None]
    shift = 43  # about 2 s at 21.53 Hz
    shifted = torch.roll(at_10s, shifts=shift, dims=-1)
    with torch.no_grad():
        base, moved = branch(at_10s), branch(shifted)
        background = branch(torch.zeros_like(at_10s))
    torch.testing.assert_close(moved[:, 50 + shift : 600], base[:, 50 : 600 - shift], rtol=1e-5, atol=1e-6)
    # The response departs from the background only near the pulse (receptive field +/- 2 frames + pulse width).
    pulse_frame = C.LATENT_TIMELINE.frame_index_at(10.0)
    deviation = (base - background).abs().amax(dim=-1)[0]
    assert deviation[pulse_frame] > 1e-3
    far = torch.cat([deviation[: pulse_frame - 8], deviation[pulse_frame + 8 :]])
    assert far.max() < 1e-6


def test_cfg_drop_removes_the_temporal_signal(active_pair, active_temporal):
    d_seq, _ = active_pair
    z, t = H.latents(2), H.timesteps(2)
    with torch.no_grad():
        dropped = active_temporal(z, t, H.temporal_inputs(2), keep=torch.zeros(2, dtype=torch.bool))
        uncond_seq = d_seq.unconditional_velocity(z, t)
        uncond_temporal = active_temporal.unconditional_velocity(z, t)
        branch_out = active_temporal.temporal_branch(H.temporal_track(2), keep=torch.tensor([True, False]))
    assert torch.equal(dropped, uncond_seq)
    assert torch.equal(uncond_temporal, uncond_seq)
    assert bool((branch_out[1] == 0).all()) and branch_out[0].abs().max() > 0


def test_enabled_branch_differs_from_d_seq(active_pair, active_temporal):
    d_seq, _ = active_pair
    z, t, inputs = H.latents(1), H.timesteps(1), H.temporal_inputs(1)
    with torch.no_grad():
        assert (active_temporal(z, t, inputs) - d_seq(z, t, inputs.clip)).abs().max() > 1e-4
