# Vid2Vibe model-building report

Date: 2026-11-17. Scope: `MODEL_BUILDING.md` only. No data was downloaded, no model
was trained, no inference was run, no audio was generated, and no metric was computed.

## Status: PARTIALLY COMPLETE

Every runnable requirement is implemented and tested: 178 tests pass and 0 fail. All
seven completion criteria in `MODEL_BUILDING.md` §11 are met, since §11 accepts "a
documented blocker" for the backend.

One external blocker remains. The Stable Audio Open VAE weights are gated, and the
logged-in Hugging Face token gets HTTP 403. The VAE wrapper is implemented against the
real stable-audio-tools loader, but it has not yet been run on the real checkpoint, so
the VAE encode/decode and sampler/decoder smoke tests (§7.3 items 2 and 5, §9 item 3)
are skipped. See [Blockers](#blockers-and-outstanding-work) for the fix (one license
click, then one command).

## 1. Architecture summary

```text
                  video features (precomputed in MODEL_TRAINING.md; never extracted here)
                                     |
   D-Global: 32 CLIP frames --mean--> Linear+LN --> 1 token  ----------\
   D-Seq:    60 CLIP @2 FPS --> Linear+LN + sinusoidal PE --> 60 tokens --+--> cross-attention
   D-Temporal: D-Seq tokens -------------------------------------------/
               + track [B,2,645] --Conv1d(k5)+SiLU--Linear(zero-init)--> added after DiT project_in

   z_t [B,64,645], t [B] --> stable-audio-tools DiffusionTransformer (12 x 768 x 12, v-objective)
                         --> v [B,64,645]
   CFG (p_drop 0.1, scale 3.0) and 250-step DDIM run in the Vid2Vibe wrapper
   (DDIM via upstream sample_v). Frozen Stable Audio Open VAE <-> 44.1 kHz stereo (separate module).
```

Design decisions and the reasons for them:

| Decision | Reason |
|---|---|
| Use upstream `DiffusionTransformer` as an external pip dependency at a pinned commit | Real backend; MIT license; nothing vendored |
| Run classifier-free guidance (CFG) in Vid2Vibe, not inside the DiT | Upstream CFG keeps additive (`local_add_cond`) conditioning in the unconditional branch, which would leak timing into it. Vid2Vibe's v-space CFG is algebraically equal to upstream vanilla CFG (tested) |
| Inject the temporal signal through a forward hook on `transformer.project_in` | "Add to DiT inputs" in the embedding space, once, before block 0, aligned to latent frames (the timestep token is prepended after `project_in`). Upstream code is not modified |
| D-Seq sinusoidal positions added to tokens | Upstream rotary position covers self-attention only; cross-attention keys have no position (Diff-V2M also adds sinusoidal PE) |
| Reject partially masked token batches | Upstream DiT at this commit discards cross-attention masks. Vid2Vibe raises `UnsupportedBackendFeatureError` instead of silently attending to padding. Full 30 s crops are always all-valid |
| Fix latents at 645 frames = 1,320,960 samples | 30 s × 44.1 kHz = 1,323,000 is not a multiple of 2048: raw encoding floors to 645 (proposal and Diff-V2M convention), while upstream `preprocess_audio_for_encoder` pads to 646. Use `crop_to_latent_grid` |
| Exclude `seconds_start` / `seconds_total` conditioning | The proposal conditions on video frames only (`c(V)`), and all crops are 30 s |
| Default CLIP width `clip_feature_dim: 512` | Matches Diff-V2M's semantic conditioner (CLIP ViT-B). Set it to the real extractor's width in the training phase |
| Temporal branch: hidden 128, kernel 5 (±2 frames, about ±93 ms), SiLU | Not specified in the proposal. A small local conv that preserves frame alignment (odd kernel, stride 1) |
| D-Global frames span the crop by default (`frame_span: crop`) | The proposal says "across the video"; MODEL_TRAINING.md says "relevant video interval". Recorded as metadata for the data phase to confirm |

## 2. Files

Created (all inside `src/`; no existing project file was modified):

| Path | Purpose |
|---|---|
| `vid2vibe/__init__.py` | `build_model(variant or config)` |
| `vid2vibe/common/contracts.py` | Geometry constants, timelines, `CropWindow`, `TemporalTrackSpec`, typed inputs, validators, errors |
| `vid2vibe/common/config.py` | Strict YAML schema, proposal-default enforcement, cross-variant identity check |
| `vid2vibe/common/conditioning_interface.py` | `ConditioningOutput`, CFG keep/null semantics, `BaseConditioner`, projection, sinusoidal PE |
| `vid2vibe/common/diffusion_interface.py` | `VObjective`, `classifier_free_guidance`, `DDIMSampler` (upstream), `SharedDiT` (upstream DiT wrapper) |
| `vid2vibe/common/vae_interface.py` | `FrozenStableAudioOpenVAE`: config check, strict loading, frozen encode/decode |
| `vid2vibe/common/base_model.py` | `Vid2VibeLatentDiffusion`: conditioning, CFG, guided velocity, sampling entry point |
| `vid2vibe/common/upstream.py` | Provenance (commits, licenses) and guarded backend imports |
| `vid2vibe/d_global/{__init__,conditioner,model}.py`, `config.yaml`, `README.md` | D-Global |
| `vid2vibe/d_seq/{__init__,conditioner,model}.py`, `config.yaml`, `README.md` | D-Seq |
| `vid2vibe/d_temporal/{__init__,conditioner,temporal_branch,model}.py`, `config.yaml`, `README.md` | D-Temporal |
| `tests/conftest.py`, `tests/_helpers.py`, `tests/*/__init__.py` | Fixtures and synthetic builders |
| `tests/architecture/test_{configs,contracts,dit_backend,v_objective_and_sampler,vae_interface}.py` | Architecture tests |
| `tests/conditioning/test_{d_global,d_seq,d_temporal,cfg,metadata}.py` | Conditioning tests |
| `tests/integration/test_{backend_provenance,repository_hygiene,backend_smoke}.py` | Integration tests |
| `tests/evaluation/README.md` | Reserved for MODEL_TRAINING.md metric tests (see §8) |
| `pyproject.toml`, `requirements-lock.txt`, `.gitignore` | Package metadata, pytest config, exact environment, media/checkpoint ignores |
| `MODEL_BUILD_PROGRESS.md`, `MODEL_BUILD_REPORT.md` | Recovery log and this report |

Outside the repository (never committed): environment `~/vid2vibe_data/envs/vid2vibe`,
upstream clones `~/vid2vibe_data/third_party/`, logs `~/vid2vibe_data/logs/`.

## 3. Variant status

| Variant | Status | Verified by tests |
|---|---|---|
| D-Global | Implemented and tested | Exactly one token `[B,1,768]`; equals projection of the (masked) mean; frame permutation has no effect; masked frames ignored; wrong frame counts and widths fail; temporal, onset, reference-audio and Sync Gain inputs rejected; end-to-end velocity `[B,64,645]` |
| D-Seq | Implemented and tested | 60 tokens `[B,60,768]`; token `i` = proj(frame `i`) + PE(`i`) (order preserved); positions distinct; timestamps 0.25 to 29.75 s at 0.5 s steps; masks preserved and padding zeroed; lengths 1/30/59/61/120 and 1 FPS timelines fail; reversing token order changes the velocity |
| D-Temporal | Implemented and tested | Accepts exactly `[B,2,645]`; 1 or 3 channels, channels-last, and 644/646 frames fail; track metadata must match the config; state dict = D-Seq + `temporal_branch.*`; zero-init output **bit-identical** to D-Seq, including guided velocity; projection gets a gradient at init; with a controlled nonzero projection, time permutation and channel swap change the response, and the response is shift-equivariant and localized at the cut; CFG drop removes the timing signal |

Parameter counts: DiT 143,742,464; CLIP conditioner 395,520; temporal branch 100,480.
D-Global and D-Seq total 144,137,984; D-Temporal 144,238,464.

## 4. Shared backend integration

| Component | Status |
|---|---|
| DiT | **Connected and functional.** Real `stable_audio_tools.models.dit.DiffusionTransformer` (continuous transformer, 12 layers, 768 dims, 12 heads of 64, cross-attention in every block, `project_in` 64→768). Synthetic forward passes run on CPU and on Apple MPS (MPS matches CPU within 1e-3) |
| v-objective | Implemented. `alpha, sigma` equal upstream `get_alphas_sigmas`; noise and target equal the upstream training-wrapper formulas; `z_0` and `eps` recovered exactly; endpoints and norm preservation checked |
| CFG | Dropout p = 0.1 (empirical rate 0.1 ± 0.003 over 200k draws), zero-token null condition, guidance 3.0, per-example keep masks |
| DDIM | Upstream `sample_v` on `build_schedule(250, include_endpoint=False)`. An oracle velocity recovers the target latent exactly; the model's `sample_latents` plumbing is tested with an oracle (no DiT inference) |
| VAE | **Wrapper connected; real weights blocked.** Builds the upstream `AudioAutoencoder` from the checkpoint's own config, rejects any geometry mismatch, loads weights strictly (no silent partial loads), keeps the VAE frozen and in eval mode. The geometry check passes against upstream's MIT Oobleck VAE config. The 645-frame claim is verified with the real upstream `OobleckEncoder` stride stack (at reduced width) |

Frozen Stable Audio Open latent geometry, confirmed: 64 channels, 2048× downsampling,
21.533203125 frames/s, 645 frames per 30 s crop, decoding to 1,320,960 samples (29.954 s).

## 5. Dependencies and upstream references

| Item | Version / commit | License | Use |
|---|---|---|---|
| stable-audio-tools | 0.0.20 @ `3241adba4fc2a85cf5b29d9eb68d42f40a28e820` (2026-05-26) | MIT | pip dependency: DiT, Oobleck VAE, v-DDIM |
| Diff-V2M | `5aa9feef9585515ddc8ec82735a0cf79d28b661b` (2026-08-24) | **No license file** | Reference only (VAE geometry, 30 s / 1323000 convention, DiT 1536/24/24 baseline, sinusoidal PE idea). No code copied |
| Stable Audio Open 1.0 | `vae_model.ckpt` (624.5 MB) + `vae_model_config.json` | Stability AI Community License, gated | Frozen VAE (blocked) |
| Python | 3.10.22 (uv) | | Required by stable-audio-tools (`>=3.10,<3.11`) |
| torch / torchaudio | 2.7.1 / 2.7.1 | | Upstream pin |
| numpy | 1.26.4 | | Override: PyWavelets 1.4.1 (upstream pin) uses the NumPy 1.x ABI |
| scipy | 1.14.1 | | Override: the 1.15.3 arm64 wheel's `_spropack` is rejected by the macOS 27 loader |
| pytorch_lightning | 2.5.5 | | Imported by `stable_audio_tools.models.dit` (LoRA module); upstream `train` extra pin |
| pytest / PyYAML | 8.3.5 / 6.0.3 | | Tests and configs |

The full environment is in `requirements-lock.txt` (81 packages). flash-attn is absent
(CUDA-only); upstream falls back to PyTorch SDPA.

## 6. Configuration and tensor-shape verification

- All three `config.yaml` files load through the strict schema; unknown keys, missing
  sections, and type errors are rejected.
- The shared sections (`paths`, `audio_latent`, `vae`, `dit`, `diffusion`, `sampling`)
  are identical in all three files (checked both as parsed dataclasses and as raw YAML)
  and equal the proposal defaults. Any change is rejected unless explicitly overridden.
- D-Seq requires `num_tokens == fps × crop_seconds = 60`; a 1 Hz configuration fails.
- D-Temporal requires channels `(scene_cut_pulse, log_motion_speed)`, a rate equal to the
  latent rate, 645 frames, σ = 50 ms, motion at 8 FPS, `per_video` normalization, and a
  zero-initialized projection.

| Tensor | Contract |
|---|---|
| `z_t`, `v` | `[B, 64, 645]` float |
| `t` | `[B]` float in `[0, 1]` |
| D-Global input / tokens | `[B, 32, F]` → `[B, 1, 768]` |
| D-Seq input / tokens | `[B, 60, F]` → `[B, 60, 768]`, mask `[B, 60]` bool |
| D-Temporal track / additive | `[B, 2, 645]` → `[B, 645, 768]` |
| Audio ↔ latent | `[B, 2, 645·2048]` ↔ `[B, 64, 645]` |

## 7. Tests

Command (from `src/`):

```bash
~/vid2vibe_data/envs/vid2vibe/bin/python -m pytest -p no:cacheprovider -rs
```

Result: **178 passed, 0 failed, 3 skipped** in about 30 s on CPU (one test uses MPS).
Log: `~/vid2vibe_data/logs/pytest_final.log`.

| File | Tests |
|---|---|
| architecture/test_configs.py | 18 |
| architecture/test_contracts.py | 20 |
| architecture/test_dit_backend.py | 21 (incl. MPS) |
| architecture/test_v_objective_and_sampler.py | 14 |
| architecture/test_vae_interface.py | 17 |
| conditioning/test_cfg.py | 12 |
| conditioning/test_d_global.py | 20 |
| conditioning/test_d_seq.py | 17 |
| conditioning/test_d_temporal.py | 21 |
| conditioning/test_metadata.py | 9 |
| integration/test_backend_provenance.py | 5 |
| integration/test_repository_hygiene.py | 4 |
| integration/test_backend_smoke.py | 3 (**all skipped**) |

Skipped, not counted as passing:

1. `test_vae_loads_frozen`: **BLOCKED** (no checkpoint, HTTP 403) and **DEFERRED** (opt-in).
2. `test_vae_encode_decode_round_trip_shapes`: **BLOCKED** and **DEFERRED** (same reasons).
3. `test_sampler_decoder_smoke`: **BLOCKED** (no CUDA GPU, no checkpoint).

Debugging during this phase:

- Handing a D-Global config to `DSeqModel` raised an `AttributeError` before the variant
  check ran. Fixed: every variant now calls `check_config` before building modules.
- The environment issues are listed in §5.

The tests use synthetic tensors only. Behavioral tests perturb the weights that upstream
zero-initializes: upstream zero-initializes every block output, so an untrained DiT
provably ignores conditioning, and the tests check that too. No test reads media,
downloads anything, or computes a metric.

## 8. Conflicts in the specification and how they were resolved

1. **§7.3 vs §10.** §7.3 asks for a VAE encode/decode and a sampler/decoder smoke test;
   §10 forbids VAE encoding and inference. Resolved conservatively: both are written as
   tests that are opt-in (`VID2VIBE_RUN_BACKEND_SMOKE=1`), use an in-memory 440 Hz tone,
   and save nothing. They are currently also blocked by the missing checkpoint.
2. **Test directories.** §2 lists `tests/{architecture,conditioning,integration}`; §3
   lists `tests/{architecture,conditioning,evaluation}`. All four exist. `evaluation/`
   holds only a README, because metric tests belong to MODEL_TRAINING.md.
3. **`temporal_branch.py` ownership.** The proposal says the team will hand-write and
   validate this file. It was implemented here because the run instructions required
   it; the team should review it and take ownership before training.
4. **645 vs 646 frames.** See §1. 645 is fixed and verified; it is the convention to use
   when encoding latents in the data phase.

## Blockers and outstanding work

| # | Blocker | Fix | Unblocks |
|---|---|---|---|
| 1 | `stabilityai/stable-audio-open-1.0` returns HTTP 403 for the logged-in account (license not accepted, or the token lacks gated-repo read access) | Accept the license on the model page; use a token that can read gated repos; then run the download command below | VAE load, encode/decode, latent-shape check on real weights |
| 2 | No CUDA GPU on this Mac (M3 Pro) | Run on the training GPU machine | §7.3 sampler/decoder smoke test |

```bash
hf download stabilityai/stable-audio-open-1.0 vae_model.ckpt vae_model_config.json --local-dir ~/vid2vibe_data/checkpoints/pretrained/stable-audio-open-1.0
```

```bash
cd src && VID2VIBE_RUN_BACKEND_SMOKE=1 ~/vid2vibe_data/envs/vid2vibe/bin/python -m pytest tests/integration/test_backend_smoke.py -rs
```

Not done, and out of scope for this phase: track construction from TransNet V2 / RAFT
outputs, the dataloader, the training loop, EMA, optimizer setup, checkpointing,
inference, and metrics.

## 9. Completion criteria (`MODEL_BUILDING.md` §11)

| Criterion | Met | Evidence |
|---|---|---|
| All project-owned model and test files are under `src/` | Yes | `git status` shows only `src/`; hygiene test |
| The three variant contracts and configurations exist | Yes | `vid2vibe/d_*/config.yaml`, typed inputs in `contracts.py` |
| The shared interfaces document the proposal's latent and conditioning shapes | Yes | `contracts.py` docstring, variant READMEs, §6 |
| Architecture tests pass | Yes | 178 passed, 0 failed |
| `src/` contains no downloaded data or checkpoints | Yes | `test_no_media_or_checkpoints_in_src`, `test_no_large_files_in_src` |
| The functional VAE/DiT backend is connected, or a blocker is documented | Yes | DiT connected; VAE blocker documented above |
| No model has been trained and no final benchmark result is claimed | Yes | No training loop; no checkpoints; no metrics |

§9 functional validation: items 1, 2, and 4 to 10 pass. Item 3 (VAE encode/decode) is
blocked. §6 items 1 to 8 all pass.

## 10. Prerequisites for `MODEL_TRAINING.md`

1. Clear blocker 1 and run the VAE smoke tests. Do this before encoding any latents.
2. Get access to a CUDA GPU (also needed for VidMuse replication and training).
3. Have the team review `d_temporal/temporal_branch.py`, as the proposal commits to.
4. Fix the CLIP model and set `clip_feature_dim` (all three configs together; the
   shared-identity test will catch drift in the backend sections, not in conditioning).
5. Confirm the D-Global frame span (crop vs full video) and record it in feature metadata.
6. Encode latents on the 645-frame grid (`crop_to_latent_grid`) and build temporal tracks
   at frame centers `(k + 0.5) / 21.533203125` s, channels-first.
7. Implement the training loop on top of `Vid2VibeLatentDiffusion`: sample `t`, use
   `objective.add_noise` and `objective.target`, apply `sample_cfg_keep`, then
   `model(z_t, t, inputs, keep=keep)`.
8. The root README describes a vendored `VidMuse/` directory that does not exist yet;
   it is needed for Phase A replication.
