# Vid2Vibe model status

## Update: E1 decision and data targets

The user chose to proceed with the synchronization research while acknowledging the modest E1 signal. To investigate it, the plan includes the proposed Diff-V2M-inspired rhythm auxiliary loss (not yet implemented) and an optional high-alignment subset selected using training data only; the benchmark metric protocol stays fixed. The requested targets are 200 validation videos, 2,800 training videos, 300 benchmark videos, and 300 reference-audio files. These are target counts, not a claim that all training files have been verified. The baseline-results requirement remains pending.

## Update: E1 data and results

E1 ran on downloaded V2M-bench video and its original reference music on CPU, not the training set or model-generated outputs. Real pairs scored above shifted and mismatched controls, supporting the metric check but not establishing VidMuse or Vid2Vibe model performance. VidMuse and the project variants remain unevaluated. At the latest check the configured training folder contained 363 MP4 files; its final usable count and latents remain to be verified. The user selected a Diff-V2M-inspired auxiliary rhythm training loss; it is not implemented.

## Update: team confirmations and midway baseline requirement

The user confirms that the course approved the dataset, including the training subset; training media has been downloaded and vetted; all three members independently reviewed code against lecture code and notes; and no GPU credits or GPU compute were issued. At inspection the configured training folder contained 355 MP4 files and no training latent files were present; total usable coverage and GPU readiness remain to be verified. Rohan leads modeling/training, Taha data/video, and Ethan baselines/evaluation. Course project details §2.3 explicitly require baseline-model results at midway; VidMuse remains unrun, so its results are pending.

## Update: planned model comparison margins

For D-Temporal versus D-Seq, the user selected at most 10% higher FAD and at most 0.01 lower ImageBind as prospective non-degradation margins. They do not represent training results. The FAD paired bootstrap currently computes only the unscaled difference; extend it for the relative margin before drawing a confidence-based conclusion.

## Update: evaluation reporting

Report FAD, ImageBind, Sync Gain, and the secondary VeM-inspired transition–beat IoU for each system. Compare systems on matched windows for the research questions; no absolute pass/fail thresholds have been set.

## Update: training data and GPU readiness (2026-11-18)

The user confirms the training download is in progress and expected to finish before the midway submission. At the time of inspection, the configured `~/vid2vibe_data/v2m_train/raw/train` contained 103 MP4 files; usable coverage remains to be verified after completion. No GPU access date is confirmed. The pipeline is prepared for GPU setup, but gated VAE weights, training-data preprocessing and latents, and an end-to-end GPU smoke test remain before training can be verified as ready.

## Update: VeM-inspired timing metric (2026-11-18)

Implemented a selectable transition--beat IoU evaluation metric (included in the default scoring set) using TransNet cut times, librosa beat tracking, a 0.5 s tolerance and maximum-cardinality one-to-one matching. Both-empty windows are undefined and excluded. This is a reproducible adaptation of VeM, not a verified reproduction of its implementation. It has no chance correction. It does not change the v-prediction training loss. Model evaluation and a real-data validation of the new metric remain pending.

This file consolidates the project progress and preparation reports. A training-media directory exists locally as of 2026-11-18; download completion and data validity have not been verified. The sections below are dated historical records: their data availability, paths, counts, test results, and next steps reflect when they were written and must not be assumed current. Add future status updates here.

# Model-building progress record

> Training-stage preparation (2026-11-17) is tracked separately in
> [Training preparation record](#training-stage-preparation-report), with commands in
> [Training runbook](MODEL_TRAINING.md#operational-runbook-consolidated).

Recovery log for the `MODEL_BUILDING.md` phase. If a session is interrupted,
inspect `git status` and this file before resuming; do not redo finished steps.
The full results are in `MODEL_BUILD_REPORT.md`.

## Environment (outside the repository)

- Env: `~/vid2vibe_data/envs/vid2vibe` (uv venv, CPython 3.10.22).
- Upstream clones (reference only, not vendored): `~/vid2vibe_data/third_party/`.
- Logs: `~/vid2vibe_data/logs/` (`env_setup.log`, `env_freeze.txt`, `pytest_*.log`).
- Run tests: `cd src && ~/vid2vibe_data/envs/vid2vibe/bin/python -m pytest -rs`.

## Phase status (2026-11-17)

| Phase | Status | Notes |
|---|---|---|
| A. Reconnaissance | done | Specs read; upstreams pinned; SAO weights gated (HTTP 403). |
| Env setup | done | stable-audio-tools@3241adb; scipy 1.14.1, numpy 1.26.4, pytorch_lightning 2.5.5 pins. |
| B. Shared contracts | done | `vid2vibe/common/*` |
| C. Variants | done | D-Global, D-Seq, D-Temporal |
| D. Backend integration | done, except VAE weights | DiT functional; VAE wrapper ready, weights blocked |
| E. Configs and READMEs | done | Shared backend blocks identical |
| F. Tests | done | 181 collected |
| G. Debug and validation | done | 178 passed, 0 failed, 3 skipped (blocked or deferred) |
| Report | done | `MODEL_BUILD_REPORT.md` |

## Problems and fixes

1. SciPy 1.15.3 wheel: `_spropack` dylib rejected by the macOS 27 loader
   (`__thread_bss` zero-fill section). Fixed by pinning `scipy==1.14.1`.
2. PyWavelets 1.4.1 (pinned upstream) compiled against NumPy 1.x; NumPy 2.2.6
   raised `numpy.dtype size changed`. Fixed by pinning `numpy==1.26.4`.
3. `stable_audio_tools.models.dit` imports `pytorch_lightning` via its LoRA
   module; installed `pytorch_lightning==2.5.5` (upstream `train` extra pin).
4. `DSeqModel(<d_global config>)` raised `AttributeError` before the variant check;
   added `check_config` before building any module.

## Remaining

- Blocker: `stabilityai/stable-audio-open-1.0` returns HTTP 403 (license not accepted
  or token scope). After access, download `vae_model.ckpt` and `vae_model_config.json`
  to `~/vid2vibe_data/checkpoints/pretrained/stable-audio-open-1.0` and run
  `VID2VIBE_RUN_BACKEND_SMOKE=1 python -m pytest tests/integration/test_backend_smoke.py`.
- Sampler/decoder smoke test needs a CUDA GPU.


---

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


---

# Training-stage preparation report

Date: 2026-11-17. Scope: everything in `MODEL_TRAINING.md` that can be built and checked
before GPU access. No GPU was rented, no training or benchmark run was launched, nothing
was committed. Commands are in [Training runbook](MODEL_TRAINING.md#operational-runbook-consolidated).

**Bottom line: not training-ready yet.** The code path is implemented and tested on
synthetic data, and partly on real media. A real run still needs three things:

1. **Training videos are not downloaded.** Only the validation set (200 usable) and the
   benchmark (300) exist locally.
2. **The Stable Audio Open VAE is still blocked** (HTTP 403, rechecked today). Without it
   there are no latents to train on and no audio can be decoded.
3. **The GPU-side smoke test has not run.**

## What existed and what was contradictory

| Finding | Detail |
|---|---|
| Existed | `src/` model-building code (untracked, intact), configs, 181 tests; docs; data under `~/vid2vibe_data` |
| Contradiction | README says `VidMuse/` is vendored with `UPSTREAM_COMMIT.txt`; it did not exist. **Fixed** (below). |
| Contradiction | MODEL_TRAINING.md assumes about 2,800 downloaded training videos; `v2m_train/raw/` has only `validation/` (227 files). `audio/`, `stems/`, `features/`, `latents/` are empty. |
| Contradiction | VidMuse `infer.py` passes `duration=30`, but `_do_predictions` overrides it with the full video length. Fixed 30 s windows therefore need pre-cut 30 s clips (implemented). |
| Note | `raw/validation/` has a leftover partial download (`tCb4y5WOvIk.f398.mp4` + `.part`); it is ignored and reported. |

## VidMuse baseline

- **Source:** `Vid2Vibe/VidMuse/` is a clean snapshot of https://github.com/ZeyueT/VidMuse
  at **`1e9296e78a85c4a3f291be37a2d6de42c1d26222`** (2025-06-08). It has no `.git`, its
  LICENSE (CC BY-NC 4.0; non-commercial redistribution with attribution is permitted) is
  kept, and the Meta AudioCraft headers are kept. No source file was modified.
  `VidMuse/UPSTREAM_COMMIT.txt` records all of this.
- **Excluded:** 4 upstream example media files (21 MB), to keep media out of Git. They
  remain in the external clone `~/vid2vibe_data/third_party/VidMuse` (same commit).
- **Weights:** absent. Public on HF `HKUSTAudio/VidMuse` (`state_dict.bin` 7.87 GB; model
  card CC-BY-4.0). The README notes the checkpoint was trained on a private dataset, which
  is a replication caveat.
- **Local run:** not possible on this Mac. `audiocraft==1.2.0` pins torch 2.1.0 and
  imports `xformers` at module load, and xformers has no macOS wheel. The GPU environment
  is in `env/linux-cuda/setup_vidmuse_env.sh`.

## Status

### Implemented and locally verified

| Component | Evidence |
|---|---|
| Split builder: benchmark exclusion, V2M-20K check, validation priority, filters (≥30 s, video+audio), seeded train cap, frozen `splits.json` with hash and tamper check | 8 tests; **real data:** 200 val / 300 bench / 0 train; 31 val candidates not downloaded, 29 usable left unused; no benchmark overlap |
| Crop policies (train: center, 1/video; bench: `[0, 30)`) and strict JSONL manifests (malformed, missing, extra, duplicate, out-of-range, absolute paths) | 24 tests; real manifests built (200 val, 300 bench crops) |
| Artifact format with shape, dtype, NaN, crop-ID, crop-start, rate and track-spec checks | 14 malformed-artifact cases each raise a named error |
| D-Temporal track construction (50 ms cut pulses at latent-frame centers, per-video z-scored log RAFT speed, crop-relative) | 12 alignment tests |
| Extractors: ffmpeg probe/decode/cut, TransNet V2, RAFT-small, CLIP ViT-B/32, Demucs htdemucs, BS.1770 loudness | Real tools on synthetic media (TransNet V2 finds cuts at exactly 4.0 s and 7.0 s); **real data:** 2 bench crops + 1 val video through clip/cuts/motion/tracks/audio/stems; `verify` passes |
| Manifest dataset and collate (no downloads, no regeneration; fails at init on missing files) | 21 tests |
| Trainer: v-loss, CFG dropout 0.1, AdamW 1e-4 / (0.9, 0.999) / 1e-3, InverseLR, EMA 0.9999, grad accumulation, validation on fixed noise, `best.pt` by EMA val loss, retention, `run.json`, `metrics.jsonl` | 13 tests, including one **full-size** optimizer step per variant |
| Resume | Resumed run is **bit-identical** to an uninterrupted one (model, EMA, optimizer, scheduler); refuses changed config, variant, or manifest |
| Init policy | `scratch` gives identical shared weights across variants (tested). D-Temporal ← D-Seq is available; any other cross-variant init is refused |
| Inference plumbing: checkpoint reload, seeded DDIM sampling, duration policy | 5 tests; decode path reports BLOCKED |
| Sync Gain | 8 sanity tests (aligned high, random about 0, dense onsets about 0, offset found by lag analysis, symmetric τ, ≥5 cuts, seeded shifts in [2, L−2]) |
| FAD math, paired and FAD bootstrap, onsets, VGGish | Closed-form and synthetic tests; real VGGish embeddings |
| End-to-end scoring CLI | Synthetic mini-benchmark (aligned > random); **real data:** ground truth on 2 bench windows, deterministic across reruns |
| Local smoke CLI | `training.smoke` passes (reduced, and **full-size 144M**: train → save → resume → reload → sample) |
| macOS lock | Existing lock and updated lock each verified by a fresh-venv sync and imports on this Mac |

### Implemented but blocked from full verification

| Component | Blocker |
|---|---|
| VAE latent encoding (`prepare latents`) and audio decoding (`inference.generate`) | Stable Audio Open VAE: **HTTP 403** today. Both stop with BLOCKED and the exact fix |
| ImageBind scorer | Not installed locally; needs `imagebind` plus a 4.5 GB checkpoint (CC-BY-NC). Tested only that it fails with install instructions |
| VidMuse `infer` wrapper | Needs the VidMuse environment (Linux/CUDA) and 7.87 GB weights; window prep and output collection are tested |
| GPU smoke test (`training.gpu_smoke`) | Needs CUDA, the VAE, and real latents. **Not run** |
| Linux locks (`env/linux-cuda/*.lock.txt`) | Resolved for x86_64 Linux with uv; **not install-tested** (first test is `setup_train_env.sh`) |

### Not implemented, with reason

| Item | Reason |
|---|---|
| Training-media download | Out of scope (you said not to download; YouTube terms are a staff question) |
| FD/KL, CLAP Density/Coverage, BCS/BHS | Optional in MODEL_TRAINING.md §7.2. Not added without a verified implementation |
| Caption2Music, Diff-V2M baseline runs | Optional (§8 E3, E5). Diff-V2M has no license and a 23 GB checkpoint |
| Multi-GPU / distributed training | Single-GPU loop; effective batch via accumulation. Add only if the allocation is multi-GPU |
| fp16 training | bf16 or fp32 only (fp16 needs loss scaling) |

### Requires your action

1. Accept the Stable Audio Open license on Hugging Face (and check the token's gated-repo
   read scope), then download the VAE (runbook section 4).
2. Download the training videos into `v2m_train/raw/train/`, after confirming with course
   staff that YouTube acquisition is allowed.
3. Review the decisions below, especially the crop windows and `budget.max_steps`, and
   freeze them before results.
4. Review `vid2vibe/evaluation/sync_gain.py` and `d_temporal/temporal_branch.py`. The
   proposal commits the team to hand-finalizing both.

### Requires GPU access

Full data preparation (Demucs, CLIP, TransNet V2, RAFT, and VAE over about 3,000 videos),
`training.gpu_smoke`, the three training runs, generation for 300 windows × 3 variants,
VidMuse inference (common-window and full-length), and ImageBind scoring.

**Remaining GPU-side smoke test** (`python -m vid2vibe.training.gpu_smoke --variant d_temporal`):
load a real batch → two optimizer steps at the real micro-batch size (s/step, peak
memory) → save → resume in a fresh trainer → one step → reload `best.pt` → sample one
validation crop at 250 steps → decode with the VAE → write `smoke_sample.wav`. None of
this has run.

## Checkpoints and weights

| Artifact | Status |
|---|---|
| Stable Audio Open VAE (`vae_model.ckpt`, 624.5 MB) | **absent**, gated (403) |
| VidMuse (`state_dict.bin` 7.87 GB, `compression_state_dict.bin`) | absent (public; GPU machine) |
| ImageBind huge (4.5 GB) | absent (downloads on first use, GPU machine) |
| CLIP ViT-B/32, RAFT-small, VGGish, htdemucs | present in `~/.cache` (about 1.6 GB; outside repo) |
| TransNet V2 | bundled in the `transnetv2-pytorch` wheel |
| Trained Vid2Vibe checkpoints | none. Only temporary smoke checkpoints, deleted |

## Tests

`cd src && ~/vid2vibe_data/envs/vid2vibe/bin/python -m pytest -rs`
→ **292 passed, 0 failed, 3 skipped** (about 63 s). Skipped: VAE load and encode/decode
(BLOCKED: no checkpoint; also opt-in) and the sampler/decoder smoke test (BLOCKED: no
CUDA). New tests: data 75, training 13, inference 5, evaluation 17, baselines 4. The 181
model-building tests still pass. Other checks run: `training.smoke` (reduced and
full-size), fresh-venv lock syncs, and the real-data stages listed above.

## Design choices to review

| Choice | Default | Why / risk |
|---|---|---|
| Train/val crops | 1 center crop per video | Neutral position; `crops_per_video` can raise data volume about 3× (needs features per crop) |
| Benchmark windows | `[0, 30)` s | Likely matches Diff-V2M's `wav_30`/`clip_30`; trailer openings may contain logos. **Freeze before scoring** |
| Evaluation window | 29.954 s (the 645-frame grid) for every system | No system is scored on padding; references and VidMuse are trimmed identically |
| Deliverable audio | decoded 29.954 s, then a 10 ms fade and silence to the requested length (`--pad-to-crop`) | Matches the video length without time-stretching |
| Latent targets | Demucs `no_vocals`, −20 LUFS, peak ≤ 0.99 | Consistent loudness. Generated audio inherits this loudness, while VidMuse normalizes its own way and evaluation uses raw outputs, so FAD may be loudness-sensitive |
| CLIP | ViT-B/32, L2-normalized, short-side resize + center crop | 512-d matches the configs; VidMuse uses its own visual encoder |
| D-Global frames | 32 spread over the crop | Proposal says "across the video"; recorded in metadata |
| Cut times | TransNet V2 first frame of the new shot / average fps | Verified on synthetic cuts; approximate for variable-frame-rate videos |
| Motion | RAFT-small, 8 FPS, 256×144 (aspect squashed), log(mean speed + 1e-3), per-video z-score | Low-resolution choice from the implementation plan |
| Batch | micro 8 × accum 4 = 32 per step | Diff-V2M used 256 on 2 A100s; set by measured memory |
| `max_steps` | 40,000 **placeholder** | Set from `gpu_smoke` s/step and the budget, then freeze |
| Gradient clipping | 1.0 | Deviation from Diff-V2M (off), chosen for from-scratch stability |
| Init | all variants from scratch, same seed | D-Temporal-from-D-Seq would give D-Temporal extra compute, so it is off by default |
| Checkpoint selection | lowest EMA validation v-loss | Never uses V2M-bench |

## Remaining risks

- The only real-data training signal so far is synthetic; loss curves, memory, and speed
  on real latents are unknown until `gpu_smoke`.
- The Linux locks are resolved but not installed. ImageBind and pytorchvideo come from
  pinned git commits.
- VidMuse outputs are 32 kHz mono and Vid2Vibe outputs are 44.1 kHz stereo. All metrics
  resample the same way, but format differences remain (MODEL_TRAINING.md C12).
- One early scoring run left an empty output folder with no error. Two identical reruns
  succeeded with identical results, and I could not reproduce it. Watch exit codes on the
  GPU machine.
- 29 extra usable validation candidates are left unused; the split keeps the first 200 in
  list order.

## Files

New, in the repository (uncommitted):

- `VidMuse/`: 152-file source snapshot and `UPSTREAM_COMMIT.txt`
- `src/vid2vibe/data/`: `config.py`, `data_config.yaml`, `media.py`, `crops.py`, `splits.py`, `manifest.py`, `artifacts.py`, `tracks.py`, `extract.py`, `dataset.py`, `prepare.py`, `__init__.py`
- `src/vid2vibe/training/`: `config.py`, `train_config.yaml`, `components.py`, `checkpoint.py`, `trainer.py`, `train.py`, `synthetic.py`, `smoke.py`, `gpu_smoke.py`, `__init__.py`
- `src/vid2vibe/inference/`: `duration.py`, `generate.py`, `__init__.py`
- `src/vid2vibe/evaluation/`: `sync_gain.py`, `audio.py`, `metrics.py`, `evaluate.py`, `__init__.py`
- `src/vid2vibe/baselines/`: `vidmuse.py`, `__init__.py`
- `src/env/linux-cuda/`: `requirements-{train,vidmuse}.in`, `requirements-{train,vidmuse}.lock.txt`, `setup_train_env.sh`, `setup_vidmuse_env.sh`
- `src/tests/`: `_media.py`, `data/`, `training/`, `inference/`, `evaluation/test_*.py`, `baselines/`
- `src/TRAINING_RUNBOOK.md`, `src/TRAINING_PREP_REPORT.md`

Modified: `src/pyproject.toml` (new `data` and `eval` optional dependencies),
`src/requirements-lock.txt` (regenerated; +56 packages, none removed or changed),
`src/tests/evaluation/README.md`, `src/MODEL_BUILD_PROGRESS.md` (pointer). The
model-building code under `vid2vibe/common/`, `d_global/`, `d_seq/`, and `d_temporal/`
was not changed.

Outside the repository: the external VidMuse clone (`~/vid2vibe_data/third_party/VidMuse`),
5 top-level packages added to `~/vid2vibe_data/envs/vid2vibe` (librosa, transnetv2-pytorch,
demucs, frechet-audio-distance, pyloudnorm) plus their dependencies, and model weights in `~/.cache`.

