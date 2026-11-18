# Vid2Vibe status ledger (midway, 2026-11-17)

Built by an AI agent (Claude Code) from a full read of the repository, the data root
(`~/vid2vibe_data`, read-only except the new `midway_e1/` folder), the logs, and a fresh test run.
Every status is backed by the evidence column; nothing is taken from the team's own reports
without a check, except where the status says "Done (unverified)".

**Status values:** Done (verified) · Done (unverified) · Partial · Blocked: GPU · Blocked: other · Not started.

**Key facts used throughout**

| Fact | Value | Evidence |
|---|---|---|
| Test suite (this run, CPU, Apple M3 Pro) | 292 passed, 0 failed, 3 skipped, 224 s | `~/vid2vibe_data/midway_e1/logs/pytest_midway.log` (`pytest -q -rA tests` from `src/`) |
| Skipped tests | `test_vae_loads_frozen`, `test_vae_encode_decode_round_trip_shapes` (Stable Audio Open VAE gated, HTTP 403; opt-in), `test_sampler_decoder_smoke` (no CUDA) | same log, `tests/integration/test_backend_smoke.py:55,63,75` |
| Where the code lives in Git | `src/` and `VidMuse/` are **untracked**: no commit contains any Vid2Vibe code | `git status` on `main` (`?? VidMuse/`, `?? src/`); `git log --all --stat` shows only `.md`, proposal, grading and outline files |
| Latent geometry | 64 channels x 645 frames per 30 s crop; 2048x downsampling; 21.533203125 frames/s; 645 x 2048 = 1,320,960 samples = 29.954 s | `src/vid2vibe/common/contracts.py:82-90`; configs `audio_latent` block |
| Accelerators | CUDA: no; MPS: yes (TransNet V2 fails on MPS: `aten::avg_pool3d.out` not implemented) | `torch.cuda.is_available()` / `torch.backends.mps.is_available()`; `midway_e1/root/v2m_train/manifests/vid2vibe/logs/cuts_bench.jsonl` |
| Environment | Python 3.10.22; torch/torchaudio 2.7.1; torchvision 0.22.1; stable-audio-tools 0.0.20 @ `3241adb`; transnetv2-pytorch 1.0.5; frechet-audio-distance 0.3.4; transformers 5.20.2; demucs 4.1.0; numpy 1.26.4; scipy 1.14.1 | `src/requirements-lock.txt`; `importlib.metadata` in `~/vid2vibe_data/envs/vid2vibe` |
| Pinned upstreams | VidMuse `1e9296e78a85…` (2025-06-08, CC BY-NC 4.0, vendored without media); Diff-V2M `5aa9feef…` (no license file; reference only, not vendored); stable-audio-tools `3241adba…` (MIT) | `VidMuse/UPSTREAM_COMMIT.txt`; `src/MODEL_BUILD_REPORT.md` §5; `src/vid2vibe/common/upstream.py` |
| Data on disk | V2M-bench 300 MP4 + 300 WAV (9.5 GB); V2M ID lists (359,319 / 20,000 / 300); 227 validation MP4s + 1 partial download; 0 training videos; `features/`, `latents/`, `audio/`, `stems/`, `checkpoints/` empty | `ls`/`wc` of `~/vid2vibe_data/*` |
| Benchmark overlap | 0 of 300 V2M-bench IDs in V2M-20K, in the 3,300 training candidates, or in the 260 validation candidates | set intersection of the ID files (run 2026-11-17) |

## 1. MODEL_BUILDING.md

### §6 Architecture tests

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| 6.1 Configs load for all three variants | MB §6.1 | Done (verified) | `tests/architecture/test_configs.py` (18 passed) | |
| 6.2 D-Global: 32 frames → one token | MB §6.2 | Done (verified) | `tests/conditioning/test_d_global.py` (20 passed) | `[B,32,F]→[B,1,768]` |
| 6.3 D-Seq: 60 ordered tokens, masks/order kept | MB §6.3 | Done (verified) | `tests/conditioning/test_d_seq.py` (17 passed) | 1 FPS and 59/61 tokens rejected |
| 6.4 D-Temporal: 60 tokens + exactly 2 channels | MB §6.4 | Done (verified) | `test_d_temporal.py::test_accepts_sixty_tokens_and_two_channels`, `::test_wrong_track_shape_fails` | |
| 6.5 Invalid shapes fail explicitly | MB §6.5 | Done (verified) | `test_contracts.py` (20), `test_dit_backend.py::test_denoiser_rejects_invalid_shapes` | |
| 6.6 Crop-relative timestamps and target rate in metadata | MB §6.6 | Done (verified) | `tests/conditioning/test_metadata.py` (9 passed) | |
| 6.7 Conditional and unconditional contracts | MB §6.7 | Done (verified) | `tests/conditioning/test_cfg.py` (12 passed) | |
| 6.8 No test reads training media, downloads checkpoints, or computes benchmark metrics | MB §6.8 | Done (verified) | `tests/integration/test_repository_hygiene.py` (4); `tests/_media.py` builds synthetic media | Some data/extractor tests load already-cached CLIP/RAFT/VGGish/htdemucs weights (`src/TRAINING_RUNBOOK.md` §1) |

### §7.3 Functional backend smoke tests

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| 1. Import VAE and DiT | MB §7.3.1 | Done (verified) | `test_dit_backend.py::test_denoiser_is_upstream_diffusion_transformer`; `test_vae_interface.py` (17 passed) | Real `stable_audio_tools` classes |
| 2. Encode/decode a permitted sample | MB §7.3.2 | Blocked: other | skipped `test_vae_encode_decode_round_trip_shapes` | Stable Audio Open weights gated (HTTP 403); team must accept the license |
| 3. ~645 x 64 latent for 30 s | MB §7.3.3 | Partial | `contracts.py:89`; `test_vae_interface.py`; `MODEL_BUILD_REPORT.md` §4 | Verified with the real Oobleck stride stack at reduced width, not with real weights. Code fixes 645 (floor); upstream padding would give 646 |
| 4. One synthetic denoiser forward pass | MB §7.3.4 | Done (verified) | `test_dit_backend.py::test_synthetic_denoiser_forward_pass`, `::test_denoiser_forward_on_mps` | |
| 5. Sampler/decoder smoke test | MB §7.3.5 | Blocked: GPU | skipped `test_sampler_decoder_smoke` | Also needs the VAE |

### §9 Functional architecture validation

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| 9.1 All variants instantiate from config | MB §9.1 | Done (verified) | `test_dit_backend.py::test_variants_instantiate_from_configuration` | |
| 9.2 Same VAE and DiT settings | MB §9.2 | Done (verified) | `::test_all_variants_share_identical_dit_architecture`; `test_configs.py` | Shared YAML blocks byte-identical |
| 9.3 VAE encode/decode on a smoke sample | MB §9.3 | Blocked: other | skipped (VAE 403) | |
| 9.4 D-Global has one token | MB §9.4 | Done (verified) | `test_d_global.py` | |
| 9.5 D-Seq/D-Temporal have 60 tokens | MB §9.5 | Done (verified) | `test_d_seq.py`, `test_d_temporal.py` | |
| 9.6 D-Temporal has exactly two latent-rate channels | MB §9.6 | Done (verified) | `test_d_temporal.py::test_track_spec_rejects_wrong_channels_or_rate` | |
| 9.7 Invalid shapes and missing artifacts fail | MB §9.7 | Done (verified) | `test_contracts.py`; `tests/data/test_dataset.py` (21) | |
| 9.8 Conditional and unconditional paths | MB §9.8 | Done (verified) | `test_cfg.py`; `test_d_temporal.py::test_cfg_drop_removes_the_temporal_signal` | |
| 9.9 Zero-init D-Temporal = D-Seq | MB §9.9 | Done (verified) | `test_d_temporal.py::test_zero_initialized_branch_matches_d_seq_exactly` | Bit-identical, including guided velocity |
| 9.10 Permuting temporal features changes the response | MB §9.10 | Done (verified) | `::test_permuting_temporal_features_changes_the_response`, `::test_response_is_frame_aligned_and_shift_equivariant` | With a controlled non-zero projection (untrained) |

### §11 Completion criteria

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| Model and test files under `src/` | MB §11 | Done (verified) | file walk; `test_variant_directory_layout` | **But untracked in Git** (see key facts) |
| Three variant contracts and configs exist | MB §11 | Done (verified) | `src/vid2vibe/d_*/config.yaml`, `contracts.py` | |
| Shared interfaces document latent/conditioning shapes | MB §11 | Done (verified) | `contracts.py`, variant READMEs | |
| Architecture tests pass | MB §11 | Done (verified) | 292 passed / 0 failed | |
| No data or checkpoints in `src/` | MB §11 | Done (verified) | `test_no_media_or_checkpoints_in_src`, `test_no_large_files_in_src`; `src/.gitignore` | |
| VAE/DiT connected or blocker documented | MB §11 | Done (verified) | DiT functional; VAE blocker in `src/MODEL_BUILD_REPORT.md` | VAE itself still Blocked: other |
| No model trained, no result claimed | MB §11 | Done (verified) | `checkpoints/` empty; no run directories | |

## 2. MODEL_TRAINING.md

### §3 Data preparation steps

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| 1. Download V2M-bench and verify files | MT §3.1 | Done (verified) | 300 MP4 + 300 WAV in `v2m_bench/`; `build_bench_records` succeeded for all 300 (scratch manifest `midway_e1/root/.../bench.jsonl`) | Durations 30.0–380.4 s, total 9.01 h. §2.1 asks for a *committed* benchmark manifest: not committed |
| 2. V2M-20K metadata and fixed sampled ID list | MT §3.2 | Partial | `v2m_metadata/*.txt`; `v2m_train/manifests/train_candidate_ids.txt` (3,300), `validation_ids.txt` (200), `validation_replacement_ids.txt` (60) | Plan says ~3,500 sampled IDs; 3,560 candidates exist in total. Sampling seed/procedure not recorded anywhere |
| 3. Benchmark exclusion; log unavailable sources | MT §3.3 | Done (verified) | overlap = 0 (key facts); `test_benchmark_ids_never_enter_train_or_validation`; `validation_missing_urls.txt` (29), `validation_retry.log` | Training candidates not yet attempted |
| 4. Download approved training subset | MT §3.4 | Partial | 227 MP4 in `raw/validation/` (200 usable per split builder); `raw/train/` absent | Course-staff approval for YouTube acquisition not documented (§13.1). One leftover partial file `tCb4y5WOvIk.f398.mp4` / `.part` |
| 5. Audio extraction, Demucs | MT §3.5 | Partial | `data/extract.py` `separate_no_vocals`; `test_media_and_extractors.py` (10) | Not run on real data at scale (`v2m_train/audio`, `stems` empty) |
| 6. Duration, content, static-video filters | MT §3.6 | Partial | `data_config.yaml:30-31` (≥30 s, audio stream) | PANNs music, SSIM static and category filters from `outline/implementation_plan.md` §3.1 are not implemented |
| 7. Fixed 30 s crops, timestamps saved | MT §3.7 | Done (verified) | `data/crops.py`; `test_manifest_and_crops.py` (24); bench windows `[0, 29.954)` s | Train crops await media |
| 8. CLIP 2 FPS + 32 global frames | MT §3.8 | Partial | `ClipFeatureExtractor` (ViT-B/32, 512-d) | Not run on the dataset |
| 9. TransNet V2 cuts | MT §3.9 | Partial | `CutDetector`; **run on all 300 V2M-bench videos for E1** (`midway_e1/root/v2m_bench/features/cuts/`) | Train/val not run; CPU only (MPS unsupported) |
| 10. RAFT motion at 8 FPS | MT §3.10 | Partial | `MotionExtractor` (RAFT-small, 256x144) | Not run on the dataset |
| 11. D-Temporal two-channel track | MT §3.11 | Partial | `data/tracks.py`; `test_tracks.py` (12) | Not built for real crops |
| 12. VAE encoding of targets | MT §3.12 | Blocked: other | `prepare latents` stops with BLOCKED | VAE gated; then needs GPU |
| 13. Train/val manifests | MT §3.13 | Partial | val (200) and bench (300) manifests built in a scratch root for E1 | Real train manifest needs media; the real `splits.json` must not be frozen before then |
| 14. Alignment checks (rendered + synthetic) | MT §3.14 | Partial | synthetic: `test_tracks.py`, `test_sync_gain.py` | No rendered-example check |

### Phase A: VidMuse replication (MT §4)

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| A1. Pin commit, create environment | MT §4.1 | Partial | `VidMuse/UPSTREAM_COMMIT.txt`; `src/env/linux-cuda/setup_vidmuse_env.sh` | Linux lock not install-tested; macOS impossible (`audiocraft` imports `xformers`) |
| A2. Download checkpoint, record provenance | MT §4.2 | Not started | `checkpoints/` empty | `HKUSTAudio/VidMuse` `state_dict.bin` 7.87 GB; README says trained on a private dataset |
| A3. Smallest official example | MT §4.3 | Blocked: GPU | | |
| A4. Run on V2M-bench | MT §4.4 | Blocked: GPU | `baselines/vidmuse.py` (window prep + collect tested, `test_vidmuse.py` 4) | `infer.py` overrides `duration=30` with full length; 30 s windows need pre-cut clips (implemented) |
| A5. Preserve outputs, logs, runtime | MT §4.5 | Blocked: GPU | | |
| A6. Score with frozen pipeline | MT §4.6 | Blocked: GPU | `evaluation/evaluate.py` | |
| A7. Compare with paper values | MT §4.7 | Blocked: GPU | Targets verified: VidMuse paper Table 1 (FAD 2.459, ImageBind 0.202); Diff-V2M Table 4 (2.5875, 0.1963) | |

### Phase B: Baseline sanity checks (MT §5)

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| B1. Unmodified diffusion foundation on a tiny subset | MT §5.1 | Blocked: GPU | | Also needs VAE latents |
| B2. Encode, denoise, sample, decode, save, resume | MT §5.2 | Partial | `training.smoke --full-size` on CPU, synthetic latents (`~/vid2vibe_data/logs/smoke_full_size.log`: 144,238,464 params for D-Temporal, train→save→resume→sample) | Decode BLOCKED (VAE); real-latent `gpu_smoke` not run |
| B3. Diff-V2M checkpoint on common inputs | MT §5.3 | Not started | | 23 GB checkpoint; no license file |
| B4. Record incompatibilities | MT §5.4 | Done (verified) | `src/TRAINING_PREP_REPORT.md` contradictions table | |

### Phase C: Controlled training (MT §6)

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| Shared training setup (same manifests, optimizer, budget, seeds) | MT §6 | Partial | `training/train_config.yaml` (one file for all variants); `test_scratch_init_is_identical_across_variants` | `budget.max_steps: 40000` is a placeholder |
| C1 D-Global training | MT §6.1 | Blocked: GPU | | |
| C2 D-Seq training | MT §6.2 | Blocked: GPU | | |
| C3 D-Temporal training | MT §6.3 | Blocked: GPU | | |
| Per-run logging (config, hash, seed, curves, GPU hours) | MT §6 | Partial | `run.json`, `metrics.jsonl` written by `trainer.py` (tested) | No real run yet |

### Phase D: Metrics (MT §7)

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| One metric path, per-video scores first | MT §7 | Done (verified) | `evaluate.py` writes `per_video.jsonl` before `aggregate.json`; `test_evaluate_cli.py` (2) | |
| FAD (VGGish, Diff-V2M settings) | MT §7.1 | Done (verified) | `metrics.py:44-96`; `test_metrics.py` | Not run on any generated system yet |
| ImageBind | MT §7.1 | Done (verified) | `metrics.py:112-133`; **run on all 300 GT and mismatched-GT windows for the midway** (separate env, `results/E1_PROTOCOL.md` Addendum A): GT 0.243, mismatched 0.191, gap +0.052 [0.040, 0.063] (`results/imagebind_reference.csv`, `imagebind_run.json`; per-video CSV in `~/vid2vibe_data/midway_e1/outputs/imagebind/`) | GT value is close to the published GT ImageBind (0.241 VidMuse Tab. 1; 0.2379 Diff-V2M Tab. 4). Team's Linux lock has no `decord`, which ImageBind's video loader requires |
| Sync Gain implementation | MT §7.3 | Done (verified) | `evaluation/sync_gain.py` (tau 0.1 s, 1000 shifts in [2, L-2], seed 0, ≥5 cuts) | Written by AI; proposal says the team hand-finalizes it — not documented |
| Sync Gain sanity: aligned high | MT §7.3 | Done (verified) | `test_sync_gain.py::test_perfect_alignment_scores_high` | |
| Sync Gain sanity: random ≈ 0 | MT §7.3 | Done (verified) | `::test_independent_onsets_score_near_zero`, `::test_dense_onsets_do_not_inflate_the_gain` | |
| Sync Gain sanity: known offset detectable | MT §7.3 | Done (verified) | `::test_known_offset_is_detectable_by_lag_analysis` | |
| Sync Gain sanity: GT vs shifted controls | MT §7.3 | Done (verified) | E1 (below) | |
| FD/KL, CLAP Density/Coverage, BCS/BHS | MT §7.2 | Not started | | Optional |

### Phase E: Experiments (MT §8)

| Item | Source | Status | Evidence | Notes |
|---|---|---|---|---|
| E1 Metric and data validation | MT §8 | Done (verified) | `midway_docs/results/e1_summary.csv`, `e1_bootstrap.csv`, `e1_run.json`; per-video `~/vid2vibe_data/midway_e1/outputs/e1/e1_per_video.csv`; repository CLI output `~/vid2vibe_data/midway_e1/outputs/metrics/ground_truth/` | 300/300 windows scored, 271 with ≥5 cuts. GT SG 0.057 vs shifted 0.000 and mismatched 0.008; paired gaps +0.057 [0.033, 0.081] and +0.050 [0.025, 0.074]. CLI and script agree exactly (max abs diff 0.0). Run by the AI agent on CPU under the frozen protocol `results/E1_PROTOCOL.md` |
| E2 VidMuse replication | MT §8 | Blocked: GPU | | Published targets verified |
| E3 Existing-model sync audit | MT §8 | Blocked: GPU | | Caption2Music dropped as a reference (see PROPOSAL_DELTA) |
| E4 Controlled ablation | MT §8 | Blocked: GPU | | |
| E5 Baseline comparison | MT §8 | Blocked: GPU | | |
| E6 Scaling (optional) | MT §8 | Not started | | |
| Paired bootstrap analysis | MT §9 | Done (verified) | `metrics.paired_bootstrap`, `bootstrap_fad_difference`; used in E1 | |

### §11 Required output artifacts

| Artifact | Status | Evidence / notes |
|---|---|---|
| `train_manifest`, `val_manifest` with hashes | Partial | val manifest + hash in scratch root only; train needs media |
| Immutable V2M-bench manifest + fixed windows | Partial | Built (scratch, 300 records, `[0, 29.954)` s); not committed to Git |
| VidMuse replication outputs + table | Blocked: GPU | |
| Diff-V2M / Caption2Music outputs | Not started | Optional |
| Checkpoints + run metadata outside Git | Blocked: GPU | |
| Per-video metric files + aggregate tables | Partial | E1 + ImageBind per-video CSVs (data root) and summaries (`midway_docs/results/`) |
| Paired-bootstrap results and plots | Partial | E1 only |
| Representative audio/video examples | Not started | |
| GPU-hour, cost, failure and research logs | Not started | The plan's `logs/hours_log.csv`, `compute_log.csv`, `research_log.md` (`outline/implementation_plan.md` Phase 0.3) do not exist |
| Account of borrowed code, project changes, human work, AI use | Partial | Borrowed code documented (`MODEL_BUILD_REPORT.md` §5, `UPSTREAM_COMMIT.txt`); human work undocumented |

### §13 Uncertainties

| # | Uncertainty | Status | Notes |
|---|---|---|---|
| 1 | Training media availability / YouTube permission | Blocked: other | 0 training videos; staff approval not recorded |
| 2 | Compute | Blocked: GPU | No GPU access as of 2026-11-17 (team) |
| 3 | Metric reproducibility | Partial | Local protocol frozen in code and `E1_PROTOCOL.md`; papers disagree (FAD 2.459 vs 2.5875) |
| 4 | Full-length vs 30 s protocol | Partial | Both paths implemented in `baselines/vidmuse.py`; nothing run |
| 5 | Data contamination | Done (verified) | 0 overlap |
| 6 | Temporal directionality | Partial | Symmetric tau kept; E1 lag curve reported descriptively only |
| 7 | Novelty | Partial | Literature pass done for the midway (see PROPOSAL_DELTA): VeM, DyViM, VidMusician, LORIS, BS-BGM are close |

### §22 Acceptance checklist

| Item | Status | Notes |
|---|---|---|
| V2M-bench downloaded and excluded from train/val | Done (verified) | |
| Fixed benchmark manifest and windows committed | Partial | Built, not committed |
| Actual train/val counts and failures recorded | Partial | val 200 usable (29 surplus unused, 31 not downloaded); train 0 |
| Derived features/latents pass shape/alignment checks | Not started | |
| VidMuse inference runs or failure documented | Partial | macOS failure documented; GPU run pending |
| VidMuse FAD/ImageBind measured | Blocked: GPU | |
| E1 validates Sync Gain | Done (verified) | Signal is real but weak (see E1 row) |
| Identical data and budget for the variants | Partial | Enforced by config/tests; no run |
| Checkpoint selection never uses test metrics | Done (verified) | `select_metric: val/loss_ema`; `test_benchmark_video_in_training_manifest_is_refused` |
| Every output traceable to model/config/run | Partial | Mechanism exists (`run.json`); no outputs |
| Per-video metrics preserved | Done (verified) | `evaluate.py`; E1 per-video CSV |
| Paired bootstrap for core contrasts | Partial | E1 only |
| Audio examples reviewed | Not started | |
| Compute, human-work and AI-use logs | Not started | |

## 3. Proposal promises for the midway (proposal §6, "By the midway report (Nov 20)")

| Promise | Status | Evidence | Notes |
|---|---|---|---|
| E1 complete | Done (verified) | `midway_docs/results/e1_*.csv`, `e1_run.json` | Run by the AI agent on CPU for this summary (Nov 17), not by a team member |
| E2 complete (VidMuse replication) | Blocked: GPU | | Top risk |
| E3 complete (sync audit of existing models) | Blocked: GPU | | |
| Temporal branch passes a shift test | Partial | `test_response_is_frame_aligned_and_shift_equivariant` passes for an untrained branch with a controlled non-zero projection | The trained-model shift test (`outline/implementation_plan.md` Phase 4.6: onsets move when cuts shift by 2 s) has not run |
| First D-Global samples | Blocked: GPU | | Also blocked by the VAE |
| Team hand-writes and validates `sync_gain.py` and `temporal_branch.py` | Partial | Both files exist and pass their tests, but their docstrings say they were AI-implemented and still need team finalization (`sync_gain.py:18-19`, `temporal_branch.py:21-23`); no human review is recorded | Must be resolved by the team before claims rest on them |
