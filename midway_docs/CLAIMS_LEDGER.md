# Claims ledger for `midway.pdf`

Every number and factual claim in the PDF, with its source. Paths are relative to the
repository root unless they start with `~/vid2vibe_data` (the data root, outside Git).
Measured E1/ImageBind values come from `midway_docs/results/numbers.tex`, which
`midway_docs/scripts/make_numbers.py` generates from the CSV/JSON files in `midway_docs/results/`.

## Title box

| Claim | Source |
|---|---|
| Title, three names, Andrew emails | `proposal_docs/Vid2Vibe_Proposal.tex:104-107` |

## §1 Introduction

| Claim | Source |
|---|---|
| FAD/ImageBind do not measure timing | Definitions: `src/vid2vibe/evaluation/metrics.py:1-8`, Kilgour et al. 2019; Girdhar et al. 2023 |
| Research question wording | `MIDWAY_PROMPT.md` §1 / `MODEL_TRAINING.md` §14 |
| D-Global 1 token, D-Seq 60 tokens at 2 FPS, D-Temporal + 2-channel track at ≈21.53 Hz | `src/vid2vibe/d_*/config.yaml`; `src/vid2vibe/common/contracts.py:88-99` (21.533203125 Hz) |
| Frozen Stable Audio Open VAE; 144M-parameter DiT | configs `vae.frozen: true`; `parameter_counts()` → denoiser 143,742,464 (run 2026-11-17) |
| Hypothesis ordering, comparable FAD/ImageBind | `MODEL_TRAINING.md` §8 E4, §18 |
| Baseline is a checkpoint replication of VidMuse (not yet run) | `MODEL_TRAINING.md` §4; `STATUS_LEDGER.md` Phase A |
| Code passes 292 tests | `~/vid2vibe_data/midway_e1/logs/pytest_midway.log` ("292 passed, 3 skipped in 224.29s") |
| E1 sentence: SG 0.057 vs 0.000 / 0.008, intervals exclude zero | see §5 "E1 and ImageBind numbers" |
| No model trained; replication pending; no GPU | `~/vid2vibe_data/checkpoints/` empty; Section 0 answer "No GPU yet"; `STATUS_LEDGER.md` |
| Liaison feedback | `\TODO` (Section 0 answer: none recorded) |

## §2 Dataset and task

| Claim | Source |
|---|---|
| 44.1 kHz stereo output; latent 64 x 645 | `contracts.py:82-89` |
| 30 x 44,100 not a multiple of 2048; 645 frames = 1,320,960 samples = 29.954 s; every system scored on it | `contracts.py:84-90`; `src/vid2vibe/inference/duration.py:23`; `evaluation/audio.py` (trim to eval window) |
| Conditioning uses frames only | `contracts.py` `FORBIDDEN_CONDITIONING_KEYS` (line 102); `test_d_global.py`/`test_d_temporal.py` reject audio inputs |
| VidMuse and Diff-V2M report on V2M-bench | VidMuse Table 1; Diff-V2M Table 4 |
| V2M-bench CC BY-NC 4.0, direct download | `outline/implementation_plan.md` §3.1 (C9); proposal §2 |
| Training media only as YouTube IDs; yt-dlp | `MODEL_TRAINING.md` §15.1; `v2m_train/manifests/validation_retry.log` (yt-dlp output) |
| Split rules (drop bench IDs, ≥30 s with audio, 200 val, cap 2,800; frozen by hash once training media exists) | `src/vid2vibe/data/data_config.yaml:26-31`; `data/splits.py`; `tests/data/test_splits.py` |
| None of the 300 bench IDs in V2M-20K or the 3,560 candidates | set intersection run 2026-11-17 (bench∩20k = 0; train candidates 3,300 ∩ bench = 0; val 200 + 60 replacements ∩ bench = 0) |
| Dataset URLs printed in the Table 1 caption | `outline/links.txt`; `MODEL_TRAINING.md` §2.1–2.2 |
| 300/300 bench pairs, 9.01 h | 300 MP4 + 300 WAV in `~/vid2vibe_data/v2m_bench/`; sum of `source_duration_s` in scratch `bench.jsonl` = 9.0108 h |
| 200 usable validation (227 downloaded) | `prepare splits` dry run in scratch root (validation 200; 29 surplus unused; 31 not downloaded); 227 `.mp4` in `raw/validation/` |
| 0 training videos | `raw/train/` absent; split dry run "train: 0" |
| Table 1: 20,000 IDs ≈600 h | `v2m_metadata/V2M-20k.txt` (20,000 lines); ≈600 h from `MODEL_TRAINING.md` §15.1 / proposal |
| Table 1: 3,300 train + 260 val candidates | `train_candidate_ids.txt` (3,300), `validation_ids.txt` (200) + `validation_replacement_ids.txt` (60) |
| Table 1: 300 pairs, 30–380 s | scratch `bench.jsonl`: min 30.0 s, max 380.37 s |
| Demucs htdemucs no_vocals (removes speech and singing); −20 LUFS; one 30 s center crop | `data/extract.py:34-35` (`TARGET_LUFS = -20.0`), module table; `data_config.yaml:33-36` |
| Bench windows [0, 29.954) s | `data_config.yaml:37` (`bench_policy: start`); `duration.py:23` |
| CLIP ViT-B/32, 60 frames at 2 FPS, 32 frames over the crop | `extract.py:30` (`openai/clip-vit-base-patch32`); `d_seq/config.yaml:73-77`; `d_global/config.yaml:73-76` |
| TransNet V2 cut times; RAFT-small mean flow speed at 8 FPS, log, z-scored per video | `extract.py` `CutDetector`, `MotionExtractor`; `data/tracks.py:1-16`; `d_temporal/config.yaml:85-87` |
| Gaussian pulses σ = 50 ms at latent-frame centers (k+½)/21.533 s; 2 x 645 track | `data/tracks.py:9-15`; `d_temporal/config.yaml:79-84` |
| FAD with VGGish at 16 kHz, Diff-V2M settings | `metrics.py:1-8, 44-71` |
| ImageBind = cosine of vision and audio embeddings | `metrics.py:112-133` |
| Sync Gain formula, τ = 100 ms symmetric, S = 1000, u ~ U(2, L−2), seed 0, ≥5 cuts | `evaluation/sync_gain.py:1-34, 75-100` |
| librosa onsets | `metrics.py:20-31` |
| Same windows, raw outputs, paired per video | `evaluation/audio.py:1-10` (`LOUDNESS_POLICY = "none (raw outputs)"`); `evaluate.py` |
| FD/KL, Density/Coverage, beat metrics not yet implemented | `STATUS_LEDGER.md` Phase D |

## §3 Related work

| Claim | Source |
|---|---|
| CMT maps timing, motion speed, saliency to beat and note density | CMT abstract (arXiv 2111.08380) |
| Video2Music: affective transformer; semantic, scene-offset, motion, emotion features | Video2Music abstract (arXiv 2311.00968) |
| Diff-BGM: dynamic features control rhythm; symbolic | Diff-BGM abstract (arXiv 2405.11913); VeM paper: "Diff-BGM and CMT produce variable-length MIDI representations" |
| Video2Music FAD 18.7 in VidMuse | VidMuse Table 1 (18.722) |
| V2Meow: multi-stage autoregressive, generic visual features, no explicit rhythm | V2Meow abstract (arXiv 2305.06594) |
| VidMuse extends MusicGen; 2 FPS short-term and 32-frame long-term; releases V2M | VidMuse paper §4–5.1 (2 fps 30 s segment; 32 frames from the entire video) |
| Components: LDM, DiT, DDIM, CFG, v-objective | the cited papers |
| Stable Audio Open: open 44.1 kHz stereo model | SAO abstract (arXiv 2407.14358) |
| LORIS: latent diffusion on rhythmic cues, dance and sports | LORIS abstract (arXiv 2305.01319; ICML 2023, PMLR 202) |
| Diff-V2M: frozen SAO VAE, DiT from scratch; scene transitions + visual beats at one value per second → predicted onset curve | Diff-V2M paper, "Rhythmic Predictor" and "Implementation Details" sections |
| Diff-V2M FAD 1.761 vs VidMuse 2.588 on V2M-bench; no sync metric | Diff-V2M Table 4 (1.7612, 2.5875); metric list in "Evaluation Metrics" |
| MuVi contrastive rhythm pre-training; VidMusician zero-init local features; DyViM optical-flow dynamics | abstracts (arXiv 2410.12957, 2412.06296, 2504.07594) |
| BS-BGM uses shot boundaries for beat-synced music | **title and Crossref metadata only** (DOI 10.1109/ACCESS.2025.3555297); full text not read |
| VeM aligns transitions and beats at 16 fps; TB-IoU with 0.5 s threshold, no chance correction | VeM paper (arXiv 2511.09585v4) "Transition-Beat Aligner" and Eq. 12 |
| Tracks on the 46 ms latent grid, cuts blurred with σ = 50 ms, motion from 8 FPS flow; finer than Diff-V2M's 1 s features | 1/21.533 Hz = 46.4 ms (`contracts.py:88`); σ and 8 FPS from `d_temporal/config.yaml:84-85`; Diff-V2M 1 s from its paper (arXiv 2511.09090v1, "Implementation Details") |
| Most works found during the AI-assisted check of Nov 17, 2026; proposal to stay the course (§1.6) | `PROPOSAL_DELTA.md` §2 (the choice is the team's: `HUMAN_TODO.md` §2.6) |
| BS-BGM described "by its title" | Crossref metadata only; full text not read |

## §4 Approach

| Claim | Source |
|---|---|
| VidMuse: MusicGen tokens, CLIP default encoder, 30 s windows with 0.5 s overlap, 64 then 32 H800 GPUs | VidMuse paper §5.1, Table 4 text ("we select CLIP as the default visual encoder") |
| Code pinned at 1e9296e | `VidMuse/UPSTREAM_COMMIT.txt` |
| Full-length and 29.954 s protocols kept separate | `MODEL_TRAINING.md` §2.1, §13.4; `src/TRAINING_RUNBOOK.md` §4 |
| README: public checkpoint trained on private dataset | `VidMuse/README.md:60` |
| Diff-V2M optional (no license) | `src/MODEL_BUILD_REPORT.md` §5 |
| VAE geometry checked with the real encoder strides, weights gated | `src/MODEL_BUILD_REPORT.md` §4 ("verified with the real upstream OobleckEncoder stride stack (at reduced width)"); skipped VAE tests |
| 128 hidden channels in the branch | `d_temporal/config.yaml:90` |
| Step budget set from the GPU smoke run; 32 crops per step | `train_config.yaml:25-31` (`max_steps` placeholder) |
| DiffusionTransformer, MIT, 3241adb; 12 layers, 768, 12 heads, cross-attn every block, prepended timestep; 143.7M params | configs `dit:` block; `MODEL_BUILD_REPORT.md` §4–5; `parameter_counts()` |
| v-objective with cosine α, σ; CFG dropout 0.1 (zeros) | configs `diffusion:` block; `common/diffusion_interface.py` |
| 250 DDIM steps, η = 0, guidance 3.0; CFG in the wrapper | configs `sampling:`; `MODEL_BUILD_REPORT.md` §1 |
| AdamW 1e-4, (0.9, 0.999), 1e-3; InverseLR; EMA 0.9999; clip 1.0; batch 8x4 = 32; seed 42; best = lowest EMA val loss | `src/vid2vibe/training/train_config.yaml:6-53` |
| LN(Wf) projection 512 → 768 | `common/conditioning_interface.py:123-133`; configs `clip_feature_dim: 512`, `cond_token_dim: 768` |
| D-Global mean of 32; D-Seq 60 + sinusoidal PE | `d_global/conditioner.py:1-46`; `d_seq/conditioner.py:1-36` |
| Branch: Conv1d k=5 + SiLU + zero-init Linear → 645x768, added after DiT input projection | `d_temporal/temporal_branch.py:1-70`; `MODEL_BUILD_REPORT.md` §1 (forward hook on `project_in`) |
| Kernel ±93 ms | 2 frames / 21.533 Hz = 92.9 ms |
| Zero-init D-Temporal = D-Seq bit for bit; identical shared init | `test_d_temporal.py::test_zero_initialized_branch_matches_d_seq_exactly` (`torch.equal`); `test_trainer.py::test_scratch_init_is_identical_across_variants` |
| 100,480 params, 0.07% | `parameter_counts()`; 100,480 / 144,238,464 = 0.0697% |
| 500 ms token spacing; 46 ms latent frame | 1/2 FPS; 1/21.533 Hz |

## §5 Experiments

| Claim | Source |
|---|---|
| Paired bootstrap, 10,000 resamples; 1,000 for FAD | `metrics.py:149` (`n_boot=10_000`), `evaluate.py:193` (`--fad-boot` default 1000), `metrics.py:163-179` |
| RQ1–RQ3 wording | `proposal_docs/Vid2Vibe_Proposal.tex:195` |
| E5 expectation (higher SG, FAD close) and E6 expectation (FAD keeps improving after SG saturates) | proposal Table 1 (`Vid2Vibe_Proposal.tex:164-165`) |
| E6 range 1,000–2,800 | proposal 1,000–3,000 capped by `data_config.yaml:28` (`max_train_videos: 2800`) |
| "Within a preset margin" | not yet set: `\TODO` in the PDF |
| One seed per variant | `train_config.yaml:6` (single `seed: 42`); two seeds only in the $1,000 scenario |
| E2 expected range 2.46–2.59 / 0.196–0.202 | VidMuse Table 1; Diff-V2M Table 4 |
| Table 2a published values | VidMuse Table 1 (2.459, 0.202); Diff-V2M Table 4 V2M-Bench rows (VidMuse 2.5875, 0.1963; Diff-V2M 1.7612, 0.1967) |
| E1 and ImageBind numbers (§1 status, §5 E1 paragraph, Table 2b, Figure 2a,b) | `results/e1_run.json` (n_records 300, n_failed 0, n_qualified 271, gt_null_mean.mean 0.4924); `results/e1_summary.csv` (GT mean 0.0572, raw 0.5496, frac_positive 0.649; shifted −0.00025; mismatched 0.0077); `results/e1_bootstrap.csv` (+0.0575 [0.0334, 0.0810]; +0.0495 [0.0247, 0.0742]); `results/e1_lag_curve.csv` (peak 0.583 at +0.08 s; 0.550 at 0); cross-check `e1_run.json` → `crosscheck_cli.max_abs_diff = 0.0`; ImageBind: `results/imagebind_reference.csv`, `results/imagebind_run.json` | |
| 292 pass, 3 skipped (reasons) | pytest log |
| Test coverage list | test names in `STATUS_LEDGER.md` §1 |
| Full-size CPU smoke run | `~/vid2vibe_data/logs/smoke_full_size.log` |

## §6 Plan, human work, AI use

| Claim | Source |
|---|---|
| Course dates (Liaison 2 Nov 28–Dec 1; poster Dec 4 6:50–10pm; final Dec 10) | `grading/10-623 Project Details.pdf` p.1 |
| Poster PDF Wed Dec 2 | Section 0 default (handout says "Wednesday, November 2nd", a typo) |
| Internal target dates | proposed by the drafting agent (`\TODO` in the PDF) |
| Owners | proposal §6 "Responsibilities" (`Vid2Vibe_Proposal.tex:203`) |
| Versus midway goals: E1 done; shift test only for an untrained branch; E2, E3, D-Global samples blocked; own wrapper instead of Diff-V2M's fork; Caption2Music optional | proposal `Vid2Vibe_Proposal.tex:203`; `STATUS_LEDGER.md` §3; `PROPOSAL_DELTA.md` §1 rows 1, 2, 10 |
| Cut order if compute slips | `outline/implementation_plan.md` §6 "If compute is scarce" |
| Research question etc. from the declaration form (Oct 21) | `outline/Vid2Vibe_ProjectProposal.pdf` (form receipt dated Oct 21, 2026) |
| All commits from one account | `git log --all` (author RoroCantCode for all 92 commits) |
| Proposal drafted with Claude from form answers | `proposal_docs/Vid2Vibe_Proposal.tex:207` |
| Implementation plan by an AI assistant, 40-video pilot | `outline/implementation_plan.md` (first-person "I checked", "My pilot"; §3.3) |
| 85 automatic checkpoint commits on Nov 10 and 12 | `git log --all --format=%s | grep -c "Agent host session"` = 85; dates from `git log` |
| Nov 17 agent wrote `src/` | `src/MODEL_BUILD_REPORT.md` and `src/TRAINING_PREP_REPORT.md` (agent reports listing all created files, dated 2026-11-17) |
| `temporal_branch.py`, `sync_gain.py` reserved for the team | proposal §6 (`Vid2Vibe_Proposal.tex:205`) |
| This summary drafted by Claude Code (Claude Opus 5.5) | this run |
| Citations checked against DOI/arXiv/PMLR | `midway_docs/scripts/make_bib.py` |
| Cross-check of E1 against the repository's scoring command | `results/e1_run.json` → `crosscheck_cli` |

## §7 Compute

| Claim | Source |
|---|---|
| 0 GPU-hours, $0 | Section 0 answer; no GPU logs anywhere |
| Apple M3 Pro, 12 cores, 18 GB, no CUDA | `sysctl machdep.cpu.brand_string hw.ncpu hw.memsize` (19,327,352,832 bytes = 18 GiB); `torch.cuda.is_available() == False` |
| Tests 224 s; TransNet V2 59 min; E1 46 s; ImageBind minutes | `results/timing.json` + `results/timing_sources.md`; `results/e1_run.json` (`runtime_s.total` = 45.9); `results/imagebind_run.json` (`runtime_s.embed`) |
| MPS lacks an operator TransNet V2 needs | `aten::avg_pool3d.out` NotImplementedError in `midway_e1/root/v2m_train/manifests/vid2vibe/logs/cuts_bench.jsonl` |
| g6e.xlarge (1x L40S 48 GB) $1.86/h on demand; p5.4xlarge (H100) $6.88/h; accessed Nov 17, 2026 (ET; 2026-11-18 03:09 UTC) | `results/aws_gpu_prices_accessed_2026-11-18.csv` (file name uses the UTC date) |
| 537 h, 145 h | 1000/1.86 = 537.6; 1000/6.88 = 145.3 |
| Per-task hour estimates from the plan; training (24 h/run) and debugging doubled | `outline/implementation_plan.md` §6 (features 20, VidMuse 15, Diff-V2M 5, 12 h per training run, sampling 8, metrics 3, debugging 10) |
| Table 4 rows and totals | 45 h = plan's features 20 + VidMuse 15 + Diff-V2M 5, plus 5 h for VidMuse windows; 144 = 3 x 2 x 24; 120 = 1 Hz D-Temporal 2 x 24 + E6 3 x 24; 60 = sampling+metrics for 11 runs (plan: 11 h for 3 runs, scaled ≈ 40 h) + debugging 2 x 10 h; total 369 h x $1.86 = $686.34; $1,000 − $686.3 = $313.7 |

## Config check (Phase 5, step 5)

Every hyperparameter and shape in the PDF was grepped against the code on 2026-11-17; all match.
`depth: 12`, `embed_dim: 768`, `num_heads: 12`, `cond_token_dim: 768`, `latent_channels: 64`,
`latent_frames: 645`, `downsampling_ratio: 2048`, `sample_rate: 44100`, `cfg_dropout_prob: 0.1`,
`steps: 250`, `eta: 0.0`, `guidance_scale: 3.0`, `objective: v`, `schedule: cosine`,
`null_conditioning: zeros`, `clip_feature_dim: 512` (all three `d_*/config.yaml`);
`num_frames: 32` (D-Global); `num_tokens: 60`, `fps: 2.0` (D-Seq, D-Temporal);
`cut_pulse_sigma_s: 0.05`, `motion_source_fps: 8.0`, `motion_normalization: per_video`,
`hidden_channels: 128`, `conv_kernel_size: 5`, `activation: silu`, `zero_init_projection: true`,
`rate_hz: 21.533203125` (D-Temporal); `lr: 1.0e-4`, `betas: [0.9, 0.999]`, `weight_decay: 1.0e-3`,
`type: inverse_lr`, `micro_batch_size: 8`, `grad_accum_steps: 4`, EMA `beta: 0.9999`,
`grad_clip_norm: 1.0`, `seed: 42`, `select_metric: val/loss_ema`, `max_steps: 40000` (placeholder)
(`training/train_config.yaml`); `validation_size: 200`, `max_train_videos: 2800`, `seed: 623`,
`min_duration_s: 30.0`, `crops_per_video: 1`, `bench_policy: start` (`data/data_config.yaml`);
`TAU_S = 0.100`, `N_SHIFTS = 1000`, `MIN_CUTS = 5`, `SHIFT_MARGIN_S = 2.0`, `SEED = 0`
(`evaluation/sync_gain.py`); `CLIP_MODEL = openai/clip-vit-base-patch32`, `TARGET_LUFS = -20.0`
(`data/extract.py`). Parameter counts from `build_model(v).parameter_counts()`: denoiser
143,742,464; conditioner 395,520; temporal branch 100,480; totals 144,137,984 / 144,137,984 / 144,238,464.
