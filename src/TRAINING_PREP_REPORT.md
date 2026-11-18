# Training-stage preparation report

Date: 2026-11-17. Scope: everything in `MODEL_TRAINING.md` that can be built and checked
before GPU access. No GPU was rented, no training or benchmark run was launched, nothing
was committed. Commands are in [TRAINING_RUNBOOK.md](TRAINING_RUNBOOK.md).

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
