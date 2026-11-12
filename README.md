# Vid2Vibe

Vid2Vibe is a 10-623 Generative AI course project studying whether explicit
frame-aligned temporal conditioning helps a model generate music that fits a silent
video and synchronizes with its visual events.

## Project question

Given a silent video, can we generate a plausible music soundtrack whose content
matches the video and whose musical events align with scene changes and motion?

This is a research study with a generative model contribution. The goal is not to
claim universal state-of-the-art performance. The central hypothesis is:

> Adding explicit scene-cut and motion signals to a latent video-to-music diffusion
> model improves synchronization without substantially reducing audio quality or
> semantic video/music fit.

## Baseline and proposed method

### VidMuse baseline

The `VidMuse/` directory is a vendored, pinned snapshot of the public
[VidMuse repository](https://github.com/ZeyueT/VidMuse). VidMuse is the primary
external baseline and replication target. It is an autoregressive MusicGen-based
system that conditions audio-token generation on video features.

We use it to:

1. Run the official checkpoint on V2M-bench.
2. Measure FAD, ImageBind, and other compatible metrics.
3. Compare our measured values with the values reported in the VidMuse paper.

The Vid2Vibe models do **not** inherit VidMuse’s Python classes. The two systems
solve the same task and use the same evaluation benchmark, but they are different
generator families.

### Vid2Vibe model family

The proposed models live under `src/vid2vibe/`. They share a latent-audio diffusion
foundation adapted from Diff-V2M/stable-audio-tools:

```text
video features → conditioning
random audio latent → DiT denoising
generated latent → frozen Stable Audio Open VAE → waveform
```

The VAE is frozen. The DiT denoiser is the trainable generative component. A
30-second audio crop is represented as approximately 645 latent frames with 64
channels and decoded to 44.1 kHz stereo audio.

The three variants are controlled ablations:

| Variant | Conditioning | Research purpose |
|---|---|---|
| `d_global` | One mean-pooled CLIP token from 32 frames | Diffusion control with no explicit temporal information |
| `d_seq` | 60 ordered CLIP tokens at 2 FPS | Tests time-varying semantic conditioning |
| `d_temporal` | `d_seq` plus scene-cut and motion tracks | Tests explicit frame-aligned timing |

`d_temporal` adds:

- TransNet V2 scene-cut timestamps converted to 50 ms Gaussian pulses.
- RAFT optical-flow motion, represented as log mean speed and normalized per video.
- A two-channel track aligned to the approximately 21.53 Hz audio-latent timeline.
- A 1D convolution and zero-initialized projection added to the DiT inputs.

The zero initialization makes `d_temporal` initially behave like `d_seq`, helping
isolate the effect of learning the temporal branch.

## Why this architecture?

VidMuse provides a strong task-specific baseline, but its autoregressive MusicGen
generation and sparse visual conditioning do not directly provide frame-accurate
audio-latent conditioning. Vid2Vibe therefore uses latent diffusion, which denoises
the audio latent sequence jointly, and supplies explicit timing signals at the
latent frame rate.

This is an architectural hypothesis, not a guaranteed result. Diff-V2M and
stable-audio-tools provide the practical diffusion/VAE foundation; the project
contribution is the controlled temporal-conditioning study, data alignment, and
evaluation rather than inventing the VAE or DiT from scratch.

## Evaluation

All models use the same held-out V2M-bench inputs, fixed evaluation windows, and
metric implementation.

- **FAD:** audio distribution/realism; lower is better.
- **ImageBind:** semantic video/music similarity; higher is better.
- **Sync Gain:** the project’s primary new metric, measuring cut/onset alignment
  above a random circular-shift baseline.
- Optional: FD, KL, CLAP Density/Coverage, BCS, BHS, lag analysis, and listening
  checks.

The key comparison is:

```text
d_temporal versus d_seq
```

because both use the same diffusion generator and sequential CLIP features. The
additional comparison against VidMuse establishes how the proposed family relates
to the existing standard.

## Repository layout

```text
README.md                  project rationale and navigation
MODEL_BUILDING.md          architecture-only construction runbook
MODEL_TRAINING.md          data, training, inference, and evaluation runbook
VidMuse/                   isolated public baseline source snapshot
src/vid2vibe/common/       shared diffusion/VAE interfaces
src/vid2vibe/d_global/     global-conditioning variant
src/vid2vibe/d_seq/        sequential-conditioning variant
src/vid2vibe/d_temporal/   temporal-conditioning variant
src/tests/                 architecture, conditioning, and evaluation tests
grading/                   course requirements and rubric
outline/                   project plan and references
proposal_docs/             submitted proposal sources
data/                      documentation/placeholders only; no media
```

The repository is one Git repository. The `VidMuse/` folder is an upstream source
snapshot inside it, not a nested Git repository or second course repository. Its
upstream commit is recorded in `VidMuse/UPSTREAM_COMMIT.txt`. All Vid2Vibe Python
code and architecture tests live under `src/`; the variants are not separate
repositories.

## Data and storage policy

Raw videos, audio, derived features, VAE latents, checkpoints, and generated media
must not be committed. They live outside the repository, for example:

```text
~/vid2vibe_data/
├── v2m_bench/
├── v2m_train/
├── features/
├── latents/
├── manifests/
├── checkpoints/
└── outputs/
```

The code reads this location from `VID2VIBE_DATA_ROOT` or configuration. The
repository contains only download/preprocessing instructions, manifests or
metadata that are legally and practically appropriate to commit, code, tests, and
documentation.

## Workflow

1. Read the project contract in `MODEL_BUILDING.md` and `MODEL_TRAINING.md`.
2. Vendor and pin `VidMuse/`; inspect the external diffusion foundation.
3. Build the shared Vid2Vibe interfaces and backend under
   `src/vid2vibe/common/`.
4. Build and test `src/vid2vibe/d_global/`, `src/vid2vibe/d_seq/`, and
   `src/vid2vibe/d_temporal/`.
5. Prepare data outside the repository.
6. Replicate the VidMuse checkpoint on V2M-bench.
7. Train the three Vid2Vibe variants with the same split and budget.
8. Evaluate every system with the same pipeline.
9. Report synchronization, audio quality, semantic fit, uncertainty, compute, and
   limitations.

See [MODEL_BUILDING.md](./MODEL_BUILDING.md) for architecture construction and
[MODEL_TRAINING.md](./MODEL_TRAINING.md) for the subsequent training/evaluation
workflow.
