# Vid2Vibe Model Building Plan

## 1. Purpose and scope

This document covers model building, from project scaffolding through functional
architecture integration and validation. It does not train a model, download the
V2M corpus, run the VidMuse replication experiment, or compute final benchmark
metrics. Training and evaluation belong in
[`MODEL_TRAINING.md`](./MODEL_TRAINING.md).

The project task is:

> Given a silent video, generate a same-length music waveform that is semantically
> appropriate and temporally aligned with visual events.

The research study compares:

- **VidMuse:** the external autoregressive MusicGen baseline and replication target.
- **D-Global:** latent diffusion with one pooled CLIP token.
- **D-Seq:** latent diffusion with 60 ordered CLIP tokens at 2 FPS.
- **D-Temporal:** D-Seq plus explicit scene-cut and motion conditioning.

The work is divided into scaffolding, external-backend integration, and
architecture validation so the phases remain auditable.

## 2. One-repository layout

All project-owned Python code and tests must be created under the currently empty
`src/` directory:

```text
Vid2Vibe/
├── README.md
├── MODEL_BUILDING.md
├── MODEL_TRAINING.md
├── VidMuse/                    # later: vendored baseline source snapshot
├── src/
│   ├── vid2vibe/
│   │   ├── common/
│   │   ├── d_global/
│   │   ├── d_seq/
│   │   └── d_temporal/
│   └── tests/
│       ├── architecture/
│       ├── conditioning/
│       └── evaluation/
├── grading/
├── outline/
├── proposal_docs/
└── data/                       # documentation/placeholders only; never media
```

Do not create nested Git repositories for the variants or for VidMuse. Do not put
model code in the repository root, in `data/`, or in the documentation files.
Training data, checkpoints, and generated media remain outside Git.

## 3. Architecture deliverables

Create the following project-owned files and directories under `src/`:

```text
src/
  vid2vibe/
    __init__.py
    common/
      __init__.py
      contracts.py
      config.py
      diffusion_interface.py
      vae_interface.py
      conditioning_interface.py
    d_global/
      __init__.py
      conditioner.py
      model.py
      config.yaml
      README.md
    d_seq/
      __init__.py
      conditioner.py
      model.py
      config.yaml
      README.md
    d_temporal/
      __init__.py
      conditioner.py
      temporal_branch.py
      model.py
      config.yaml
      README.md
  tests/
    architecture/
    conditioning/
    evaluation/
```

The exact filenames may be adjusted only when required by the existing project
conventions. The directory boundaries are fixed.

## 4. Architecture contracts

Define typed interfaces and configuration schemas before connecting heavyweight
implementations.

### 4.1 Shared model contract

Represent the model conceptually as:

```text
noisy_audio_latent, diffusion_timestep, conditioning -> predicted_velocity
```

Define contracts for:

- Audio latent shape.
- Diffusion timestep representation.
- Conditional and unconditional conditioning.
- Batch dimensions and masks.
- Variant selection.
- Data-root and artifact paths.

The proposal’s planned audio latent is approximately:

- 30-second crop.
- 645 latent frames.
- 64 latent channels.
- Frozen Stable Audio Open VAE in the backend integration stage of this document.

Do not implement a fake VAE or fake denoiser, and do not claim that a placeholder
forward pass generates valid audio.

### 4.2 D-Global contract

Define the input/output contract for:

```text
32 CLIP frame features -> mean pooling -> one global conditioning token
```

D-Global must discard temporal ordering and must not accept scene cuts, motion,
musical onsets, or reference audio.

### 4.3 D-Seq contract

Define the input/output contract for:

```text
30-second crop -> 60 ordered CLIP features at 2 FPS -> positional information
```

The sequence length must be explicitly configured as 60. Do not inherit a
one-token-per-second assumption.

### 4.4 D-Temporal contract

Define the input/output contract for:

```text
D-Seq semantic tokens
+ two frame-aligned temporal channels
-> temporal branch
-> additive conditioning signal
```

The two channels are:

1. TransNet V2 scene-cut pulses with 50 ms Gaussian standard deviation.
2. Log mean RAFT optical-flow speed, initially sampled at 8 FPS and normalized per
   video/crop.

The target temporal rate is approximately 21.53 Hz, matching the audio latent
timeline. The scaffolding must define the shapes and metadata required for this
track but must not run TransNet V2 or RAFT.

## 5. Configuration defaults

Record the proposal’s shared defaults in configuration, without launching training:

- DiT: 12 layers, 768 dimensions, 12 heads.
- v-objective.
- Classifier-free conditioning dropout: 0.1.
- AdamW learning rate: `1e-4`.
- AdamW betas: `(0.9, 0.999)`.
- AdamW weight decay: `1e-3`.
- DDIM sampling: 250 steps.
- Guidance scale: 3.0.

These settings are shared experimental defaults. The scaffolding must not tune them.

## 6. Architecture tests

Create lightweight tests using synthetic tensors and metadata before backend
integration:

1. Configuration loads for all three variants.
2. D-Global accepts 32 frame features and produces one token.
3. D-Seq accepts 60 ordered tokens and preserves masks/order.
4. D-Temporal accepts 60 tokens plus exactly two temporal channels.
5. Invalid feature shapes fail explicitly.
6. Crop-relative timestamps and target temporal rate are represented in metadata.
7. Conditional and unconditional conditioning contracts are representable.
8. No test reads training media, downloads checkpoints, imports CUDA-only runtime
   components, or computes benchmark metrics.

These tests verify interfaces, not model quality or audio generation.

## 7. External source and backend integration

### 7.1 Vendor VidMuse

VidMuse is the primary external baseline and replication target. Vendor it into the
single repository without leaving a nested Git repository:

```bash
git clone https://github.com/ZeyueT/VidMuse /tmp/VidMuse-upstream
mkdir -p VidMuse
git -C /tmp/VidMuse-upstream rev-parse HEAD > VidMuse/UPSTREAM_COMMIT.txt
git -C /tmp/VidMuse-upstream archive HEAD | tar -x -C VidMuse
rm -rf /tmp/VidMuse-upstream
```

Keep its source isolated, do not edit it for Vid2Vibe, and record its license,
environment, checkpoint requirements, inference entrypoint, and upstream commit.

### 7.2 Inspect the diffusion foundation

Inspect Diff-V2M and stable-audio-tools as the implementation foundation for
`src/vid2vibe/common/`. Record exact commits, licenses, dependency requirements,
the Stable Audio Open VAE loader, DiT class, latent shape, v-objective, sampler,
and conditioning interfaces.

If Diff-V2M cannot legally be copied, use it as a reference or external dependency
and implement a clean wrapper under `src/vid2vibe/common/`. Do not silently
redistribute unlicensed source. Use separate environments for VidMuse and Vid2Vibe
if their dependencies conflict.

### 7.3 Functional backend smoke tests

After scaffolding, integrate the real Stable Audio Open VAE and DiT. This is still
architecture work, not training:

1. Import the VAE and DiT.
2. Encode/decode one permitted audio sample.
3. Verify approximately 645 by 64 latent shape for 30 seconds.
4. Run one synthetic denoiser forward pass.
5. Run one sampler/decoder smoke test if a checkpoint and suitable GPU are
   available.

Do not download the V2M corpus or create training checkpoints in this phase. If
the backend, checkpoint, GPU, or license is unavailable, record the blocker rather
than substituting a fake model.

### 7.4 Shared Vid2Vibe backend

Adapt the backend into `src/vid2vibe/common/`:

- Frozen Stable Audio Open VAE wrapper.
- DiT denoiser wrapper.
- v-objective:

  ```text
  z_t = alpha_t * z_0 + sigma_t * epsilon
  target = alpha_t * epsilon - sigma_t * z_0
  ```

- Classifier-free conditioning dropout probability 0.1.
- 12 layers, 768 dimensions, and 12 heads as the starting configuration.
- 250-step DDIM sampling and guidance scale 3.0.

Keep the VAE frozen and keep shared settings identical across the three variants.

## 8. Connect the three variants

### 8.1 D-Global

Connect 32 CLIP frame features through mean pooling to one token and then to DiT
cross-attention. It must not consume temporal features, onsets, or reference audio.

### 8.2 D-Seq

Connect 60 ordered CLIP tokens sampled at 2 FPS through positional information and
cross-attention. Do not silently reduce the sequence to one token or assume one
token per second.

### 8.3 D-Temporal

Add a two-channel, approximately 21.53 Hz latent-rate track to D-Seq:

- TransNet V2 scene-cut Gaussian pulses with 50 ms standard deviation.
- Log mean RAFT optical-flow speed, initially sampled at 8 FPS and normalized per
  video/crop.

Pass the track through a 1D convolution and zero-initialized linear projection,
then add it to the DiT representation. Preserve crop-relative timing and do not
read reference audio, onsets, or Sync Gain labels.

## 9. Functional architecture validation

Add or run tests under `src/tests/`:

1. All variants instantiate from configuration.
2. All variants use the same VAE and DiT settings.
3. VAE encode/decode works on a permitted smoke-test sample.
4. D-Global has one semantic token.
5. D-Seq and D-Temporal have 60 semantic tokens.
6. D-Temporal has exactly two latent-rate temporal channels.
7. Invalid shapes and missing artifacts fail explicitly.
8. Conditional and unconditional paths work.
9. Zero-initialized D-Temporal matches D-Seq before temporal weights update.
10. Permuting temporal features changes D-Temporal’s conditioning response.

These tests establish implementation readiness, not training quality.

## 10. Explicit non-goals

Do **not** do any of the following while executing this document:

- Download V2M metadata or media.
- Run TransNet V2, RAFT, CLIP extraction, Demucs, or VAE encoding.
- Implement a training loop.
- Run inference.
- Compute FAD, ImageBind, Sync Gain, or any other metric.
- Create checkpoints or generated audio.

Data preparation and model training belong to [`MODEL_TRAINING.md`](./MODEL_TRAINING.md).

## 11. Completion criteria

Model building is complete when:

- All project-owned files created by this phase are under `src/`.
- The three variant contracts and configurations exist.
- The shared interfaces document the proposal’s latent and conditioning shapes.
- Synthetic scaffolding tests pass.
- `src/` contains no downloaded data or checkpoints.
- The functional VAE/DiT backend is connected or a documented blocker is recorded.
- No model has been trained and no final benchmark result is claimed.

Then continue with [`MODEL_TRAINING.md`](./MODEL_TRAINING.md).
