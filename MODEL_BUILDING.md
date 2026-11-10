# Vid2Vibe Model Building Plan

## 1. Purpose and scope

This document defines how to obtain, inspect, and build the model architectures for
the Vid2Vibe project. It deliberately does **not** train models, download the large
training corpus, run inference, or compute final evaluation scores. Those activities
belong in [`MODEL_TRAINING.md`](./MODEL_TRAINING.md).

The project is a research study with a generative component:

> Given a silent video, generate a same-length music soundtrack that is semantically
> appropriate and temporally aligned with visual events.

The primary research question is whether explicit frame-aligned temporal conditioning
improves synchronization without materially reducing audio quality.

## 2. Required architecture roles

The implementation must distinguish these roles:

1. **Replication baseline:** VidMuse, using the official public repository and
   checkpoint where available.
2. **Diffusion foundation:** the public Diff-V2M/stable-audio-tools latent-audio
   infrastructure, used as an implementation foundation rather than claimed as the
   project contribution.
3. **Vid2Vibe variants:** three controlled variants that share the same generator,
   optimizer settings, data, seeds, and training budget, differing only in video
   conditioning.

The expected variants are:

| Variant | Conditioning | Purpose |
|---|---|---|
| `D-Global` | One mean-pooled CLIP token from 32 video frames | No explicit temporal information |
| `D-Seq` | 60 CLIP tokens sampled at 2 FPS with positional information | Tests time-varying semantic conditioning |
| `D-Temporal` | `D-Seq` plus frame-aligned scene-cut and motion signals | Tests explicit temporal conditioning |

The controlled comparison is the scientific core of the project. Do not change the
denoiser, VAE, crop policy, data split, seed policy, or sampling settings between
these variants unless the change is recorded as a separate experiment.

## 3. Repository and dependency setup

### 3.1 Preserve external code separately

Create a `third_party/` area for pinned external repositories. Do not silently copy
external source into the project’s own `src/` directory. Record the repository URL,
commit hash, license, local modifications, and dependency environment for each
dependency.

The expected external repositories are:

- [VidMuse](https://github.com/ZeyueT/VidMuse): primary baseline and replication
  target.
- [Diff-V2M](https://github.com/Tayjsl97/Diff-V2M): closest latent-diffusion
  foundation and reference implementation.
- [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools): Stable
  Audio VAE and audio-diffusion infrastructure.
- [Video2Music](https://github.com/AMAAI-Lab/Video2Music): optional comparison only;
  do not make it a prerequisite for the core project.

Use separate environments for VidMuse and Diff-V2M initially. Their dependencies and
metric implementations may conflict. Integrate only the interfaces required for the
Vid2Vibe experiment after each external example has been inspected.

### 3.2 Inspect before modifying

For each external repository:

1. Read its README, license, environment specification, data format, inference
   entrypoint, checkpoint requirements, and metric scripts.
2. Identify the exact model class, conditioning interface, audio representation,
   sampling configuration, and expected tensor shapes.
3. Run the smallest documented import or inference smoke test once the required
   checkpoint is available.
4. Record any mismatch between the paper and the public code.

Do not begin by rewriting the external repositories. The course permits starting
from existing code, but the team must understand and document the inherited
implementation.

## 4. Target project structure

The project-owned code should be organized around interfaces, not copied repository
layouts:

```text
src/
  data/
    paths.py
    manifests.py
    dataset.py
  conditioning/
    global_conditioner.py
    sequence_conditioner.py
    temporal_features.py
    temporal_branch.py
  models/
    vid2vibe.py
    variants.py
    configs/
  evaluation/
    interfaces.py
  utils/
```

The exact filenames may change after inspecting the foundation repository. The
important boundaries are:

- `data`: reads manifests and precomputed artifacts; it must not download media as a
  side effect.
- `conditioning`: converts stored video features into the conditioning contract.
- `models`: assembles the VAE, denoiser, conditioning modules, and variant selection.
- `evaluation`: defines shared interfaces only; metric execution belongs to the
  training/evaluation workflow.

All filesystem roots must be configurable through a project configuration or
`VID2VIBE_DATA_ROOT`. No model module may contain a machine-specific absolute path.

## 5. Architecture specification

### 5.1 Audio latent backbone

Use the frozen Stable Audio Open VAE specified by the proposal:

- Input: a 30-second music crop.
- Representation: approximately 645 latent frames and 64 channels.
- Decoder output: 44.1 kHz stereo waveform.

The VAE is not the research contribution and should remain frozen unless a separate
experiment explicitly studies it. The model-building stage must verify the encode
and decode interfaces and tensor shapes with a small synthetic or supplied audio
sample, but must not train the VAE.

### 5.2 DiT denoiser

Use the Diff-V2M/stable-audio-tools denoising design as the foundation. The planned
small model is:

- 12 transformer layers
- 768-dimensional embeddings
- 12 attention heads
- v-objective
- classifier-free conditioning dropout probability 0.1

These are proposal starting points, not immutable facts. Confirm that they fit the
available GPU memory and record any measured adjustment. Do not change architecture
size between the three core variants.

The model must expose a single conditioning interface that accepts the selected
variant’s conditioning object and supports both conditional and dropped-conditioning
passes for classifier-free guidance.

### 5.3 D-Global

Implement a baseline conditioning path that takes CLIP embeddings from 32 frames
sampled across the video, mean-pools them, and presents one global token to the
denoiser. This intentionally removes explicit temporal information.

Validate that the implementation does not accidentally retain frame positions or
temporal feature channels.

### 5.4 D-Seq

Implement a sequential semantic conditioning path that takes 60 CLIP tokens for a
30-second crop at 2 FPS and adds positional information. The denoiser reads these
tokens through cross-attention.

The sequence length must be explicit in configuration and must not inherit a
one-token-per-second assumption from the Diff-V2M implementation. Validate token
ordering, crop alignment, padding/truncation behavior, and batch dimensions.

### 5.5 D-Temporal

Build D-Temporal as D-Seq plus a frame-aligned two-channel temporal track:

1. **Scene-cut channel:** TransNet V2 cut timestamps converted to Gaussian pulses
   with proposal standard deviation 50 ms.
2. **Motion channel:** log mean RAFT optical-flow speed, sampled at 8 FPS and
   normalized per video.

Resample or project both channels to the approximately 21.5 Hz audio-latent frame
rate. The temporal branch should use a 1D convolution followed by a linear
projection into the DiT input dimension. Initialize the final projection at zero
so D-Temporal initially behaves like D-Seq; document whether the chosen foundation
supports this initialization cleanly.

The branch must preserve temporal order and align each latent frame with the
corresponding 30-second video interval. It must not access the reference audio or
reference onset labels during generation.

## 6. Shared architecture validation

Before any full training:

1. Instantiate each variant from configuration.
2. Check parameter counts and expected tensor shapes.
3. Run a forward pass with synthetic tensors.
4. Confirm classifier-free conditioning dropout works.
5. Confirm D-Global, D-Seq, and D-Temporal use identical denoiser and VAE settings.
6. Confirm D-Temporal’s zero-initialized projection makes its initial output
   equivalent to D-Seq up to numerical tolerance.
7. Test that changing the temporal track changes only D-Temporal outputs.
8. Test that a time permutation of temporal features changes the corresponding
   conditioning path rather than silently being ignored.
9. Record the configuration, dependency commits, parameter count, and validation
   results in the project log.

These are architecture tests only. A passing forward pass does not establish that
the model trains or produces good music.

## 7. Relationship to the baseline and contribution

The project must describe the architecture accurately:

- VidMuse is the primary baseline and replication target. It is an autoregressive
  MusicGen-based system using video features.
- Diff-V2M is a related latent-diffusion system and the practical foundation for
  the proposed generator.
- Vid2Vibe is not a from-scratch diffusion architecture. Its contribution is a
  frame-aligned temporal-conditioning extension and a controlled evaluation using
  Sync Gain.

Do not claim that using Diff-V2M unchanged is a new method. Any code inherited from
external repositories must remain attributable to its source.

## 8. Architecture-stage deliverables

The architecture stage is complete when the repository contains:

- Pinned external repository references and license notes.
- Separate environment/setup notes for baseline and diffusion dependencies.
- Configurable model and data-root interfaces.
- Instantiable D-Global, D-Seq, and D-Temporal architectures.
- Architecture smoke tests and tensor-shape checks.
- A record of known paper/code mismatches.
- No requirement for the full training corpus to be present.
- No training checkpoint or evaluation score presented as complete.

## 9. Uncertainties and assumptions to resolve

The following must be resolved and documented before final reporting:

1. **Compute:** VidMuse and Diff-V2M target CUDA GPUs; the local Mac is not assumed
   to be suitable for full training. Select a CMU cluster or approved cloud GPU.
2. **Diff-V2M license:** verify whether code can be copied or only used as a
   referenced dependency. Ask course staff if the license remains unclear.
3. **Stable Audio Open access:** accept the model license and record checkpoint
   provenance before using the VAE.
4. **Metric implementation compatibility:** paper-reported metrics and public code
   may differ. The evaluation workflow must record the exact implementation.
5. **Temporal detector choices:** verify TransNet V2 and RAFT versions, sampling,
   normalization, and runtime before freezing the feature format.
6. **Novelty claim:** perform a final literature check before claiming that
   frame-accurate conditioning and Sync Gain are unique.

## 10. Project contract: requirements that must not drift

An implementation agent must treat the following as fixed project requirements,
not optional suggestions:

1. The task is conditional audio generation, not audio retrieval, MIDI generation,
   video editing, or simply overlaying an existing soundtrack.
2. The input at generation time is a silent video. The output is a newly generated
   music waveform, not the reference audio from the dataset.
3. The course project requires a real-world generative task, an established
   baseline, at least one prior-result replication, multiple algorithms or variants
   in a controlled setting, and an evidence-based report.
4. The primary baseline is VidMuse. Running its official checkpoint and scoring it
   is the required practical replication target; it is not the same as retraining
   VidMuse from scratch.
5. The main research comparison is D-Global versus D-Seq versus D-Temporal.
6. The primary claim concerns synchronization, not universal state-of-the-art
   audio quality.
7. The architecture must remain separate from data downloading, feature extraction,
   training, inference, and metric computation.
8. V2M-bench is held out. No architecture, hyperparameter, detector threshold, or
   checkpoint-selection decision may use its reference audio.
9. The project must report negative, weak, or inconclusive results honestly. Do not
   change the research question after seeing favorable test results.

The course permits reusing existing code and using smaller models or subsets when
compute is limited. Reuse is acceptable only if the implementation records what was
inherited, what was changed, and what the team understood and verified.

## 11. Exact data-to-model interface

The architecture layer must consume prepared examples through a manifest-driven
interface. A training example represents one 30-second aligned crop and contains:

| Artifact | Producer | Consumer | Required properties |
|---|---|---|---|
| Video crop metadata | data pipeline | all variants | ID, source interval, duration, frame rate |
| Target music crop | data pipeline | VAE encoder/training | real associated music after documented cleaning |
| VAE latent \(z_0\) | frozen VAE preprocessing | DiT | approximately 645 x 64 for 30 seconds |
| 32-frame CLIP features | video feature pipeline | D-Global | fixed frame selection across the crop/video |
| 60 CLIP features | video feature pipeline | D-Seq/D-Temporal | ordered 2 FPS sequence |
| Cut pulses | TransNet V2 | D-Temporal | timestamps converted to 50 ms Gaussian pulses |
| Motion track | RAFT | D-Temporal | 8 FPS flow-derived log mean speed, per-video normalized |

The architecture must not infer missing artifacts by silently falling back to
another representation. Missing or malformed features should produce an explicit
error identifying the example and artifact version.

The model must expose a consistent conceptual interface:

```text
latent_audio, diffusion_timestep, conditioning -> predicted_v
```

The conditioning object must identify its variant and preserve masks or lengths
where padding is used. D-Global and D-Seq use cross-attention conditioning.
D-Temporal uses the same D-Seq cross-attention plus an additive frame-aligned
branch. The additive branch must not replace the semantic tokens.

## 12. Diffusion objective and sampling contract

The proposal specifies a v-objective. For a clean latent \(z_0\), noise
\(\varepsilon\), and schedule coefficients \(\alpha_t,\sigma_t\):

\[
z_t = \alpha_t z_0 + \sigma_t\varepsilon
\]

and the denoiser target is:

\[
\alpha_t\varepsilon - \sigma_t z_0.
\]

The architecture implementation must preserve this objective and expose the
conditioning-dropout path required for classifier-free guidance. It must not
silently substitute an epsilon objective, a different latent VAE, or a different
conditioning schedule.

The proposal starting configuration is:

- AdamW.
- Learning rate \(10^{-4}\).
- Betas 0.9 and 0.999.
- Weight decay \(10^{-3}\).
- 250-step DDIM sampling.
- Guidance scale 3.0.
- Conditioning dropout probability 0.1.

These are shared experimental defaults. Any change must be logged as a deliberate
configuration change and applied consistently to the core variants.

## 13. Temporal alignment contract

All temporal signals refer to the same 30-second crop. The implementation must:

1. Define whether timestamps are crop-relative or source-video-relative.
2. Convert source timestamps to crop-relative timestamps before feature creation.
3. Represent cut events as Gaussian pulses centered on detected cut times.
4. Preserve the motion signal’s chronological order.
5. Resample both channels to the VAE latent frame rate, approximately 21.53 Hz.
6. Verify that the first and last temporal samples correspond to the crop
   boundaries rather than to an accidental neighboring crop.
7. Store detector versions and preprocessing parameters in the feature manifest.

The proposal’s motivation is resolution: 2 FPS CLIP tokens provide roughly 500 ms
spacing, Diff-V2M rhythm features provide roughly 1-second spacing, while the
latent-aligned branch provides roughly 46 ms spacing. This resolution comparison is
the reason D-Temporal exists and must be preserved in the design explanation.

An optional D-Temporal-1Hz condition may be implemented only as a secondary
resolution control. It is not required for the minimum project and must not replace
the three proposal variants.

## 14. Architecture acceptance checklist

Before handing the repository to the training workflow, verify all of the following:

- [ ] VidMuse and Diff-V2M source commits are recorded.
- [ ] External licenses and any redistribution restrictions are recorded.
- [ ] Model construction does not download media or checkpoints implicitly.
- [ ] Model construction succeeds without the full training dataset.
- [ ] The VAE is frozen and has the expected latent shape.
- [ ] The denoiser has the planned layer, width, and head configuration.
- [ ] D-Global produces exactly one semantic conditioning token.
- [ ] D-Seq produces exactly 60 ordered semantic tokens for a 30-second crop.
- [ ] D-Temporal consumes the same 60 tokens plus exactly two aligned channels.
- [ ] The temporal projection is zero-initialized as specified.
- [ ] All variants share the same denoiser and VAE configuration.
- [ ] Conditional and unconditional forward passes are supported.
- [ ] Synthetic shape, masking, permutation, and zero-initialization checks pass.
- [ ] The architecture can be selected by configuration without code edits.
- [ ] No evaluation metric or benchmark result is computed in this stage.
