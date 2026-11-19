# Vid2Vibe Training and Evaluation Plan

## 1. Purpose and scope

This document defines the end-to-end data, training, replication, inference, and
evaluation workflow for the architectures in
[`MODEL_BUILDING.md`](./MODEL_BUILDING.md). It intentionally assumes that model
classes can already be instantiated and does not define architecture implementation.

The final study must answer:

> Does explicit frame-aligned temporal conditioning improve video/music
> synchronization over existing approaches while preserving audio quality and
> semantic fit?

The workflow has four distinct outputs:

1. A documented VidMuse replication attempt.
2. Baseline/reference outputs from Diff-V2M where feasible.
3. Results for D-Global, D-Seq, and D-Temporal under a controlled setup.
4. Per-example metrics, aggregate statistics, audio samples, and an auditable
   comparison report.

All work occurs from this single Git repository, but large data, checkpoints, and
generated media live outside it. The training workflow refers to the model packages
under `src/`, the isolated baseline clone under `VidMuse/`, and test/evaluation
specifications under `src/tests/`. It must not create a second project repository or
commit downloaded media.

## 2. Evaluation and data policy

### 2.1 Fixed held-out evaluation set

Use the official V2M-bench media from
[HKUSTAudio/VidMuse-V2M-Dataset](https://huggingface.co/datasets/HKUSTAudio/VidMuse-V2M-Dataset).
It contains approximately 300 real video/music pairs and is the held-out evaluation
set. Do not train or tune model parameters on these pairs.

Every evaluated model must receive the same:

- 300 benchmark videos, or a documented common subset if a file is unavailable.
- Video decoding and preprocessing.
- Fixed 30-second evaluation windows.
- Audio sample rate, channel format, and loudness policy.
- Inference/sampling protocol where applicable.
- Metric code and aggregation procedure.

The reference WAV files are used for evaluation, not provided to the model as input.
Save a committed benchmark manifest containing IDs, paths, duration, crop start,
and preprocessing metadata. If the official benchmark protocol requires full-length
VidMuse inference, report that replication separately; use common 30-second windows
for cross-model comparisons.

### 2.2 Training and validation data

Use the official V2M-20K ID list from
[Zeyue7/V2M](https://huggingface.co/datasets/Zeyue7/V2M). The list identifies
YouTube sources; the complete training media must be downloaded and processed
locally or on approved storage. It is not the same as the benchmark media.

The planned target is:

- Approximately 3,500 sampled IDs to obtain about 3,000 usable videos.
- Approximately 2,800 training videos.
- 200 validation videos.

Use a fixed random seed and save the exact sampled and successful IDs. Remove any
benchmark overlap before downloading or training. Keep raw media and checkpoints
outside Git and outside the project’s iCloud directory, for example under
`~/vid2vibe_data/` or an approved external volume. All scripts must take the data
root from configuration or `VID2VIBE_DATA_ROOT`.

The training corpus is real video with associated real audio; it is not an
AI-generated soundtrack dataset. Treat video frames as the input and cleaned music
audio as the target.

## 3. Data preparation sequence

Do these steps before model training, and make each step resumable and logged:

1. Download the V2M-bench release and verify that the expected benchmark files exist.
2. Download V2M/V2M-20K metadata and create a fixed sampled ID list.
3. Check benchmark exclusion and log every unavailable or malformed source.
4. Download the approved training subset with conservative rate limits and resume
   support. Do not bypass platform restrictions.
5. Extract/normalize audio and remove speech with Demucs according to the agreed
   preprocessing policy.
6. Apply documented duration, content, and static-video quality filters.
7. Create fixed 30-second training/validation crops. Save crop timestamps; do not
   resample the split after inspecting results.
8. Extract CLIP features at 2 FPS and the 32-frame global features.
9. Detect scene cuts with TransNet V2.
10. Extract motion with RAFT at the selected sampling rate, initially 8 FPS, and
    normalize per video.
11. Construct the D-Temporal two-channel track at the audio-latent frame rate.
12. Encode target music crops with the frozen Stable Audio Open VAE.
13. Write train and validation manifests containing paths, IDs, crop intervals,
    feature shapes, audio metadata, and preprocessing versions.
14. Run alignment checks on rendered examples and synthetic timing cases.

The dataloader must read manifests and precomputed artifacts. It must not download
media, run a heavyweight detector, or silently regenerate features during a
training job.

## 4. Phase A: VidMuse replication

VidMuse is the primary baseline and prior-result replication target. This phase is
required independently of whether the new model ultimately outperforms it.

1. Pin the VidMuse repository commit and create its documented environment.
2. Download the official VidMuse checkpoint and record its provenance.
3. Run the smallest official inference example.
4. Run the checkpoint on the V2M-bench videos using the repository’s documented
   inference settings.
5. Preserve generated audio, logs, runtime, GPU memory, failed examples, and
   exact configuration.
6. Score the generated outputs with the project’s frozen evaluation pipeline.
7. Compare measured values with the VidMuse paper values and explain differences in
   checkpoint, preprocessing, metric implementation, and window protocol.

The most important replication targets are:

- FAD, reported by the VidMuse paper around 2.459.
- ImageBind, reported by the VidMuse paper around 0.202.

The literature contains conflicting values for other metrics and even slightly
different FAD/ImageBind results in later papers. Treat published values as targets,
not guaranteed ground truth. Report both the published number and the project’s
measured number.

Do not describe running an official checkpoint as retraining VidMuse. It is a
checkpoint-based replication/evaluation unless the original training procedure is
actually reproduced.

## 5. Phase B: baseline sanity checks

Before training new variants:

1. Run the unmodified diffusion foundation on a very small prepared subset.
2. Verify that latent encoding, denoising, sampling, decoding, checkpoint saving,
   and resuming work.
3. If practical, run the published Diff-V2M checkpoint on the common benchmark
   inputs and score it with the same pipeline.
4. Record any incompatibility rather than silently changing the protocol.

This phase separates data and environment failures from problems in the new
conditioning branches.

## 6. Phase C: controlled Vid2Vibe training

Train the three variants using the same:

- Training and validation manifests.
- Crop policy.
- Feature files.
- Audio VAE.
- Denoiser size.
- Optimizer and learning-rate schedule.
- Batch/effective batch size.
- Number of optimization steps or epochs.
- Random seeds, where practical.
- Classifier-free conditioning dropout.
- Validation frequency and checkpoint policy.

### 6.1 D-Global

Train and validate the global semantic-conditioning model. Save the best checkpoint
according to a validation rule fixed before inspecting the benchmark test results.
Generate outputs for the common evaluation windows.

### 6.2 D-Seq

Train and validate the sequential CLIP-conditioning model using exactly the same
data and compute budget as D-Global. Confirm that its only intended difference is
the 2 FPS sequence and positional information.

### 6.3 D-Temporal

Train and validate the temporal-conditioning model using the same setup. Confirm that
the scene-cut and motion tracks are aligned to the same crops used for CLIP and
audio latents. Save examples that show the temporal features and generated outputs
for later qualitative analysis.

For each run, save:

- Configuration and dependency commits.
- Dataset manifest hash.
- Seed and hardware.
- Training/validation curves.
- Checkpoint path and selection criterion.
- Failed or skipped examples.
- Total GPU hours and cost equivalent.
- Generated evaluation audio.

## 7. Phase D: evaluation metrics

Use one metric implementation and preprocessing path for every model. Report each system’s FAD, ImageBind, Sync Gain, and secondary VeM-inspired transition–beat IoU, then compare systems on matched windows. Store per-video scores before computing aggregates. These are scores, not prespecified absolute pass/fail thresholds.

### 7.1 Core metrics

| Metric | Direction | What it measures | Role |
|---|---:|---|---|
| FAD | Lower | Audio distribution/realism relative to reference data | Primary audio-quality metric and VidMuse replication target |
| ImageBind | Higher | Semantic video/audio correspondence | Primary semantic metric and VidMuse replication target |
| Sync Gain | Higher | Cut/onset alignment beyond random temporal shifts | Primary project contribution metric |
| Transition–beat IoU (VeM-inspired adaptation) | Higher | One-to-one transition/beat matches within 0.5 s divided by their union | Secondary timing metric; no chance correction; not a verified VeM reproduction |

### Predeclared D-Temporal versus D-Seq margins

Report every system's individual scores. For the planned non-degradation claim, D-Temporal may have at most 10% higher FAD and 0.01 lower ImageBind than D-Seq. Use the same evaluation windows and require the relevant bound of a paired 95% bootstrap interval to exclude a worse degradation. For FAD, bootstrap `FAD(D-Temporal) - 1.10 * FAD(D-Seq)` and require its upper bound to be at most zero; for ImageBind, require the lower bound for `ImageBind(D-Temporal) - ImageBind(D-Seq)` to be at least -0.01. These are prospective, team-selected margins, not observed model scores. The current FAD bootstrap computes the unscaled difference only; extend it before drawing this conclusion.

### 7.2 Additional metrics

If the metric implementations and compute are reliable, also report:

- FD and KL for audio-distribution comparison.
- CLAP Density and Coverage for fidelity and diversity.
- BCS and BHS for beat-level synchronization.
- Human listening checks for musical quality and failure modes.

Do not replace an unavailable or incompatible metric with a silent proxy. Record
which implementation, feature model, sample rate, windowing, and reference set was
used for every metric.

### 7.3 Sync Gain

For each fixed evaluation crop:

1. Detect scene-cut timestamps \(C\) from the video.
2. Detect musical onset timestamps \(O\) from generated audio.
3. Count a hit when a cut is within the proposal tolerance \(\tau=100\) ms of an
   onset.
4. Compute the raw hit fraction.
5. Circularly shift all cuts by many random offsets and recompute the hit fraction.
6. Subtract the mean shifted score from the raw score.

The current proposal uses absolute distance, so an onset may be slightly before or
after a cut. Do not change this to a directional post-cut metric without recording a
new hypothesis and separate result. Use at least 300 random shifts, avoid trivial
zero/full-length shifts, and freeze the random seed and detector settings before
model comparison.

Run metric sanity tests before benchmark evaluation:

- Perfectly aligned synthetic pulses should produce a high positive score.
- Random pulses should produce a score near zero.
- A known temporal offset should be detectable.
- Ground-truth benchmark pairs should be compared with shifted controls.

Because dense onsets can inflate raw alignment, interpret Sync Gain together with
FAD, semantic metrics, and listening results. A model that places an onset at every
cut is not automatically better music.

## 8. Phase E: experiments and comparisons

Run the following experiments in order:

### E1: Metric and data validation

Compare real benchmark pairs with circularly shifted or mismatched controls. Confirm
that Sync Gain distinguishes genuine alignment. This is a gate for strong claims
about synchronization.

### E2: VidMuse replication

Compare the project’s VidMuse scores with the published FAD and ImageBind values.
Report protocol differences explicitly.

### E3: Existing-model synchronization audit

Where feasible, compute Sync Gain for VidMuse and Diff-V2M outputs. Use Caption2Music
as a low-timing control only if its implementation can be reproduced within scope.

### E4: Controlled ablation

Compare D-Global, D-Seq, and D-Temporal on exactly the same benchmark crops.
The primary hypothesis is:

```text
Sync Gain(D-Temporal) > Sync Gain(D-Seq) > Sync Gain(D-Global)
```

while FAD and ImageBind remain comparable.

### E5: Baseline comparison

Compare the best Vid2Vibe variant with VidMuse and, if available, Diff-V2M. Label
this as a comparison against published or public checkpoints unless both systems
were trained with matched data and compute.

### E6: Scaling, optional

If time and compute permit, train the best variant with several fixed training-set
sizes, such as 1,000, 2,000, and 3,000 usable videos. Keep validation and test
sets fixed. This is secondary to completing E1-E5.

## 9. Statistical and qualitative analysis

For every metric, retain one score per benchmark video. Report mean, median,
dispersion, and a paired bootstrap 95% confidence interval for model differences.
Use paired differences because every model is evaluated on the same videos and
windows.

At minimum, compute paired differences for:

- D-Temporal minus D-Seq.
- D-Seq minus D-Global.
- Best Vid2Vibe variant minus VidMuse.

Treat an improvement as supported only when the interval excludes zero and the
effect is meaningful under the project’s hypothesis. Include audio examples and
listening checks, especially for cases with unusually high Sync Gain or poor FAD.

## 10. Optional retraining and best-fit procedures

If computationally affordable, improve reliability without violating the controlled
design:

1. Train each core variant for multiple seeds and report mean and variation.
2. Use validation loss and fixed validation metrics for checkpoint selection; never
   select a checkpoint using V2M-bench results.
3. Resume from checkpoints after verifying optimizer and scheduler state.
4. Run a small hyperparameter sweep on the training/validation split only.
5. Freeze the final configuration before evaluating the benchmark.
6. If E1 confirms a weak but real high-synchronization subset, optionally run a
   pre-registered secondary experiment on that subset. Do not replace the primary
   all-data result with it.

Do not tune thresholds, model variants, or sampling settings repeatedly against
the held-out benchmark. Such tuning makes the comparison invalid.

## 11. Required output artifacts

The completed workflow should produce:

- `train_manifest` and `val_manifest` with hashes and split rationale.
- Immutable V2M-bench manifest and fixed evaluation windows.
- VidMuse replication outputs and comparison table.
- Optional Diff-V2M/Caption2Music outputs with protocol notes.
- Checkpoints and run metadata outside Git, with reproducible references.
- Per-video metric files and aggregate tables.
- Paired-bootstrap results and plots.
- Representative audio/video examples.
- GPU-hour, cost, failure, and research logs.
- A written account of borrowed code, project-owned changes, human work, and AI
  assistance.

## 12. Completion criteria

The project is complete when:

1. The VidMuse replication attempt has been run and compared with published values.
2. All three Vid2Vibe variants have been trained or a documented compute limitation
   explains any missing variant.
3. All completed variants use the same train/validation/test protocol.
4. FAD, ImageBind, and Sync Gain are computed consistently.
5. The ablation and baseline comparisons have per-video uncertainty estimates.
6. Audio quality and synchronization are interpreted together.
7. Negative or inconclusive results are reported rather than replaced by favorable
   subsets.
8. The final report distinguishes replication, borrowed implementation, and new
   project contributions.

## 13. Sweeping uncertainties and assumptions

Resolve these before committing to final claims:

1. **Training media availability:** V2M-20K provides IDs, not necessarily
   redistributable media. Confirm that YouTube acquisition is allowed by course staff
   and retain failure logs.
2. **Compute:** full VidMuse reproduction is likely infeasible relative to its
   published training compute. The planned result is a checkpoint replication plus a
   smaller, documented Vid2Vibe training study.
3. **Metric reproducibility:** VidMuse and Diff-V2M report conflicting values and may
   use different implementations. Freeze and publish the exact local protocol.
4. **Benchmark protocol:** full-length VidMuse evaluation and 30-second diffusion
   evaluation are not automatically comparable. Report separate replication and
   common-window comparisons.
5. **Data contamination:** verify that no V2M-bench IDs enter training or validation.
6. **Temporal directionality:** the proposal’s Sync Gain uses symmetric timing
   tolerance. A post-cut-only interpretation is a different metric and requires a
   separate experiment.
7. **Novelty:** perform a final literature search before claiming that no prior work
   uses frame-level temporal conditioning or a related synchronization metric.

## 14. Project contract and non-negotiable constraints

This workflow exists to satisfy the course project, not to pursue an unconstrained
engineering redesign. The implementation agent must preserve these requirements:

- Identify and solve a real generative modeling task.
- Use a real dataset and explain how it is obtained.
- Establish VidMuse as an appropriate baseline.
- Replicate at least one prior reported result, with the published number and the
  project’s measured number shown together.
- Compare multiple methods in a controlled setting.
- Report the experiment design, human work, AI assistance, compute, and limitations.

The project is framed as a research study with a model contribution:

> We test whether frame-aligned scene-cut and motion conditioning improves a latent
> video-to-music diffusion model’s synchronization with visual events without
> sacrificing audio quality or semantic relevance.

Do not silently reframe the project as:

- a generic music-generation system;
- a state-of-the-art benchmark competition;
- a video-to-MIDI system;
- a soundtrack retrieval or overlay system;
- a reproduction of the entire VidMuse training run;
- a claim that the model is better merely because one metric increases.

## 15. Dataset facts and split rules

### 15.1 Dataset roles

The project uses different data sources for different roles:

| Dataset/source | Contents | Role |
|---|---|---|
| V2M metadata | IDs and split lists for the broader V2M collection | Select training sources |
| V2M-20K | 20,000 high-ranked V2M IDs, approximately 600 hours in the source collection | Training-source pool |
| V2M-bench | 300 expert-selected video/music pairs, approximately 9 hours | Held-out test/evaluation |
| Local derived artifacts | CLIP, cuts, motion, VAE latents, manifests | Model inputs and targets |

V2M-20K is not a downloadable collection of all training MP4/WAV files in the
planned workflow. The project reconstructs an approved subset from its YouTube IDs.
V2M-bench is the separately released benchmark media. The training targets are
real associated music after documented speech removal; they are not AI-generated
soundtracks.

### 15.2 Planned volume

The proposal targets approximately:

- 3,500 sampled V2M-20K IDs;
- approximately 3,000 usable videos after unavailable or malformed IDs;
- approximately 90 hours of training media;
- 2,800 training videos;
- 200 validation videos;
- 300 V2M-bench test pairs.

The 3,500 and 3,000 values are targets, not permission to fabricate missing data.
Report the actual sampled, downloaded, filtered, train, and validation counts.
If yield or compute requires a smaller target, freeze the reduced target before
training and explain it in the report.

### 15.3 Split construction

Construct the split in this order:

1. Start from V2M-20K IDs.
2. Remove all known V2M-bench IDs.
3. Sample candidate IDs with a fixed seed.
4. Record all candidates, successful downloads, and failures.
5. Apply the documented quality/content filters.
6. Assign 200 usable videos to validation using a fixed seed.
7. Assign the remaining usable videos to training.
8. Never move an example between train and validation after training begins.

The same train and validation manifests must be used for D-Global, D-Seq, and
D-Temporal. The same held-out benchmark manifest must be used for every evaluated
model. Different random crops during training are allowed only if the crop policy
and seed are shared; benchmark windows must be fixed.

## 16. Data quality and preprocessing details

The proposal and implementation plan require a documented preprocessing pipeline.
The exact implementation may change after inspection, but the following decisions
must be explicit:

- Video is treated as silent input during generation.
- Associated audio is the training target.
- Speech is removed with Demucs according to the selected model and stem policy.
- Audio is normalized consistently and retains the format required by the VAE.
- Training and validation examples are aligned 30-second video/audio crops.
- CLIP is extracted at 2 FPS for D-Seq/D-Temporal.
- Global conditioning uses 32 frames across the relevant video interval.
- TransNet V2 provides scene cuts.
- RAFT provides motion, initially at 8 FPS.
- Cut and motion features are converted to the latent-aligned two-channel track.
- Every derived artifact records its source ID, crop interval, tool version, and
  feature shape.

The implementation plan estimates peak storage around 160 GB while raw video,
audio, stems, and features coexist. After verification, raw media may be deleted
only when the manifest and derived artifacts are known to be complete. Checkpoint
storage may exceed 30 GB. Use local or approved external storage, not iCloud or
Git, for media and checkpoints.

## 17. Baseline replication protocol

VidMuse is the primary baseline because the proposal identifies it as the reference
model and because the course requires a prior-result replication. The replication
has two distinct purposes:

1. Establish that the public VidMuse checkpoint can be run and scored.
2. Measure how closely the local result approaches the paper’s reported result.

It does not require reconstructing VidMuse’s full-scale training data or compute.
The paper’s training run used substantially more compute than this project expects.

Record:

- VidMuse repository commit.
- Checkpoint URL/version and checksum if available.
- Python/PyTorch/CUDA environment.
- Benchmark manifest and input preprocessing.
- Full-length versus 30-second inference protocol.
- Output sample rate, channels, duration, and resampling.
- Failed or skipped benchmark examples.
- FAD and ImageBind implementation details.
- Runtime, memory, and GPU hours.

The VidMuse paper values are approximate replication targets:

| Metric | VidMuse paper target | Later Diff-V2M paper value | Project treatment |
|---|---:|---:|---|
| FAD | 2.459 | 2.5875 | Primary replication target; explain protocol differences |
| ImageBind | 0.202 | 0.1963 | Primary replication target; explain protocol differences |
| FD, KL, Density, Coverage | Reported, but conflicting | Conflicting | Secondary unless implementation is verified |

Do not report a number as a successful replication without specifying the exact
metric implementation and evaluation protocol. The public code and papers may not
use identical feature extractors or windows.

## 18. Fixed experiment matrix

The minimum study consists of these rows:

| ID | System | Trained by project? | Required purpose |
|---|---|---:|---|
| E1 | Ground-truth versus shifted/mismatched pairs | No | Validate Sync Gain |
| E2 | Official VidMuse checkpoint | No | Replicate prior result |
| E3 | VidMuse, optionally Diff-V2M and Caption2Music | No/optional | Audit existing systems’ timing |
| E4a | D-Global | Yes | Semantic-only diffusion control |
| E4b | D-Seq | Yes | Time-varying semantic control |
| E4c | D-Temporal | Yes | Proposed temporal-conditioning method |
| E5 | Best Vid2Vibe versus VidMuse | Yes/No | Compare proposed method with primary baseline |
| E6 | Training-size scaling | Optional | Study 1,000–3,000 video effects |

The proposal’s expected ordering is:

\[
\mathrm{SG}(\mathrm{D\text{-}Temporal})
>
\mathrm{SG}(\mathrm{D\text{-}Seq})
>
\mathrm{SG}(\mathrm{D\text{-}Global}).
\]

This is a hypothesis, not a result. The report must preserve the same ordering
whether the observed result supports it or not.

## 19. Metric definitions and interpretation

### 19.1 Audio and semantic metrics

- **FAD:** primary distribution/realism measure; lower is better.
- **FD and KL:** secondary audio distribution measures; lower is generally better,
  but implementation must match the stated feature extractor.
- **CLAP Density and Coverage:** secondary fidelity/diversity measures.
- **ImageBind:** semantic video/audio similarity; higher is better.
- **BCS and BHS:** beat-level synchronization measures where the implementation is
  available and verified.

The standard metrics do not directly measure whether music changes near a visual
cut. This is why Sync Gain is a project contribution rather than a replacement for
FAD or semantic metrics.

### 19.2 Sync Gain implementation contract

For each fixed 30-second window:

- \(C\): scene-cut timestamps from TransNet V2;
- \(O\): onset timestamps detected from generated or reference music;
- \(\tau=100\) ms;
- \(L=30\) seconds, unless the crop duration is explicitly different;
- \(H(C,O)\): fraction of cuts with an onset within \(\tau\);
- null score: average \(H\) after random circular shifts of cuts;
- Sync Gain: raw score minus null score.

Require at least five cuts in a window for a stable per-window score, and report
how many benchmark examples qualify. Use a fixed random seed and at least 300
nontrivial circular shifts. The proposal’s formula is symmetric:
an onset may precede or follow a cut. A post-cut-only score is a separate metric,
not an implementation detail.

The implementation plan’s rough pilot found a small positive true-versus-shifted
signal and dense music onsets. Treat this as a reason to run E1—not as proof that
the metric or the learned signal is strong. A model can increase Sync Gain by
placing too many onsets, so inspect FAD and listen to samples.

## 20. Checkpoint selection and retraining policy

The held-out benchmark is test data. It may not determine which checkpoint, seed,
threshold, or hyperparameter is selected. Use validation loss and predeclared
validation criteria for selection.

If compute allows:

1. Train each core variant with at least two seeds.
2. Use the same seed set across variants.
3. Select checkpoints using validation-only rules.
4. Average or report variation across seeds rather than selecting the favorable
   seed after looking at V2M-bench.
5. Run a small validation-only hyperparameter sweep after the smoke run.
6. Freeze the final configuration and evaluate once on the benchmark.

If compute does not allow this, prioritize one complete, reproducible run of all
three variants over many runs of only D-Temporal. A fair ablation is more valuable
to this project than an over-tuned single model.

## 21. Required research logs and reporting

Every training/evaluation run must log:

- Date and run identifier.
- Variant and config.
- Data manifest hashes and counts.
- External dependency commits.
- Checkpoint initialization.
- Seed, hardware, GPU type, and GPU hours.
- Training steps, batch/effective batch size, and learning-rate schedule.
- Validation metrics and checkpoint-selection reason.
- Inference settings and output format.
- Per-video metric file path.
- Failures and manual interventions.

The course requires reporting meaningful human work and AI assistance. The final
materials should distinguish:

- Human decisions: research question, experiment contrasts, go/no-go gates,
  metric validation, listening judgments, and interpretation.
- AI-assisted work: coding/debugging help, literature search, plotting, or prose
  assistance, if used.
- Verification: tests, source-paper checks, second-person code review, synthetic
  metric cases, and reproduced baseline measurements.

## 22. Training-stage acceptance checklist

- [ ] V2M-bench is downloaded and excluded from train/validation.
- [ ] The fixed benchmark manifest and crop windows are committed.
- [ ] Actual train/validation counts and failures are recorded.
- [ ] All derived features and latents pass shape/alignment checks.
- [ ] VidMuse inference runs or its failure is documented.
- [ ] VidMuse FAD/ImageBind are measured with protocol notes.
- [ ] E1 validates Sync Gain before strong synchronization claims.
- [ ] D-Global, D-Seq, and D-Temporal use identical data and budget.
- [ ] Checkpoint selection never uses test metrics.
- [ ] Every generated output can be traced to a model/config/run.
- [ ] Per-video metrics are preserved before aggregation.
- [ ] Paired bootstrap intervals are reported for core contrasts.
- [ ] Audio examples are reviewed alongside numerical results.
- [ ] Compute, human work, and AI-use logs are complete.


---

## Operational runbook (consolidated)

The following runbook was consolidated from `src/TRAINING_RUNBOOK.md`. It is a historical operational record; verify prerequisites, paths, and commands before running.

# Vid2Vibe training runbook

Commands for `MODEL_TRAINING.md`, from local checks to GPU runs. Run them from `src/`.
Everything large (media, features, latents, checkpoints, outputs) lives under the data
root, `$VID2VIBE_DATA_ROOT` (default `~/vid2vibe_data`), never in Git or iCloud.

Status of each step and its blockers is in [Model status](MODEL_STATUS.md#training-stage-preparation-report).

## 1. Local environment and tests (macOS arm64)

```bash
uv venv --python 3.10 ~/vid2vibe_data/envs/vid2vibe
VIRTUAL_ENV=~/vid2vibe_data/envs/vid2vibe uv pip sync requirements-lock.txt
~/vid2vibe_data/envs/vid2vibe/bin/python -m pytest -rs
```

The tests use synthetic data only. Some extractor tests use model weights from the user
cache (CLIP ViT-B/32, RAFT-small, VGGish, htdemucs); each skips with its reason if the
weights are not cached. The VAE and CUDA tests are skipped and say why.

`requirements-lock.txt` is the macOS lock. On Linux use `env/linux-cuda/` (section 5).

## 2. Data: point at the downloaded media, then build splits, manifests, and features

Expected layout under the data root (configurable in `vid2vibe/data/data_config.yaml`):

| Path | Contents | Present now? |
|---|---|---|
| `v2m_metadata/{V2M,V2M-20k,V2M-bench}.txt` | ID lists | yes |
| `v2m_bench/video/{id}.mp4`, `v2m_bench/audio/{id}.wav` | 300 benchmark pairs | yes |
| `v2m_train/manifests/{train_candidate,validation,validation_replacement}_ids.txt` | candidate lists | yes |
| `v2m_train/raw/validation/{id}.mp4` | validation videos with audio | yes (200 usable) |
| `v2m_train/raw/train/{id}.mp4` | training videos with audio | **no** |

Freeze the split once the training media is downloaded. It refuses to change after that:

```bash
python -m vid2vibe.data.prepare splits
python -m vid2vibe.data.prepare manifests
python -m vid2vibe.data.prepare status
```

Derived artifacts. Every stage is resumable, logs failures, and accepts `--limit N`,
`--ids a,b`, and `--device cuda`:

```bash
for split in train val; do
  python -m vid2vibe.data.prepare audio  --split $split
  python -m vid2vibe.data.prepare stems  --split $split --device cuda   # Demucs htdemucs
done
for split in train val bench; do
  python -m vid2vibe.data.prepare clip   --split $split --device cuda   # CLIP ViT-B/32
  python -m vid2vibe.data.prepare cuts   --split $split --device cuda   # TransNet V2
  python -m vid2vibe.data.prepare motion --split $split --device cuda   # RAFT-small, 8 FPS
  python -m vid2vibe.data.prepare tracks --split $split
done
python -m vid2vibe.data.prepare latents --split train --device cuda    # needs the VAE (see 4)
python -m vid2vibe.data.prepare latents --split val   --device cuda
python -m vid2vibe.data.prepare verify  --split train --variant d_temporal
python -m vid2vibe.data.prepare verify  --split val   --variant d_temporal
python -m vid2vibe.data.prepare verify  --split bench --variant d_temporal
```

The benchmark needs conditioning features only; generation never reads its audio.

## 3. Smallest local smoke tests

```bash
python -m vid2vibe.training.smoke               # reduced DiT, CPU, about 10 s
python -m vid2vibe.training.smoke --full-size   # real 144M-parameter DiT, about 2 min
```

Both run on synthetic data: train → checkpoint → resume → reload `best.pt` → a 2-step
sample for each variant. They are plumbing checks, not results.

To exercise the real-data feature path on a few files without touching the real derived
folders, point `VID2VIBE_DATA_ROOT` at a scratch directory that symlinks the media
folders, then run the section 2 stages with `--split bench --limit 2`.

## 4. Gated VAE (your action) and VidMuse baseline

Stable Audio Open VAE: accept the license at
https://huggingface.co/stabilityai/stable-audio-open-1.0 with your account, then:

```bash
hf download stabilityai/stable-audio-open-1.0 vae_model.ckpt vae_model_config.json --local-dir ~/vid2vibe_data/checkpoints/pretrained/stable-audio-open-1.0
```

```bash
VID2VIBE_RUN_BACKEND_SMOKE=1 python -m pytest tests/integration/test_backend_smoke.py -rs
```

VidMuse (GPU machine; separate Python 3.9 environment):

```bash
bash env/linux-cuda/setup_vidmuse_env.sh ~/vid2vibe_envs/vidmuse
hf download HKUSTAudio/VidMuse state_dict.bin compression_state_dict.bin --local-dir ~/vid2vibe_data/checkpoints/vidmuse
python -m vid2vibe.baselines.vidmuse check-model-dir --model-dir ~/vid2vibe_data/checkpoints/vidmuse
```

Smallest official inference example. The upstream sample video is not vendored (media
policy), so fetch it at the pinned commit into a directory outside the repo:

```bash
mkdir -p ~/vid2vibe_data/outputs/vidmuse/example_in && curl -L -o ~/vid2vibe_data/outputs/vidmuse/example_in/sample.mp4 https://raw.githubusercontent.com/ZeyueT/VidMuse/1e9296e78a85c4a3f291be37a2d6de42c1d26222/dataset/example/infer/sample.mp4
```

```bash
python -m vid2vibe.baselines.vidmuse infer --python ~/vid2vibe_envs/vidmuse/bin/python --model-dir ~/vid2vibe_data/checkpoints/vidmuse --video-dir ~/vid2vibe_data/outputs/vidmuse/example_in --raw-dir ~/vid2vibe_data/outputs/vidmuse/example_out
```

Benchmark, common 30 s windows (cross-model comparison):

```bash
python -m vid2vibe.baselines.vidmuse prepare-windows --out-dir ~/vid2vibe_data/outputs/vidmuse/windows
python -m vid2vibe.baselines.vidmuse infer --python ~/vid2vibe_envs/vidmuse/bin/python --model-dir ~/vid2vibe_data/checkpoints/vidmuse --video-dir ~/vid2vibe_data/outputs/vidmuse/windows --raw-dir ~/vid2vibe_data/outputs/vidmuse/raw_windows
python -m vid2vibe.baselines.vidmuse collect --raw-dir ~/vid2vibe_data/outputs/vidmuse/raw_windows --out-dir ~/vid2vibe_data/outputs/vidmuse/bench
```

Full-length replication (VidMuse paper protocol; score separately, never mix with the
common-window numbers):

```bash
python -m vid2vibe.baselines.vidmuse infer --python ~/vid2vibe_envs/vidmuse/bin/python --model-dir ~/vid2vibe_data/checkpoints/vidmuse --video-dir ~/vid2vibe_data/v2m_bench/video --raw-dir ~/vid2vibe_data/outputs/vidmuse/raw_full
```

## 5. GPU machine setup and training

```bash
bash env/linux-cuda/setup_train_env.sh ~/vid2vibe_envs/train
```

Before any long run, set `budget.max_steps` in `vid2vibe/training/train_config.yaml`
from the measured s/step (section 7) and your GPU-hour budget, then freeze the file.
All three variants read the same file and the same manifests:

```bash
python -m vid2vibe.training.train --variant d_global   --run-name d_global_s42
python -m vid2vibe.training.train --variant d_seq      --run-name d_seq_s42
python -m vid2vibe.training.train --variant d_temporal --run-name d_temporal_s42
```

Runs go to `<data_root>/runs/<variant>/<run_name>/` and contain `run.json`,
`metrics.jsonl`, `checkpoints/step_*.pt`, `latest.json`, and `best.pt` (lowest EMA
validation loss; validation set only).

## 6. Resume, generate, and evaluate

Resuming refuses changed configs or manifests. Only `budget.max_steps`, workers,
device, and logging/checkpoint intervals may change:

```bash
python -m vid2vibe.training.train --variant d_temporal --run-name d_temporal_s42 --resume
```

Generate the benchmark windows (250 DDIM steps, guidance 3.0, seeded per crop):

```bash
python -m vid2vibe.inference.generate --checkpoint ~/vid2vibe_data/runs/d_temporal/d_temporal_s42/checkpoints/best.pt --split bench --out-dir ~/vid2vibe_data/outputs/d_temporal_s42/bench --pad-to-crop
```

Score the ground truth first (it caches the reference embeddings), then each system,
then the paired comparisons:

```bash
python -m vid2vibe.evaluation.evaluate score --system ground_truth --out-root ~/vid2vibe_data/outputs/metrics
python -m vid2vibe.evaluation.evaluate score --system d_temporal_s42 --audio-dir ~/vid2vibe_data/outputs/d_temporal_s42/bench --out-root ~/vid2vibe_data/outputs/metrics
python -m vid2vibe.evaluation.evaluate score --system vidmuse --audio-dir ~/vid2vibe_data/outputs/vidmuse/bench --out-root ~/vid2vibe_data/outputs/metrics
python -m vid2vibe.evaluation.evaluate compare --out-root ~/vid2vibe_data/outputs/metrics --a d_temporal_s42 --b d_seq_s42
```

Metrics: VeM-inspired transition–beat IoU (TransNet V2 cuts, librosa beats; one-to-one matching within 0.5 s; no chance correction), Sync Gain (TransNet V2 cuts, librosa onsets, τ = 100 ms, 1000 seeded shifts,
≥ 5 cuts), FAD (VGGish 16 kHz, Diff-V2M settings), ImageBind (vision vs audio cosine).
Every system is scored on the same 29.954 s window per benchmark video.

## 7. GPU-side smoke test (must pass before a long run)

Run it after sections 2 and 4, with real train/val latents and features present:

```bash
python -m vid2vibe.training.gpu_smoke --variant d_temporal --crops 16
```

It loads a real batch, runs two optimizer steps at the configured micro-batch size
(reporting s/step and peak GPU memory), saves a checkpoint, resumes it in a fresh
trainer for one more step, reloads `best.pt`, and samples and decodes one validation
crop (250 steps) to `runs/_gpu_smoke/d_temporal/smoke_sample.wav`. Repeat it for
`d_global` and `d_seq` if time allows. It has **not** been run yet: it needs a CUDA
GPU, the VAE checkpoint, and prepared latents.

