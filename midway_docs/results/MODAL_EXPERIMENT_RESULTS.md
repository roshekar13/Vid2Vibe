# Vid2Vibe: experimental results on Modal

Status: 4 December 2026. These are experimental results from the completed runs, not published VidMuse results. Values below come from the run output shared by the team; raw artifacts remain on the Modal volume `vid2vibe-data`.

## Setup and training

| Item | Observed setting |
|---|---|
| GPU | NVIDIA L40S, 48 GB, on Modal |
| Training dataset | 579 training clips and 199 validation clips, after excluding one broken validation video |
| Evaluation dataset | 300 held-out benchmark videos; not used for training |
| Models | D-Global, D-Seq and D-Temporal; one training run each, random seed 42 |
| Training budget | 1,000 optimizer steps per variant; these runs are not evidence of convergence |
| Optimizer | AdamW; learning rate 0.0001, betas (0.9, 0.999), weight decay 0.001 |
| Batch and precision | Batch size 8, gradient accumulation 4, effective batch 32; CUDA bfloat16 |
| Validation and checkpoints | Validation every 100 steps; checkpoints every 25 steps; best checkpoint selected by EMA validation loss. The reported best checkpoints were at step 1,000. |
| Best EMA validation loss | D-Global 0.791817; D-Seq 0.791772; D-Temporal 0.791758 |
| Inference | 300 generated benchmark windows per model; approximately 29.954 seconds each; 250 DDIM steps, guidance 3.0, generation seed 0 |

The short validation video `HgJQ3UZwTrs` was excluded from the original 200-item validation split. The validated data configuration is `/data/runs/configs/data_validated.yaml` on Modal. Training checkpoints are under `/data/runs/<variant>/<variant>_modal_s42/checkpoints/` and generated benchmark audio is under `/data/outputs/<variant>_modal_s42/bench/`.

The logs showed typical training-step timings around 0.33–0.35 seconds, excluding validation and checkpoint overhead. D-Seq's 300-window generation took roughly 25–30 minutes, inferred from periodic progress saves; this is not a measured end-to-end runtime. Total GPU hours, actual cost, and current credit balance have not been verified and should be obtained from Modal billing. Modal's Python 3.10 image generated an end-of-life warning, but the reported jobs completed.

## Held-out results

FAD is lower-is-better; ImageBind, Sync Gain and transition–beat IoU are higher-is-better. FAD and ImageBind used 300 windows, as did transition–beat IoU. Sync Gain used the 271 qualifying windows with at least five cuts.

| System | FAD ↓ | ImageBind ↑ | Sync Gain ↑ | Transition–beat IoU ↑ |
|---|---:|---:|---:|---:|
| D-Global | 3.2948 | 0.21384 | -0.00519 | 0.24287 |
| D-Seq | 3.2540 | 0.21684 | -0.00301 | 0.24055 |
| D-Temporal | 3.2053 | 0.22255 | 0.05759 | 0.24198 |
| VidMuse (pretrained baseline) | 3.0341 | 0.20806 | -0.01131 | 0.23892 |
| Reference audio | 0.0000* | 0.24250 | — | — |

*Reference FAD is zero because the reference distribution is compared with itself; it is a sanity check, not a generative model score. FAD uses VGGish embeddings against benchmark reference audio. ImageBind measures video–audio semantic similarity. Timing scores are stored in `/data/outputs/metrics_timing/` and quality scores in `/data/outputs/metrics_quality/`.

## Paired comparisons

Differences are first system minus second system. Intervals are paired 95% bootstrap intervals: 10,000 resamples for per-window metrics and 1,000 for FAD. For FAD a negative difference favors the first system.

| Comparison | Metric | Difference | 95% interval |
|---|---|---:|---:|
| D-Temporal − VidMuse | Sync Gain | +0.06890 | [0.04784, 0.08972] |
| D-Temporal − VidMuse | Transition–beat IoU | +0.00306 | [-0.00416, 0.01021] |
| D-Temporal − VidMuse | ImageBind | +0.01450 | [0.00309, 0.02562] |
| D-Temporal − VidMuse | FAD | +0.17124 | [-0.23452, 0.53840] |
| D-Temporal − D-Seq | Sync Gain | +0.06061 | [0.04878, 0.07219] |
| D-Temporal − D-Seq | Transition–beat IoU | +0.00143 | [-0.00364, 0.00666] |
| D-Temporal − D-Seq | ImageBind | +0.00571 | [0.00233, 0.00903] |
| D-Temporal − D-Seq | FAD | -0.04864 | [-0.13097, 0.03047] |
| D-Seq − D-Global | Sync Gain | +0.00218 | [-0.00664, 0.01127] |
| D-Seq − D-Global | Transition–beat IoU | -0.00233 | [-0.00594, 0.00119] |
| D-Seq − D-Global | ImageBind | +0.00300 | [0.00025, 0.00583] |
| D-Seq − D-Global | FAD | -0.04085 | [-0.10792, 0.02495] |

On this benchmark, D-Temporal has higher Sync Gain and ImageBind than both D-Seq and VidMuse, with paired intervals excluding zero. Its FAD and transition–beat differences against either comparator have intervals that include zero. The VidMuse comparisons use 271 qualifying windows for Sync Gain and 300 for the other metrics. These intervals quantify variation across evaluation windows for these checkpoints, not variation across training seeds. They do not establish convergence, listening quality, or generalization across independently trained models. The project’s separate prespecified FAD non-degradation test uses a scaled difference and is not established by the unscaled FAD interval above.

## VidMuse baseline and provenance

The official pretrained VidMuse checkpoint was run on the same 300 benchmark windows and scored with the same metrics. This is checkpoint inference, not VidMuse retraining. Generation used 30-second video crops, top-k 250, top-p 0, temperature 1 and classifier-free guidance 3; outputs were 32 kHz mono. The generation log warned that some images might already be rescaled; the actual input values and any effect on the result have not been verified. The paired D-Temporal-minus-VidMuse comparisons above were reported by Modal apps `ap-SAPSxU8nAOlI53NkbEfwO2` and `ap-cBpIGctqKtL90EVmshcsfb`.

The project plan lists the paper's approximately 2.459 FAD and 0.202 ImageBind as published reference values, not our results. Differences in evaluation protocol and implementation mean the matched-window result is not a direct reproduction of the paper's full-length protocol. VidMuse timing and quality outputs were reported by Modal apps `ap-rZq41z1EYVPDqIqP1TVQmM` and `ap-AITY3rNh3fA9baVGbeeFC8`, respectively.

Sources: Modal job output and comparison JSON printed in the team's terminal logs, including timing comparison app `ap-C4Gql8DufJ8edaaxsfa4Rw` and quality comparison app `ap-YWe7Pg5xfy7uKIQZpVvEGb`; configuration and protocol are documented in [MODEL_TRAINING.md](../../MODEL_TRAINING.md). No raw model weights or generated audio are committed in this file.
