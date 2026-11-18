# E1 protocol (frozen before any benchmark computation)

Frozen: 2026-11-17, before any cut, onset or Sync Gain value was computed on V2M-bench.
Nothing computed under this protocol may be used to choose settings, thresholds or variants.
These settings are the existing repository defaults; none was changed for E1.

| Setting | Value | Source |
|---|---|---|
| Benchmark | V2M-bench, 300 IDs in `v2m_metadata/V2M-bench.txt` | `src/vid2vibe/data/data_config.yaml` |
| Window | `[0, 29.954 s)` per video: crop start 0 s (`bench_policy: start`), length = 645 latent frames x 2048 / 44100 | `data_config.yaml:37`, `src/vid2vibe/inference/duration.py:23` |
| Cuts | TransNet V2 (`transnetv2-pytorch` 1.0.5, bundled weights), threshold 0.5, run on the full video, cut time = first frame of new shot / avg fps, then restricted to the window | `src/vid2vibe/data/extract.py` `CutDetector` |
| Onsets | `librosa.onset.onset_detect`, mono, 22.05 kHz (soxr VHQ), hop 512, no backtrack | `src/vid2vibe/evaluation/metrics.py:20-31` |
| Reference audio | `v2m_bench/audio/{id}.wav` decoded at 44.1 kHz stereo from the crop start, trimmed to the window, no loudness normalization | `src/vid2vibe/evaluation/audio.py` |
| tau | 0.100 s, symmetric | `src/vid2vibe/evaluation/sync_gain.py:29` |
| Circular shifts | 1000 shifts, s ~ U(2, L - 2) s, seed 0 | `sync_gain.py:30-34` |
| Minimum cuts | 5 cuts in the window; other windows are "not qualified" and excluded from aggregates | `sync_gain.py:32` |
| Statistics | paired bootstrap of mean difference, 10,000 resamples, seed 0, 95% percentile CI | `metrics.py` `paired_bootstrap` |

## Controls

1. **Ground truth (GT):** cuts of video i, onsets of its own reference music i.
2. **Shifted control:** cuts of video i circularly shifted by one offset s_i ~ U(2, L - 2) s
   (seed 1, drawn in benchmark-manifest order), onsets of music i. This is a fake pair with
   the same cut count and spacing as GT, so its expected Sync Gain is 0.
3. **Mismatched control:** cuts of video i, onsets of reference music pi(i), where pi is a
   fixed derangement of the qualified windows (seed 2: a random permutation, re-drawn until
   no fixed point). This is the "lower reference" pairing of real music with the wrong video.

Each control is scored with the same Sync Gain function and settings as GT.
Reported: number of qualified windows, mean/median/std of Sync Gain and raw hit rate per
condition, and paired-bootstrap CIs for GT minus each control.

## Not part of E1

FAD of ground truth against itself is not computed. ImageBind reference rows are computed
only if ImageBind installs and runs unmodified on this Mac; otherwise they are pending.

## Addendum A: ImageBind reference rows (frozen 2026-11-17, before any ImageBind score)

ImageBind installed in a separate environment (`~/vid2vibe_data/envs/imagebind_midway`), so
the project environment and its lock were not changed. Settings mirror the repository's
`ImageBindScorer` (`src/vid2vibe/evaluation/metrics.py:112-133`) and `evaluate.py:96-104`:

| Setting | Value |
|---|---|
| Code | ImageBind @ `53680b02d7e37b19b124fa37bae4b6c98c38f5be` (the team's Linux pin), `imagebind_huge` pretrained weights, pytorchvideo @ `6cdc929`, timm 1.0.31 (team pins), eva-decord for video decoding |
| Video input | `cut_video_window` re-encode of `[0, 29.954 s)` (silent, libx264 crf 18), then ImageBind `load_and_transform_video_data` defaults (5 clips x 2 s) |
| Audio input | reference window from `load_reference_window`, written with `write_wav` (44.1 kHz stereo float), then `load_and_transform_audio_data` defaults (3 clips x 2 s, 16 kHz) |
| Score | cosine similarity of the vision and audio embeddings |
| Device | CPU, fp32 |
| Windows | all 300 benchmark windows (no minimum-cut rule) |
| Mismatched reference | video i with reference music pi(i), pi a fixed derangement of all 300 windows in manifest order, seed 3 |

These are reference rows only (ground-truth upper reference, mismatched lower reference);
they are not the replication and are not comparable to published values without protocol
notes (published ImageBind uses each paper's own windowing).
