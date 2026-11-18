# Vid2Vibe training runbook

Commands for `MODEL_TRAINING.md`, from local checks to GPU runs. Run them from `src/`.
Everything large (media, features, latents, checkpoints, outputs) lives under the data
root, `$VID2VIBE_DATA_ROOT` (default `~/vid2vibe_data`), never in Git or iCloud.

Status of each step and its blockers is in [TRAINING_PREP_REPORT.md](TRAINING_PREP_REPORT.md).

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

Metrics: Sync Gain (TransNet V2 cuts, librosa onsets, τ = 100 ms, 1000 seeded shifts,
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
