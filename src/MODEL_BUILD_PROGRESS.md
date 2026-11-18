# Model-building progress record

> Training-stage preparation (2026-11-17) is tracked separately in
> [TRAINING_PREP_REPORT.md](TRAINING_PREP_REPORT.md), with commands in
> [TRAINING_RUNBOOK.md](TRAINING_RUNBOOK.md).

Recovery log for the `MODEL_BUILDING.md` phase. If a session is interrupted,
inspect `git status` and this file before resuming; do not redo finished steps.
The full results are in `MODEL_BUILD_REPORT.md`.

## Environment (outside the repository)

- Env: `~/vid2vibe_data/envs/vid2vibe` (uv venv, CPython 3.10.22).
- Upstream clones (reference only, not vendored): `~/vid2vibe_data/third_party/`.
- Logs: `~/vid2vibe_data/logs/` (`env_setup.log`, `env_freeze.txt`, `pytest_*.log`).
- Run tests: `cd src && ~/vid2vibe_data/envs/vid2vibe/bin/python -m pytest -rs`.

## Phase status (2026-11-17)

| Phase | Status | Notes |
|---|---|---|
| A. Reconnaissance | done | Specs read; upstreams pinned; SAO weights gated (HTTP 403). |
| Env setup | done | stable-audio-tools@3241adb; scipy 1.14.1, numpy 1.26.4, pytorch_lightning 2.5.5 pins. |
| B. Shared contracts | done | `vid2vibe/common/*` |
| C. Variants | done | D-Global, D-Seq, D-Temporal |
| D. Backend integration | done, except VAE weights | DiT functional; VAE wrapper ready, weights blocked |
| E. Configs and READMEs | done | Shared backend blocks identical |
| F. Tests | done | 181 collected |
| G. Debug and validation | done | 178 passed, 0 failed, 3 skipped (blocked or deferred) |
| Report | done | `MODEL_BUILD_REPORT.md` |

## Problems and fixes

1. SciPy 1.15.3 wheel: `_spropack` dylib rejected by the macOS 27 loader
   (`__thread_bss` zero-fill section). Fixed by pinning `scipy==1.14.1`.
2. PyWavelets 1.4.1 (pinned upstream) compiled against NumPy 1.x; NumPy 2.2.6
   raised `numpy.dtype size changed`. Fixed by pinning `numpy==1.26.4`.
3. `stable_audio_tools.models.dit` imports `pytorch_lightning` via its LoRA
   module; installed `pytorch_lightning==2.5.5` (upstream `train` extra pin).
4. `DSeqModel(<d_global config>)` raised `AttributeError` before the variant check;
   added `check_config` before building any module.

## Remaining

- Blocker: `stabilityai/stable-audio-open-1.0` returns HTTP 403 (license not accepted
  or token scope). After access, download `vae_model.ckpt` and `vae_model_config.json`
  to `~/vid2vibe_data/checkpoints/pretrained/stable-audio-open-1.0` and run
  `VID2VIBE_RUN_BACKEND_SMOKE=1 python -m pytest tests/integration/test_backend_smoke.py`.
- Sampler/decoder smoke test needs a CUDA GPU.
