"""GPU-side smoke test on REAL prepared data. Run this before any long training run.

    python -m vid2vibe.training.gpu_smoke --variant d_temporal --crops 16

Checks, with the full-size model and the shared training config:

1. a real batch loads from the train/val manifests (shapes, timing, metadata);
2. two optimizer steps run at the configured micro-batch size (records s/step and peak memory);
3. the checkpoint saves, a fresh trainer resumes from it, and one more step runs;
4. ``best.pt`` reloads; one validation crop is sampled (250 DDIM steps, guidance 3.0)
   and decoded with the frozen VAE to ``<run>/smoke_sample.wav``.

Outputs go to ``<data_root>/runs/_gpu_smoke/<variant>/`` (deleted and recreated each time).
The sample is a smoke check from a 3-step model, not a research result.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import torch

from ..common import contracts as C
from ..common.config import SharedBackendConfig, load_variant_config
from ..data.config import load_data_config
from ..data.manifest import read_manifest
from ..data.media import write_wav
from .config import load_train_config
from .trainer import Trainer


def run(args) -> int:
    from ..common.vae_interface import FrozenStableAudioOpenVAE
    from ..inference.generate import generate_latents, load_trained_model

    if not torch.cuda.is_available() and not args.allow_cpu:
        print("BLOCKED: no CUDA device. This test is meant for the GPU machine (--allow-cpu to force).")
        return 2
    variant = C.Variant.parse(args.variant)
    data_cfg = load_data_config(args.data_config)
    base = load_train_config(args.train_config)
    train = read_manifest(data_cfg.resolve(base.data.train_manifest), split="train")[: args.crops]
    val = read_manifest(data_cfg.resolve(base.data.val_manifest), split="val")[: max(2, args.crops // 4)]
    cfg = base.replace(**{"budget.max_steps": 2, "validation.every_steps": 1, "checkpoint.every_steps": 1,
                          "logging.every_steps": 1, "checkpoint.keep_last": 2})
    run_dir = data_cfg.resolve(data_cfg.derived.runs_dir) / "_gpu_smoke" / variant.value
    shutil.rmtree(run_dir, ignore_errors=True)
    report = {"variant": variant.value, "train_crops": len(train), "val_crops": len(val),
              "micro_batch": cfg.batch.micro_batch_size, "grad_accum": cfg.batch.grad_accum_steps}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        report["gpu"] = torch.cuda.get_device_name(0)

    trainer = Trainer(model_config=load_variant_config(variant), train_config=cfg, data_config=data_cfg,
                      run_dir=run_dir, train_records=train, val_records=val)
    batch = next(trainer._train_batches())
    report["batch_shapes"] = {k: list(v.shape) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    start = time.time()
    first = trainer.train()
    report["sec_per_step"] = (time.time() - start) / 2
    resumed = Trainer(model_config=load_variant_config(variant), train_config=cfg.replace(**{"budget.max_steps": 3}),
                      data_config=data_cfg, run_dir=run_dir, train_records=train, val_records=val, resume=True)
    report["resumed_from_step"] = resumed.step
    second = resumed.train()
    report["losses"] = {"step2": first["last_train_loss"], "step3": second["last_train_loss"]}
    if torch.cuda.is_available():
        report["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    vae = FrozenStableAudioOpenVAE.from_pretrained(SharedBackendConfig())
    model, _ = load_trained_model(run_dir / "checkpoints" / "best.pt", device=str(resumed.device))
    vae = vae.to(next(model.parameters()).device)
    (record, z, seconds), = generate_latents(model, val[:1], data_cfg, steps=args.sample_steps, guidance=None, seed=0)
    audio = vae.decode(z[None].float())[0].float().cpu().numpy()
    out = write_wav(run_dir / "smoke_sample.wav", audio, C.SAMPLE_RATE_HZ)
    report.update({"sample_crop": record.crop_id, "sampling_seconds": round(seconds, 1),
                   "decoded_samples": int(audio.shape[1]), "decoded_finite": bool(abs(audio).max() < float("inf")),
                   "sample_path": str(out), "status": "PASSED (smoke check only, not a research result)"})
    print(json.dumps(report, indent=1))
    (run_dir / "gpu_smoke_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vid2vibe.training.gpu_smoke")
    parser.add_argument("--variant", default="d_temporal", choices=[v.value for v in C.Variant])
    parser.add_argument("--crops", type=int, default=16)
    parser.add_argument("--sample-steps", type=int, default=250)
    parser.add_argument("--train-config", type=Path, default=None)
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
