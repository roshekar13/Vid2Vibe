"""Local smoke check on SYNTHETIC data (plumbing only, not a research result).

    python -m vid2vibe.training.smoke                 # reduced DiT, CPU, all three variants
    python -m vid2vibe.training.smoke --full-size     # real 12 x 768 x 12 DiT (slower)

For each variant: build synthetic manifests and artifacts in a temporary data root,
train 2 steps, checkpoint, resume to step 3, reload ``best.pt``, and run a 2-step DDIM
sample. Decoding runs only if the Stable Audio Open VAE checkpoint is present.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Sequence

import torch

from ..common import contracts as C
from ..common.config import SharedBackendConfig, load_variant_config
from ..data.config import load_data_config
from .config import load_train_config, train_config_from_dict
from .synthetic import SYNTHETIC_TAG, tiny_train_config_dict, tiny_variant_config, write_synthetic_root
from .trainer import Trainer


def run(args) -> int:
    import os

    from ..inference.generate import generate_latents, load_trained_model

    root = Path(tempfile.mkdtemp(prefix="vid2vibe_smoke_"))
    previous = os.environ.get("VID2VIBE_DATA_ROOT")
    os.environ["VID2VIBE_DATA_ROOT"] = str(root)
    report = {"warning": SYNTHETIC_TAG, "data_root": str(root), "device": args.device, "variants": {}}
    try:
        write_synthetic_root(root, num_train=4, num_val=2)
        data_cfg = load_data_config()
        base = tiny_train_config_dict(load_train_config().to_dict(), steps=2)
        base["device"] = args.device
        for variant in C.Variant:
            started = time.time()
            model_cfg = load_variant_config(variant) if args.full_size else tiny_variant_config(variant)
            run_dir = root / "runs" / variant.value / "smoke"
            trainer = Trainer(model_config=model_cfg, train_config=train_config_from_dict(base), data_config=data_cfg,
                              run_dir=run_dir, log=False)
            first = trainer.train()
            resumed = Trainer(model_config=model_cfg, train_config=train_config_from_dict(base).replace(
                **{"budget.max_steps": 3}), data_config=data_cfg, run_dir=run_dir, resume=True, log=False)
            assert resumed.step == 2, f"resume restored step {resumed.step}"
            second = resumed.train()
            model, state = load_trained_model(run_dir / "checkpoints" / "best.pt", device=args.device)
            val = resumed.val_records[:1]
            (_, z, seconds), = generate_latents(model, val, data_cfg, steps=2, guidance=3.0, seed=0)
            report["variants"][variant.value] = {
                "params": model.parameter_counts()["total"], "steps_after_resume": second["step"],
                "train_loss_step2": first["last_train_loss"], "train_loss_step3": second["last_train_loss"],
                "best": second["best"], "sample_latent_shape": list(z.shape),
                "sample_finite": bool(torch.isfinite(z).all()), "seconds": round(time.time() - started, 1),
            }
        try:
            from ..common.vae_interface import FrozenStableAudioOpenVAE

            FrozenStableAudioOpenVAE.from_pretrained(SharedBackendConfig())
            report["decode"] = "VAE present: run the GPU smoke test for a real decode"
        except C.MissingArtifactError:
            report["decode"] = "BLOCKED: Stable Audio Open VAE checkpoint not on disk (gated, HTTP 403)"
    finally:
        if previous is None:
            os.environ.pop("VID2VIBE_DATA_ROOT", None)
        else:
            os.environ["VID2VIBE_DATA_ROOT"] = previous
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)
    print(json.dumps(report, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vid2vibe.training.smoke")
    parser.add_argument("--full-size", action="store_true", help="use the real 12 x 768 x 12 DiT")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--keep", action="store_true", help="keep the temporary synthetic data root")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
