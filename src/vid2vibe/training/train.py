"""Training entry point for D-Global, D-Seq, and D-Temporal.

    python -m vid2vibe.training.train --variant d_seq --run-name d_seq_s42
    python -m vid2vibe.training.train --variant d_seq --run-name d_seq_s42 --resume
    python -m vid2vibe.training.train --variant d_temporal --run-name d_temporal_s42 --max-steps 200

Runs are written to ``<data_root>/runs/<variant>/<run_name>/`` (outside Git).
All variants read the same ``train_config.yaml`` so the comparison stays controlled.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..common.config import load_variant_config
from ..common.contracts import Variant
from ..data.config import load_data_config
from .config import load_train_config
from .trainer import Trainer


def run_dir_for(data_cfg, variant: Variant, run_name: str) -> Path:
    return data_cfg.resolve(data_cfg.derived.runs_dir) / variant.value / run_name


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vid2vibe.training.train")
    parser.add_argument("--variant", required=True, choices=[v.value for v in Variant])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--train-config", type=Path, default=None)
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None, help="override budget.max_steps (resume-safe)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args(argv)

    variant = Variant.parse(args.variant)
    train_cfg = load_train_config(args.train_config)
    overrides = {}
    if args.max_steps is not None:
        overrides["budget.max_steps"] = args.max_steps
    if args.num_workers is not None:
        overrides["batch.num_workers"] = args.num_workers
    if args.device is not None:
        overrides["device"] = args.device
    if overrides:
        train_cfg = train_cfg.replace(**overrides)
    data_cfg = load_data_config(args.data_config)
    run_dir = run_dir_for(data_cfg, variant, args.run_name)
    print(f"run dir: {run_dir}")
    trainer = Trainer(model_config=load_variant_config(variant), train_config=train_cfg, data_config=data_cfg,
                      run_dir=run_dir, resume=args.resume)
    summary = trainer.train()
    print(f"finished at step {summary['step']}; best {summary['best']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
