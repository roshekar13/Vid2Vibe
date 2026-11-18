"""Generate audio from a trained checkpoint (MODEL_TRAINING.md §6, Phase E evaluation inputs).

    python -m vid2vibe.inference.generate --checkpoint <run>/checkpoints/best.pt \
        --split bench --out-dir <data_root>/outputs/d_temporal_s42/bench

For each crop: conditioning from precomputed features -> 250-step DDIM with guidance
3.0 (defaults from the shared config) -> 645 latent frames -> frozen VAE -> 44.1 kHz
stereo. Written per crop:

* ``{crop_id}.wav``: the decoded latent grid (1,320,960 samples, 29.954 s), used for evaluation;
* ``padded/{crop_id}.wav`` with ``--pad-to-crop``: the same audio faded and padded to the full crop.

``generation.jsonl`` records checkpoint, step, seed, sampler settings, and timing for
every output. Noise is seeded per crop (``seed`` + crop index), so outputs are reproducible.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import torch

from .. import build_model
from ..common import contracts as C
from ..common.config import SharedBackendConfig
from ..data.config import DataConfig, load_data_config
from ..data.dataset import ManifestDataset, collate, conditioning_batch
from ..data.manifest import ManifestRecord, read_manifest
from ..data.media import write_wav
from ..training.checkpoint import load_checkpoint, variant_config_from_checkpoint, weights_from_checkpoint
from ..training.trainer import resolve_device
from .duration import fit_to_duration, requested_samples


def load_trained_model(checkpoint: Path, *, weights: str = "ema", device: str = "auto"):
    state = load_checkpoint(checkpoint)
    config = variant_config_from_checkpoint(state)
    model = build_model(config)
    model.load_state_dict(weights_from_checkpoint(state, weights), strict=True)
    model.eval().requires_grad_(False)
    return model.to(resolve_device(device)), state


def crop_noise(seed: int, index: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed) * 100_003 + int(index))
    return torch.randn(1, C.LATENT_CHANNELS, C.LATENT_FRAMES, generator=g).to(device)


@torch.no_grad()
def generate_latents(model, records: Sequence[ManifestRecord], data_cfg: DataConfig, *, steps: Optional[int],
                     guidance: Optional[float], seed: int, start_index: int = 0) -> Iterable[tuple]:
    """Yield ``(record, latent [64, 645], seconds)`` for each record."""
    device = next(model.parameters()).device
    dataset = ManifestDataset(records, model.variant, data_cfg,
                              feature_dim=model.config.conditioning.clip_feature_dim, with_latents=False)
    for offset, record in enumerate(records):
        batch = collate([dataset.load_item(record)])
        cond = {k: v.to(device) for k, v in conditioning_batch(batch).items()}
        inputs = model.conditioner.inputs_from_batch(cond)
        begin = time.time()
        z = model.sample_latents(inputs, crop_noise(seed, start_index + offset, device), steps=steps,
                                 guidance_scale=guidance)
        yield record, z[0], time.time() - begin


def run(args) -> int:
    from ..common.vae_interface import FrozenStableAudioOpenVAE

    data_cfg = load_data_config(args.data_config)
    model, state = load_trained_model(args.checkpoint, weights=args.weights, device=args.device)
    records = read_manifest(data_cfg.manifests_dir() / f"{args.split}.jsonl", split=args.split)
    if args.limit:
        records = records[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    try:
        vae = FrozenStableAudioOpenVAE.from_pretrained(SharedBackendConfig()).to(device)
    except C.MissingArtifactError as exc:
        print(f"BLOCKED: cannot decode without the Stable Audio Open VAE.\n{exc}")
        return 2
    sampling = model.config.backend.sampling
    steps = args.steps or sampling.steps
    guidance = args.guidance if args.guidance is not None else sampling.guidance_scale
    log_path = out_dir / "generation.jsonl"
    todo = [r for r in records if args.overwrite or not (out_dir / f"{r.crop_id}.wav").exists()]
    print(f"{len(todo)} of {len(records)} crops to generate ({model.variant.value}, step {state.get('step')}, "
          f"{steps} DDIM steps, guidance {guidance})")
    indices = {r.crop_id: i for i, r in enumerate(records)}
    for record in todo:
        (_, z, seconds), = generate_latents(model, [record], data_cfg, steps=steps, guidance=guidance,
                                            seed=args.seed, start_index=indices[record.crop_id])
        audio = vae.decode(z[None].float())[0].float().cpu().numpy()
        write_wav(out_dir / f"{record.crop_id}.wav", audio, C.SAMPLE_RATE_HZ)
        if args.pad_to_crop:
            padded = fit_to_duration(audio, requested_samples(record.crop_duration_s))
            write_wav(out_dir / "padded" / f"{record.crop_id}.wav", padded, C.SAMPLE_RATE_HZ)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "crop_id": record.crop_id, "video_id": record.video_id, "crop_start_s": record.crop_start_s,
                "checkpoint": str(args.checkpoint), "checkpoint_step": state.get("step"), "variant": model.variant.value,
                "weights": args.weights, "steps": steps, "guidance": guidance, "seed": args.seed,
                "noise_index": indices[record.crop_id], "samples": int(audio.shape[1]),
                "sample_rate": C.SAMPLE_RATE_HZ, "sampling_seconds": seconds,
                "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            }) + "\n")
    print(f"wrote {len(todo)} files to {out_dir}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vid2vibe.inference.generate")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt or step_*.pt")
    parser.add_argument("--split", default="bench", choices=("bench", "val"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--weights", default="ema", choices=("ema", "model"))
    parser.add_argument("--steps", type=int, default=None, help="default: config (250)")
    parser.add_argument("--guidance", type=float, default=None, help="default: config (3.0)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pad-to-crop", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
