"""Training loop for all three variants (MODEL_TRAINING.md §6, §20, §21).

One optimizer step::

    for each of grad_accum_steps micro-batches (B crops):
        t ~ U(0, 1), eps ~ N(0, I), keep ~ Bernoulli(1 - 0.1)    # per-step seeded generators
        z_t = alpha_t z_0 + sigma_t eps ; target = alpha_t eps - sigma_t z_0
        loss = MSE(model(z_t, t, inputs, keep=keep), target) / grad_accum_steps
    clip grads, AdamW step, InverseLR step, EMA update

Determinism and resume: the data order (``ResumableSampler``) and the per-step
randomness depend only on ``(seed, step)``, so a run resumed from a checkpoint
continues exactly as an uninterrupted run would (verified on CPU in the tests).
Resuming refuses a different variant, model config, training config (other than
the fields in ``RESUME_MUTABLE``), or manifest.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from .. import __version__, build_model
from ..common import contracts as C
from ..common.config import ConfigError, VariantConfig, config_to_dict
from ..common.upstream import STABLE_AUDIO_TOOLS
from ..data.config import DataConfig
from ..data.dataset import ManifestDataset, collate, conditioning_batch
from ..data.manifest import ManifestRecord, check_split_integrity, manifest_hash, read_manifest
from ..data.media import read_id_list
from .checkpoint import (
    latest_checkpoint,
    load_checkpoint,
    save_best_weights,
    save_training_checkpoint,
    weights_from_checkpoint,
)
from .components import EMA, ResumableSampler, build_optimizer, build_scheduler
from .config import RESUME_MUTABLE, TrainConfig, changed_keys

TEMPORAL_PREFIX = "temporal_branch."


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class Trainer:
    def __init__(
        self,
        *,
        model_config: VariantConfig,
        train_config: TrainConfig,
        data_config: DataConfig,
        run_dir: Path,
        train_records: Optional[Sequence[ManifestRecord]] = None,
        val_records: Optional[Sequence[ManifestRecord]] = None,
        device: Optional[str] = None,
        resume: bool = False,
        environ: Optional[Mapping[str, str]] = None,
        log: bool = True,
    ) -> None:
        model_config.validate()
        train_config.validate()
        self.variant = model_config.variant
        self.model_config, self.cfg, self.data_cfg = model_config, train_config, data_config
        self.run_dir = Path(run_dir)
        self.environ = environ
        self.print = print if log else (lambda *a, **k: None)
        self.device = resolve_device(device or train_config.device)

        self.train_records = list(train_records) if train_records is not None else read_manifest(
            data_config.resolve(train_config.data.train_manifest, environ), split="train")
        self.val_records = list(val_records) if val_records is not None else read_manifest(
            data_config.resolve(train_config.data.val_manifest, environ), split="val")
        bench_list = data_config.resolve(data_config.sources.bench_ids, environ)
        self.bench_ids = read_id_list(bench_list)[0] if bench_list.is_file() else []
        if not self.bench_ids:
            self.print(f"WARNING: benchmark ID list {bench_list} not found; benchmark exclusion not re-checked")
        check_split_integrity(train=self.train_records, val=self.val_records, bench_ids=self.bench_ids)
        self.manifest_hashes = {"train": manifest_hash(self.train_records), "val": manifest_hash(self.val_records)}

        feature_dim = model_config.conditioning.clip_feature_dim
        self.train_set = ManifestDataset(self.train_records, self.variant, data_config, feature_dim=feature_dim,
                                         environ=environ)
        self.val_set = ManifestDataset(self.val_records, self.variant, data_config, feature_dim=feature_dim,
                                       environ=environ)

        # Initialization: identical seed for every variant, so shared modules start identical.
        torch.manual_seed(train_config.seed)
        self.model = build_model(model_config).to(self.device)
        if train_config.init.policy == "from_checkpoint" and not resume:
            self._init_from_checkpoint(Path(train_config.init.checkpoint), train_config.init.weights)
        self.optimizer = build_optimizer(self.model, train_config)
        self.scheduler = build_scheduler(self.optimizer, train_config)
        self.ema = (EMA(self.model, beta=train_config.ema.beta, power=train_config.ema.power,
                        update_after_step=train_config.ema.update_after_step)
                    if train_config.ema.enabled else None)
        self.step = 0
        self.best: Dict[str, Any] = {"metric": train_config.checkpoint.select_metric, "value": None, "step": None}

        if resume:
            path = latest_checkpoint(self.run_dir)
            if path is None:
                raise C.MissingArtifactError(f"--resume given but {self.run_dir}/checkpoints has no latest.json")
            self._restore(load_checkpoint(path, map_location="cpu"), path)
        elif latest_checkpoint(self.run_dir) is not None:
            raise ConfigError(f"{self.run_dir} already has checkpoints; pass resume=True or use a new run directory")
        self._write_run_json()

    # ---- setup ------------------------------------------------------------------------

    def _init_from_checkpoint(self, path: Path, which: str) -> None:
        state = load_checkpoint(path)
        source = C.Variant.parse(state["variant"])
        allowed = {self.variant} | ({C.Variant.D_SEQ} if self.variant is C.Variant.D_TEMPORAL else set())
        if source not in allowed:
            # Key sets can coincide across variants (D-Global and D-Seq), so check the variant itself.
            raise ConfigError(f"init checkpoint {path} is incompatible: a {source.value} checkpoint cannot "
                              f"initialize {self.variant.value}")
        weights = weights_from_checkpoint(state, which)
        result = self.model.load_state_dict(weights, strict=False)
        allowed_missing = TEMPORAL_PREFIX if self.variant is C.Variant.D_TEMPORAL else None
        bad_missing = [k for k in result.missing_keys if not (allowed_missing and k.startswith(allowed_missing))]
        if bad_missing or result.unexpected_keys:
            raise ConfigError(f"init checkpoint {path} is incompatible: missing {bad_missing[:5]}, "
                              f"unexpected {result.unexpected_keys[:5]}")
        self.init_source = {"path": str(path), "weights": which, "step": state.get("step")}

    def _restore(self, state: Dict[str, Any], path: Path) -> None:
        if state.get("variant") != self.variant.value:
            raise ConfigError(f"{path} is a {state.get('variant')} checkpoint, not {self.variant.value}")
        if state["model_config"] != config_to_dict(self.model_config):
            raise ConfigError(f"{path}: model config differs from the run's config; refusing to resume")
        changed = changed_keys(state["train_config"], self.cfg.to_dict()) - RESUME_MUTABLE
        if changed:
            raise ConfigError(f"{path}: training config changed in {sorted(changed)}; refusing to resume")
        if state["manifest_hashes"] != self.manifest_hashes:
            raise ConfigError(f"{path}: train/val manifests changed since this run started; refusing to resume")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
            self.ema.to(self.device)
        self.step = int(state["step"])
        self.best = dict(state["best"])
        self.print(f"resumed {self.variant.value} from {path} at step {self.step}")

    def _write_run_json(self) -> None:
        path = self.run_dir / "run.json"
        if path.exists():
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        info = {
            "variant": self.variant.value, "created_utc": _now(), "vid2vibe_version": __version__,
            "train_config": self.cfg.to_dict(), "train_config_sha256": self.cfg.sha256(),
            "model_config": config_to_dict(self.model_config), "manifest_hashes": self.manifest_hashes,
            "train_crops": len(self.train_records), "val_crops": len(self.val_records),
            "effective_batch_size": self.cfg.batch.effective_batch_size, "device": str(self.device),
            "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "platform": platform.platform(), "stable_audio_tools_commit": STABLE_AUDIO_TOOLS.commit,
            "parameters": self.model.parameter_counts(), "init": getattr(self, "init_source", "scratch"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        path.write_text(json.dumps(info, indent=1, sort_keys=True), encoding="utf-8")

    # ---- data ---------------------------------------------------------------------------

    def _train_batches(self) -> Iterator[Dict[str, Any]]:
        b = self.cfg.batch
        sampler = ResumableSampler(len(self.train_set), seed=self.cfg.seed,
                                   start=self.step * b.effective_batch_size)
        loader = DataLoader(self.train_set, batch_size=b.micro_batch_size, sampler=sampler, collate_fn=collate,
                            num_workers=b.num_workers, persistent_workers=b.num_workers > 0,
                            pin_memory=self.device.type == "cuda")
        return iter(loader)

    def _inputs(self, batch: Mapping[str, Any]):
        cond = {k: v.to(self.device, non_blocking=True) for k, v in conditioning_batch(batch).items()}
        return self.model.conditioner.inputs_from_batch(cond)

    def _autocast(self):
        if self.cfg.precision == "bf16" and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ---- losses -------------------------------------------------------------------------

    def _loss(self, model, batch, generator: torch.Generator, *, keep_all: bool = False) -> torch.Tensor:
        z0 = batch["audio_latent"].to(self.device, non_blocking=True)
        n = z0.shape[0]
        t = torch.rand(n, generator=generator).to(self.device)
        eps = torch.randn(z0.shape, generator=generator).to(self.device)
        drop = self.model.cfg_dropout_prob if not keep_all else 0.0
        keep = (torch.rand(n, generator=generator) >= drop).to(self.device)
        objective = self.model.objective
        z_t = objective.add_noise(z0, eps, t)
        target = objective.target(z0, eps, t)
        with self._autocast():
            v = model(z_t, t, self._inputs(batch), keep=keep)
        return objective.loss(v.float(), target)

    def _step_generator(self, step: int, micro: int) -> torch.Generator:
        return torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + step * 997 + micro)

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Mean v-loss on the validation manifest with fixed (t, noise) per crop; no CFG dropout."""
        v = self.cfg.validation
        loader = DataLoader(self.val_set, batch_size=v.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
        models = {"val/loss": self.model}
        if self.ema is not None:
            models["val/loss_ema"] = self.ema.model
        results = {}
        for name, model in models.items():
            was_training = model.training
            model.eval()
            total, count = 0.0, 0
            for index, batch in enumerate(loader):
                if v.max_batches and index >= v.max_batches:
                    break
                g = torch.Generator().manual_seed(v.seed * 7919 + index)
                n = batch["audio_latent"].shape[0]
                total += float(self._loss(model, batch, g, keep_all=True)) * n
                count += n
            model.train(was_training)
            results[name] = total / max(count, 1)
        return results

    # ---- main loop ----------------------------------------------------------------------

    def _log(self, record: Dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": _now(), **record}) + "\n")

    def state(self) -> Dict[str, Any]:
        return {
            "variant": self.variant.value, "step": self.step, "model": self.model.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "train_config": self.cfg.to_dict(), "model_config": config_to_dict(self.model_config),
            "manifest_hashes": self.manifest_hashes, "best": self.best, "torch_rng": torch.get_rng_state(),
            "vid2vibe_version": __version__, "saved_utc": _now(),
        }

    def save(self) -> Path:
        return save_training_checkpoint(self.run_dir, self.state(), keep_last=self.cfg.checkpoint.keep_last)

    def _maybe_update_best(self, metrics: Mapping[str, float]) -> bool:
        key = self.cfg.checkpoint.select_metric
        value = metrics[key]
        if self.best["value"] is not None and value >= self.best["value"]:
            return False
        self.best = {"metric": key, "value": value, "step": self.step}
        weights_model = self.ema.model if key == "val/loss_ema" else self.model
        save_best_weights(self.run_dir, variant=self.variant, weights=weights_model.state_dict(), step=self.step,
                          metric=key, value=value, model_config=config_to_dict(self.model_config),
                          extra={"manifest_hashes": self.manifest_hashes, "train_config_sha256": self.cfg.sha256()})
        return True

    def optimizer_step(self, batches: Iterator[Dict[str, Any]]) -> tuple:
        """One optimizer step over ``grad_accum_steps`` micro-batches; returns ``(loss, grad_norm)``."""
        accum = self.cfg.batch.grad_accum_steps
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(accum):
            loss = self._loss(self.model, next(batches), self._step_generator(self.step, micro)) / accum
            loss.backward()
            step_loss += float(loss.detach())
        if not math.isfinite(step_loss):
            raise FloatingPointError(f"non-finite training loss at step {self.step}: {step_loss}")
        grad_norm = None
        if self.cfg.grad_clip_norm > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm))
        self.optimizer.step()
        self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.model, self.step)
        self.step += 1
        return step_loss, grad_norm

    def train(self, max_steps: Optional[int] = None) -> Dict[str, Any]:
        target = int(max_steps if max_steps is not None else self.cfg.budget.max_steps)
        if self.step >= target:
            self.print(f"already at step {self.step} >= {target}")
            return {"step": self.step, "best": self.best}
        self.model.train()
        batches = self._train_batches()
        last_time, last_loss = time.time(), math.nan
        while self.step < target:
            step_loss, grad_norm = self.optimizer_step(batches)
            last_loss = step_loss
            if self.step % self.cfg.logging.every_steps == 0 or self.step == target:
                elapsed = time.time() - last_time
                last_time = time.time()
                record = {"step": self.step, "train/loss": step_loss, "lr": self.scheduler.get_last_lr()[0],
                          "grad_norm": grad_norm, "sec_per_step": elapsed / self.cfg.logging.every_steps}
                self._log(record)
                self.print(json.dumps(record))
            if self.step % self.cfg.validation.every_steps == 0 or self.step == target:
                metrics = self.validate()
                improved = self._maybe_update_best(metrics)
                self._log({"step": self.step, **metrics, "best_step": self.best["step"]})
                self.print(json.dumps({"step": self.step, **metrics, "improved": improved}))
            if self.step % self.cfg.checkpoint.every_steps == 0 or self.step == target:
                self.save()
        return {"step": self.step, "last_train_loss": last_loss, "best": self.best}
