"""Training loop: one real step per variant, checkpoints, exact resume, and policy checks.

All data is synthetic. Mechanics tests use a reduced DiT; the per-variant step test
uses the real 12 x 768 x 12 model. Nothing here is a research result.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from vid2vibe.common import contracts as C
from vid2vibe.common.config import ConfigError, load_variant_config
from vid2vibe.data.config import load_data_config
from vid2vibe.data.manifest import read_manifest, write_manifest
from vid2vibe.training.checkpoint import latest_checkpoint, load_checkpoint
from vid2vibe.training.components import EMA, ResumableSampler, inverse_lr_multiplier
from vid2vibe.training.config import load_train_config, train_config_from_dict
from vid2vibe.training.synthetic import tiny_train_config_dict, tiny_variant_config, write_synthetic_root
from vid2vibe.training.trainer import Trainer


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("VID2VIBE_DATA_ROOT", str(tmp_path))
    write_synthetic_root(tmp_path, num_train=6, num_val=2)
    return tmp_path


def tcfg(steps=2, **overrides):
    data = tiny_train_config_dict(load_train_config().to_dict(), steps=steps)
    cfg = train_config_from_dict(data)
    return cfg.replace(**overrides) if overrides else cfg


def trainer(root, variant="d_seq", cfg=None, run="run", resume=False, model_cfg=None):
    return Trainer(model_config=model_cfg or tiny_variant_config(C.Variant.parse(variant)), train_config=cfg or tcfg(),
                   data_config=load_data_config(), run_dir=root / "runs" / run, resume=resume, log=False)


def test_shared_train_config_is_strict_and_loads():
    cfg = load_train_config()
    assert cfg.optimizer.lr == 1e-4 and tuple(cfg.optimizer.betas) == (0.9, 0.999)
    assert cfg.optimizer.weight_decay == 1e-3 and cfg.batch.effective_batch_size == 32
    assert cfg.ema.enabled and cfg.checkpoint.select_metric == "val/loss_ema"
    bad = cfg.to_dict()
    bad["optimizer"]["momentum"] = 0.9
    with pytest.raises(ConfigError, match="unknown keys"):
        train_config_from_dict(bad)
    with pytest.raises(ConfigError, match="precision"):
        cfg.replace(precision="fp16")


@pytest.mark.parametrize("variant", list(C.Variant))
def test_one_full_size_optimizer_step_per_variant(root, variant):
    """Real 12 x 768 x 12 model, real optimizer/scheduler/EMA, synthetic batch of 2."""
    t = trainer(root, variant.value, model_cfg=load_variant_config(variant), run=f"full_{variant.value}",
                cfg=tcfg(**{"batch.grad_accum_steps": 1}))
    before = {k: v.clone() for k, v in t.model.named_parameters()}
    loss, grad_norm = t.optimizer_step(t._train_batches())
    assert math.isfinite(loss) and loss > 0 and grad_norm is not None and math.isfinite(grad_norm)
    assert t.step == 1
    changed = [k for k, v in t.model.named_parameters() if not torch.equal(v, before[k])]
    assert any(k.startswith("denoiser.") for k in changed)
    assert t.ema.num_updates == 1


def test_checkpoints_best_and_retention(root):
    t = trainer(root, cfg=tcfg(steps=3))
    summary = t.train()
    ckpt_dir = root / "runs/run/checkpoints"
    assert sorted(p.name for p in ckpt_dir.glob("step_*.pt")) == ["step_0000002.pt", "step_0000003.pt"]
    assert latest_checkpoint(root / "runs/run").name == "step_0000003.pt"
    best = load_checkpoint(ckpt_dir / "best.pt")
    assert best["variant"] == "d_seq" and best["metric"] == "val/loss_ema" and best["step"] == summary["best"]["step"]
    lines = [json.loads(l) for l in (root / "runs/run/metrics.jsonl").read_text().splitlines()]
    assert {l["step"] for l in lines} == {1, 2, 3} and any("val/loss_ema" in l for l in lines)
    run_json = json.loads((root / "runs/run/run.json").read_text())
    assert run_json["effective_batch_size"] == 4 and run_json["manifest_hashes"]["train"]


def test_resume_matches_uninterrupted_run_exactly(root):
    cfg = tcfg(steps=4, **{"scheduler.type": "constant", "optimizer.lr": 1e-3})
    straight = trainer(root, cfg=cfg, run="straight")
    straight.train()
    part = trainer(root, cfg=cfg.replace(**{"budget.max_steps": 2}), run="split")
    part.train()
    resumed = trainer(root, cfg=cfg, run="split", resume=True)
    assert resumed.step == 2
    resumed.train()
    for (k, a), (_, b) in zip(straight.model.state_dict().items(), resumed.model.state_dict().items()):
        assert torch.equal(a, b), k
    for (k, a), (_, b) in zip(straight.ema.model.state_dict().items(), resumed.ema.model.state_dict().items()):
        assert torch.equal(a, b), k
    assert straight.optimizer.state_dict()["state"][0]["step"] == resumed.optimizer.state_dict()["state"][0]["step"]
    assert straight.scheduler.last_epoch == resumed.scheduler.last_epoch == 4


def test_resume_refuses_incompatible_changes(root):
    trainer(root, cfg=tcfg(steps=1)).train()
    with pytest.raises(ConfigError, match="already has checkpoints"):
        trainer(root, cfg=tcfg(steps=1))
    with pytest.raises(ConfigError, match=r"optimizer.lr"):
        trainer(root, cfg=tcfg(steps=2, **{"optimizer.lr": 5e-4}), resume=True)
    with pytest.raises(ConfigError, match="d_seq checkpoint"):
        trainer(root, variant="d_global", cfg=tcfg(steps=2), resume=True)
    trainer(root, cfg=tcfg(steps=2, **{"batch.num_workers": 0}), resume=True)  # mutable field is fine
    cfg = load_data_config()
    records = read_manifest(cfg.manifests_dir() / "train.jsonl")
    write_manifest(records[:-1], cfg.manifests_dir() / "train.jsonl")
    with pytest.raises(ConfigError, match="manifests changed"):
        trainer(root, cfg=tcfg(steps=3), resume=True)
    with pytest.raises(C.MissingArtifactError):
        trainer(root, cfg=tcfg(steps=3), run="never_started", resume=True)


def test_benchmark_video_in_training_manifest_is_refused(root):
    cfg = load_data_config()
    bench = cfg.resolve(cfg.sources.bench_ids)
    first_train = read_manifest(cfg.manifests_dir() / "train.jsonl")[0].video_id
    bench.write_text(bench.read_text() + first_train + "\n")
    with pytest.raises(C.ContractError, match="train and bench"):
        trainer(root)


def test_scratch_init_is_identical_across_variants(root):
    models = {v: trainer(root, v.value, run=f"init_{v.value}").model for v in C.Variant}
    seq, temporal, glob = models[C.Variant.D_SEQ], models[C.Variant.D_TEMPORAL], models[C.Variant.D_GLOBAL]
    for k, v in seq.state_dict().items():
        assert torch.equal(v, temporal.state_dict()[k]), k
    for k, v in seq.denoiser.state_dict().items():
        assert torch.equal(v, glob.denoiser.state_dict()[k]), k
    assert temporal.temporal_branch.projection_is_zero


def test_d_temporal_can_start_from_a_d_seq_checkpoint(root):
    seq = trainer(root, "d_seq", cfg=tcfg(steps=2, **{"scheduler.type": "constant", "optimizer.lr": 1e-3}),
                  run="seq_src")
    seq.train()
    init_cfg = tcfg(steps=1, **{"init.policy": "from_checkpoint",
                                "init.checkpoint": str(root / "runs/seq_src/checkpoints/best.pt")})
    temporal = trainer(root, "d_temporal", cfg=init_cfg, run="temporal_from_seq")
    best = load_checkpoint(root / "runs/seq_src/checkpoints/best.pt")["weights"]
    for k, v in best.items():
        assert torch.equal(temporal.model.state_dict()[k], v), k
    with pytest.raises(ConfigError, match="incompatible"):
        trainer(root, "d_global", cfg=init_cfg, run="global_from_seq")


def test_conditioning_paths_learn(root):
    """With a visible learning rate, zero-initialized cross-attention and temporal outputs move."""
    cfg = tcfg(steps=5, **{"scheduler.type": "constant", "optimizer.lr": 1e-3})
    t = trainer(root, "d_temporal", cfg=cfg, run="learn")
    t.train()
    blocks = t.model.denoiser.backbone.transformer.layers
    assert all(block.cross_attn.to_out.weight.abs().sum() > 0 for block in blocks)
    assert not t.model.temporal_branch.projection_is_zero


def test_validation_is_deterministic(root):
    t = trainer(root)
    assert t.validate() == t.validate()


def test_schedule_ema_and_sampler_math():
    assert inverse_lr_multiplier(0, inv_gamma=1e6, power=0.5, warmup=0.99) == pytest.approx(0.01)
    assert inverse_lr_multiplier(99, inv_gamma=1e6, power=0.5, warmup=0.99) == pytest.approx(1 - 0.99**100, rel=1e-4)
    assert inverse_lr_multiplier(10**6 - 1, inv_gamma=1e6, power=0.5, warmup=0.0) == pytest.approx(2**-0.5, rel=1e-5)
    model = torch.nn.Linear(2, 2)
    ema = EMA(model, beta=0.9999, power=0.75)
    assert ema.decay() == 0.0
    ema.num_updates = 10**9
    assert ema.decay() == 0.9999
    it = iter(ResumableSampler(5, seed=3))  # infinite stream: consume explicitly
    stream = [next(it) for _ in range(12)]
    assert sorted(stream[:5]) == list(range(5)) and sorted(stream[5:10]) == list(range(5))
    it2 = iter(ResumableSampler(5, seed=3, start=7))
    assert [next(it2) for _ in range(5)] == stream[7:12]
