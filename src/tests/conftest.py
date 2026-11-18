"""Shared fixtures. Models are built once per session from the real variant configs
(12-layer, 768-dim, 12-head DiT) and run on CPU with synthetic tensors only."""

from __future__ import annotations

import os

import pytest
import torch

from vid2vibe import build_model
from vid2vibe.common import contracts as C
from vid2vibe.common.config import load_all_variant_configs

from . import _helpers as H


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)
    yield


@pytest.fixture(scope="session")
def configs():
    return load_all_variant_configs()


@pytest.fixture(scope="session")
def d_global_model(configs):
    return build_model(configs[C.Variant.D_GLOBAL]).eval()


@pytest.fixture(scope="session")
def d_seq_model(configs):
    return build_model(configs[C.Variant.D_SEQ]).eval()


@pytest.fixture(scope="session")
def d_temporal_model(configs):
    return build_model(configs[C.Variant.D_TEMPORAL]).eval()


@pytest.fixture(scope="session")
def active_d_global(configs):
    """D-Global with all zero-initialized DiT/conditioner weights perturbed."""
    torch.manual_seed(10)
    return H.perturb_zero_initialized_(build_model(configs[C.Variant.D_GLOBAL]), seed=11).eval()


@pytest.fixture(scope="session")
def active_pair(configs):
    """(D-Seq, D-Temporal) sharing identical, perturbed weights; the temporal projection stays zero."""
    torch.manual_seed(20)
    d_seq = H.perturb_zero_initialized_(build_model(configs[C.Variant.D_SEQ]), seed=21).eval()
    d_temporal = build_model(configs[C.Variant.D_TEMPORAL]).eval()
    result = d_temporal.load_state_dict(d_seq.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert all(k.startswith("temporal_branch.") for k in result.missing_keys)
    return d_seq, d_temporal


def backend_smoke_enabled() -> bool:
    return os.environ.get("VID2VIBE_RUN_BACKEND_SMOKE") == "1"
