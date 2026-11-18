"""The installed backend is the pinned stable-audio-tools commit; no CUDA-only runtime is used."""

from __future__ import annotations

import sys

import torch

from vid2vibe.common import upstream


def test_backend_imports():
    assert upstream.backend_available()
    for module in upstream.REQUIRED_MODULES:
        assert upstream.import_backend(module).__name__ == module


def test_installed_backend_is_the_pinned_commit():
    assert upstream.installed_backend_version() == "0.0.20"
    assert upstream.installed_backend_commit() == upstream.STABLE_AUDIO_TOOLS.commit


def test_import_failure_is_explicit():
    import pytest

    with pytest.raises(upstream.BackendUnavailableError, match="pinned backend"):
        upstream.import_backend("stable_audio_tools.models.does_not_exist")


def test_no_cuda_only_runtime_components(d_seq_model):
    assert "flash_attn" not in sys.modules
    assert all(not p.is_cuda for p in d_seq_model.parameters())
    assert torch.__version__.startswith("2.7.1")


def test_diff_v2m_is_reference_only():
    assert "reference only" in upstream.DIFF_V2M.usage.lower()
    assert "no license" in upstream.DIFF_V2M.license.lower()
    import importlib.util

    assert importlib.util.find_spec("diff_v2m") is None
