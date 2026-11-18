"""Provenance of external code and artifacts, plus guarded backend imports.

Vid2Vibe does not vendor or copy upstream source. stable-audio-tools is an
external pip dependency pinned to an exact commit; Diff-V2M is a reference only
because its repository has no license file.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass
from types import ModuleType
from typing import Dict, Tuple

from .contracts import BackendUnavailableError


@dataclass(frozen=True)
class UpstreamRef:
    name: str
    url: str
    commit: str
    commit_date: str
    license: str
    usage: str


STABLE_AUDIO_TOOLS = UpstreamRef(
    name="stable-audio-tools",
    url="https://github.com/Stability-AI/stable-audio-tools",
    commit="3241adba4fc2a85cf5b29d9eb68d42f40a28e820",
    commit_date="2026-05-26",
    license="MIT (third-party components under LICENSES/)",
    usage="External pip dependency at the pinned commit: DiffusionTransformer, Oobleck VAE, v-DDIM sampler.",
)

DIFF_V2M = UpstreamRef(
    name="Diff-V2M",
    url="https://github.com/Tayjsl97/Diff-V2M",
    commit="5aa9feef9585515ddc8ec82735a0cf79d28b661b",
    commit_date="2026-08-24",
    license="No license file (all rights reserved by default)",
    usage="Reference only (design and hyperparameters); no code copied or redistributed.",
)


@dataclass(frozen=True)
class ArtifactRef:
    repo_id: str
    files: Tuple[Tuple[str, str], ...]  # (filename, approximate size)
    license: str
    access: str


STABLE_AUDIO_OPEN_VAE = ArtifactRef(
    repo_id="stabilityai/stable-audio-open-1.0",
    files=(("vae_model_config.json", "<1 MB"), ("vae_model.ckpt", "624.5 MB")),
    license="Stability AI Community License (license id 'stable-audio-community')",
    access="Gated on Hugging Face: accept the license on the model page, then use a token with read access.",
)

#: Upstream modules Vid2Vibe imports.
REQUIRED_MODULES: Tuple[str, ...] = (
    "stable_audio_tools.models.dit",
    "stable_audio_tools.models.factory",
    "stable_audio_tools.models.autoencoders",
    "stable_audio_tools.inference.sampling",
)

_INSTALL_HINT = (
    "Install the pinned backend into the project environment, for example:\n"
    "  uv pip install -r src/requirements-lock.txt\n"
    "or\n"
    f"  uv pip install 'stable-audio-tools @ git+{STABLE_AUDIO_TOOLS.url}@{STABLE_AUDIO_TOOLS.commit}' "
    "pytorch_lightning==2.5.5 numpy==1.26.4 scipy==1.14.1"
)

_cache: Dict[str, ModuleType] = {}


def import_backend(module: str) -> ModuleType:
    """Import a stable-audio-tools module, raising :class:`BackendUnavailableError` on failure."""
    if module in _cache:
        return _cache[module]
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # ImportError, or binary incompatibilities raised as other types
        raise BackendUnavailableError(
            f"Cannot import {module} from stable-audio-tools ({type(exc).__name__}: {exc}).\n{_INSTALL_HINT}"
        ) from exc
    _cache[module] = mod
    return mod


def installed_backend_version() -> str:
    try:
        return importlib.metadata.version("stable-audio-tools")
    except importlib.metadata.PackageNotFoundError as exc:
        raise BackendUnavailableError(f"stable-audio-tools is not installed.\n{_INSTALL_HINT}") from exc


def installed_backend_commit() -> str:
    """Commit recorded by pip/uv for a git install (PEP 610 ``direct_url.json``), if any."""
    import json

    try:
        dist = importlib.metadata.distribution("stable-audio-tools")
    except importlib.metadata.PackageNotFoundError as exc:
        raise BackendUnavailableError(f"stable-audio-tools is not installed.\n{_INSTALL_HINT}") from exc
    raw = dist.read_text("direct_url.json")
    if not raw:
        return "unknown"
    info = json.loads(raw)
    return info.get("vcs_info", {}).get("commit_id", "unknown")


def backend_available() -> bool:
    try:
        for module in REQUIRED_MODULES:
            import_backend(module)
    except BackendUnavailableError:
        return False
    return True
