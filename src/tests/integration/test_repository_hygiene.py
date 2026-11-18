"""src/ holds code, configs, and docs only: no media, latents, checkpoints, or nested repos."""

from __future__ import annotations

from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
REPO = SRC.parent
FORBIDDEN_SUFFIXES = {
    ".wav", ".flac", ".mp3", ".ogg", ".mp4", ".mkv", ".webm", ".mov",
    ".ckpt", ".safetensors", ".pt", ".pth", ".bin", ".npy", ".npz", ".h5",
}
SKIP_DIRS = {"__pycache__", ".pytest_cache"}


def _files(root: Path):
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.relative_to(root).parts):
            continue
        if path.is_file():
            yield path


def test_no_media_or_checkpoints_in_src():
    offenders = [str(p.relative_to(SRC)) for p in _files(SRC) if p.suffix.lower() in FORBIDDEN_SUFFIXES]
    assert offenders == []


def test_no_large_files_in_src():
    large = [str(p.relative_to(SRC)) for p in _files(SRC) if p.stat().st_size > 1_000_000]
    assert large == []


def test_no_nested_git_repositories():
    nested = [str(p) for p in SRC.rglob(".git")]
    assert nested == []


def test_variant_directory_layout():
    package = SRC / "vid2vibe"
    expected = {
        "common": {"__init__.py", "contracts.py", "config.py", "diffusion_interface.py", "vae_interface.py", "conditioning_interface.py"},
        "d_global": {"__init__.py", "conditioner.py", "model.py", "config.yaml", "README.md"},
        "d_seq": {"__init__.py", "conditioner.py", "model.py", "config.yaml", "README.md"},
        "d_temporal": {"__init__.py", "conditioner.py", "temporal_branch.py", "model.py", "config.yaml", "README.md"},
    }
    for directory, files in expected.items():
        present = {p.name for p in (package / directory).iterdir()}
        assert files <= present, f"{directory} is missing {files - present}"
    assert (package / "__init__.py").is_file()
    assert not list(REPO.glob("*.py")), "no model code in the repository root"
