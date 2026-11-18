"""Synthetic media generated with ffmpeg for tests (never real training or benchmark media)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import torch

requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _run(cmd: Sequence[str]) -> None:
    proc = subprocess.run(list(cmd), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-500:]


def make_cut_video(path: Path, *, with_audio: bool = True, size: str = "160x90", fps: int = 25) -> Path:
    """10 s video with hard cuts at exactly 4.0 s and 7.0 s; optional 440 Hz audio."""
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc2=s={size}:r={fps}:d=4",
           "-f", "lavfi", "-i", f"mandelbrot=s={size}:r={fps}",
           "-f", "lavfi", "-i", f"color=c=0x2050c0:s={size}:r={fps}:d=3"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=f=440:d=10:r=44100"]
    cmd += ["-filter_complex", "[1:v]trim=duration=3,setpts=PTS-STARTPTS[m];[0:v][m][2:v]concat=n=3:v=1:a=0[v]",
            "-map", "[v]"]
    if with_audio:
        cmd += ["-map", "3:a", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    _run(cmd)
    return path


def make_long_video(path: Path, *, seconds: float = 45.0, with_audio: bool = True) -> Path:
    """A ``seconds``-long animated test pattern (moving content), optional stereo audio."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r=24:d={seconds}"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=f=330:d={seconds}:r=44100", "-ac", "2", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    _run(cmd)
    return path


def make_static_then_moving(path: Path) -> Path:
    """8 s: 4 s static color, then 4 s of animated test pattern (for motion tests)."""
    _run(["ffmpeg", "-v", "error", "-y",
          "-f", "lavfi", "-i", "color=c=gray:s=256x144:r=24:d=4",
          "-f", "lavfi", "-i", "testsrc2=s=256x144:r=24:d=4",
          "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    return path


def click_track(times_s: Sequence[float], *, seconds: float, sr: int = 44_100) -> np.ndarray:
    """Stereo ``[2, N]`` silence with short decaying 1 kHz bursts at ``times_s``."""
    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    burst = np.sin(2 * np.pi * 1000 * np.arange(int(0.03 * sr)) / sr) * np.exp(-np.arange(int(0.03 * sr)) / (0.005 * sr))
    for t in times_s:
        start = int(t * sr)
        audio[start : start + burst.size] += 0.8 * burst[: max(0, audio.size - start)]
    return np.stack([audio, audio])


def hub_file(*parts: str) -> Path:
    return Path(torch.hub.get_dir()).joinpath(*parts)


def hf_cached(repo: str) -> bool:
    return (Path.home() / ".cache/huggingface/hub" / f"models--{repo.replace('/', '--')}").is_dir()


RAFT_CACHED = hub_file("checkpoints", "raft_small_C_T_V2-01064c6d.pth").is_file()
VGGISH_CACHED = hub_file("harritaylor_torchvggish_master").is_dir() and any(
    hub_file("checkpoints").glob("vggish*.pth")) if hub_file("checkpoints").is_dir() else False
CLIP_CACHED = hf_cached("openai/clip-vit-base-patch32")
HTDEMUCS_CACHED = hf_cached("adefossez/HTDemucs")  # demucs 4.1 fetches htdemucs from the HF hub
