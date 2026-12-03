"""YouTube ID lists, media discovery, ffprobe metadata, and ffmpeg decoding helpers.

Only local files are read. Nothing here downloads media.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..common.contracts import ContractError, MissingArtifactError

YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
# ffmpeg's built-in swr resampler with high-quality settings. Every ffmpeg build has it
# (libsoxr is optional and missing from e.g. Homebrew), so results match across machines.
RESAMPLER = "aresample=resampler=swr:filter_size=64:phase_shift=10:cutoff=0.97"


class MediaError(ContractError):
    """A media file is unreadable, malformed, or unsuitable."""


def is_valid_id(value: str) -> bool:
    return bool(YOUTUBE_ID.match(value))


def read_id_list(path: Path) -> Tuple[List[str], List[str]]:
    """Return ``(valid_ids_in_order, malformed_lines)``; duplicates keep the first occurrence."""
    if not Path(path).is_file():
        raise MissingArtifactError(f"ID list not found: {path}")
    valid: List[str] = []
    malformed: List[str] = []
    seen = set()
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[-1]  # tolerate yt-dlp archive lines ("youtube <id>")
        if not is_valid_id(token):
            malformed.append(line)
        elif token not in seen:
            seen.add(token)
            valid.append(token)
    return valid, malformed


def discover_videos(directories: Iterable[Path]) -> Tuple[Dict[str, Path], List[str]]:
    """Map ``id -> {id}.mp4``; report files that are not ``<11-char id>.mp4`` (partials, odd names)."""
    found: Dict[str, Path] = {}
    unrecognized: List[str] = []
    for directory in directories:
        directory = Path(directory)
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.name.startswith("."):
                continue
            if path.suffix == ".mp4" and is_valid_id(path.stem):
                found.setdefault(path.stem, path)
            else:
                unrecognized.append(str(path))
    return found, unrecognized


def _require(tool: str) -> str:
    exe = shutil.which(tool)
    if exe is None:
        raise MissingArtifactError(f"`{tool}` is required but not on PATH (install ffmpeg)")
    return exe


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    has_video: bool
    has_audio: bool
    fps: Optional[float]
    width: Optional[int]
    height: Optional[int]
    audio_sample_rate: Optional[int]
    audio_channels: Optional[int]

    def as_dict(self) -> dict:
        return asdict(self)


def probe(path: Path) -> MediaInfo:
    """ffprobe stream metadata. Raises :class:`MediaError` for unreadable files."""
    path = Path(path)
    if not path.is_file():
        raise MissingArtifactError(f"media file not found: {path}")
    cmd = [_require("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {proc.stderr.strip()[:300]}")
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = info.get("format", {}).get("duration")
    if duration is None:
        raise MediaError(f"{path}: no duration in container metadata")
    fps = None
    if video and video.get("avg_frame_rate") not in (None, "0/0"):
        fps = float(Fraction(video["avg_frame_rate"]))
    return MediaInfo(
        duration_s=float(duration),
        has_video=video is not None,
        has_audio=audio is not None,
        fps=fps,
        width=int(video["width"]) if video else None,
        height=int(video["height"]) if video else None,
        audio_sample_rate=int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
        audio_channels=int(audio["channels"]) if audio and audio.get("channels") else None,
    )


def decode_frames(
    path: Path,
    *,
    start_s: float,
    duration_s: float,
    fps: float,
    size: Tuple[int, int],
    max_frames: Optional[int] = None,
    crop_square: bool = False,
    preserve_eof_frame: bool = False,
) -> np.ndarray:
    """Decode frames at ``fps`` from ``[start_s, start_s + duration_s)`` as uint8 ``[N, H, W, 3]``.

    The fps filter samples the frame nearest each output timestamp ``start_s + k / fps``.
    ``crop_square`` scales the short side to the target and center-crops (CLIP-style)
    instead of stretching.
    """
    width, height = size
    geometry = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=bicubic,crop={width}:{height}"
        if crop_square else f"scale={width}:{height}:flags=bicubic"
    )
    fps_filter = f"fps={fps}" + (":eof_action=pass" if preserve_eof_frame else "")
    cmd = [
        _require("ffmpeg"), "-v", "error", "-ss", f"{start_s:.6f}", "-t", f"{duration_s:.6f}", "-i", str(path),
        "-an", "-vf", f"{fps_filter},{geometry}", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    if max_frames is not None:
        cmd[-1:-1] = ["-frames:v", str(max_frames)]  # output option, placed before "pipe:1"
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg frame decode failed for {path}: {proc.stderr.decode()[:300]}")
    frame_bytes = width * height * 3
    if len(proc.stdout) % frame_bytes:
        raise MediaError(f"{path}: truncated frame stream")
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, height, width, 3).copy()


def decode_audio(
    path: Path, *, sample_rate: int, channels: int, start_s: float = 0.0, duration_s: Optional[float] = None
) -> np.ndarray:
    """Decode audio as float32 ``[channels, samples]`` via ffmpeg (swr resampler, see ``RESAMPLER``)."""
    cmd = [_require("ffmpeg"), "-v", "error", "-ss", f"{start_s:.6f}"]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.6f}"]
    cmd += ["-i", str(path), "-vn", "-ac", str(channels), "-ar", str(sample_rate), "-af", RESAMPLER,
            "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg audio decode failed for {path}: {proc.stderr.decode()[:300]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise MediaError(f"{path}: no audio samples decoded")
    return audio.reshape(-1, channels).T.copy()


def extract_audio_wav(video: Path, out_wav: Path, *, sample_rate: int = 44_100, channels: int = 2) -> Path:
    """Write the full audio track of ``video`` as PCM16 WAV (atomic)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_wav.with_suffix(".tmp.wav")
    cmd = [_require("ffmpeg"), "-v", "error", "-y", "-i", str(video), "-vn", "-ac", str(channels), "-ar",
           str(sample_rate), "-af", RESAMPLER, "-c:a", "pcm_s16le", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise MediaError(f"ffmpeg audio extraction failed for {video}: {proc.stderr.decode()[:300]}")
    tmp.replace(out_wav)
    return out_wav


def cut_video_window(video: Path, out_path: Path, *, start_s: float, duration_s: float) -> Path:
    """Re-encode a silent, frame-accurate ``[start, start + duration)`` clip (for baselines)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.mp4")
    cmd = [_require("ffmpeg"), "-v", "error", "-y", "-ss", f"{start_s:.6f}", "-i", str(video), "-t", f"{duration_s:.6f}",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise MediaError(f"ffmpeg window cut failed for {video}: {proc.stderr.decode()[:300]}")
    tmp.replace(out_path)
    return out_path


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write float audio ``[channels, samples]`` as 32-bit float WAV (atomic)."""
    import soundfile as sf

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 2:
        raise MediaError(f"audio must be [channels, samples], got shape {audio.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.wav")
    sf.write(str(tmp), audio.T, sample_rate, subtype="FLOAT")
    tmp.replace(path)
    return path


def read_wav(path: Path) -> Tuple[np.ndarray, int]:
    """Read a WAV as float32 ``[channels, samples]``."""
    import soundfile as sf

    if not Path(path).is_file():
        raise MissingArtifactError(f"audio file not found: {path}")
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.T.copy(), int(sr)


def check_ids_disjoint(groups: Dict[str, Sequence[str]]) -> None:
    """Raise if any ID appears in more than one named group."""
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = sorted(set(groups[a]) & set(groups[b]))
            if overlap:
                raise ContractError(f"{len(overlap)} IDs appear in both {a} and {b}, e.g. {overlap[:5]}")
