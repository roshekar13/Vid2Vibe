"""Common audio preprocessing for every evaluated system (one path for all models).

* Load the system's file for a crop (``{crop_id}.wav`` or ``{video_id}.wav``).
* Generated audio starts at the crop start; references are decoded from the same
  crop start in the benchmark WAV.
* Trim every signal to the evaluation window (29.954 s; see ``inference.duration``).
* Resample per metric (soxr): onsets 22.05 kHz mono, VGGish 16 kHz mono,
  ImageBind via its own loader.
* No loudness normalization (raw system outputs, as in the VidMuse and Diff-V2M scripts).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ..common import contracts as C
from ..data.config import DataConfig
from ..data.manifest import ManifestRecord
from ..data.media import decode_audio, read_wav
from ..inference.duration import EVAL_WINDOW_SECONDS, trim_to_eval_window

LOUDNESS_POLICY = "none (raw outputs)"


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample ``[channels, samples]`` with soxr (VHQ)."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    import soxr

    return soxr.resample(audio.T, orig_sr, target_sr, quality="VHQ").T.astype(np.float32)


def to_mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=0) if audio.ndim == 2 else audio


def find_system_file(audio_dir: Path, record: ManifestRecord) -> Optional[Path]:
    for name in (f"{record.crop_id}.wav", f"{record.video_id}.wav"):
        path = Path(audio_dir) / name
        if path.is_file():
            return path
    return None


def load_system_window(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = read_wav(path)
    return trim_to_eval_window(audio, sr), sr


def load_reference_window(record: ManifestRecord, data_cfg: DataConfig) -> Tuple[np.ndarray, int]:
    if not record.audio_path:
        raise C.MissingArtifactError(f"{record.crop_id}: manifest has no reference audio_path")
    audio = decode_audio(data_cfg.resolve(record.audio_path), sample_rate=C.SAMPLE_RATE_HZ,
                         channels=C.AUDIO_CHANNELS, start_s=record.crop_start_s,
                         duration_s=EVAL_WINDOW_SECONDS + 0.05)
    return trim_to_eval_window(audio, C.SAMPLE_RATE_HZ), C.SAMPLE_RATE_HZ
