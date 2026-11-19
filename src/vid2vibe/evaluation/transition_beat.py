"""VeM-inspired transition--beat IoU with explicit one-to-one event matching.

VeM reports an IoU with a 0.5 s tolerance but does not fully specify matching or
beat detection. This is an adaptation, not a verified reproduction. Greedy
matching sorted events maximizes match cardinality for a common tolerance.
"""
from __future__ import annotations

import importlib.metadata
from typing import Sequence

import numpy as np

TOLERANCE_S = 0.5
BEAT_SAMPLE_RATE = 22_050
BEAT_HOP_LENGTH = 512


def detect_beats(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """librosa default beat tracker, after mono conversion and 22.05 kHz resampling."""
    import librosa
    from .audio import resample, to_mono

    mono = to_mono(np.atleast_2d(np.asarray(audio, dtype=np.float32)))
    y = resample(mono[None], sample_rate, BEAT_SAMPLE_RATE)[0]
    _, beats = librosa.beat.beat_track(y=y, sr=BEAT_SAMPLE_RATE, hop_length=BEAT_HOP_LENGTH,
                                      units='time', trim=True)
    return np.asarray(beats, dtype=np.float64)


def beat_protocol() -> dict:
    return {'detector': f"librosa=={importlib.metadata.version('librosa')} beat.beat_track",
            'sample_rate': BEAT_SAMPLE_RATE, 'hop_length': BEAT_HOP_LENGTH,
            'units': 'time', 'trim': True}


def transition_beat_iou(cuts_s: Sequence[float], beats_s: Sequence[float], window_s: float,
                        tolerance_s: float = TOLERANCE_S) -> dict:
    """IoU = matched / (cuts + beats - matched); both empty is undefined.

    Events are filtered to [0, window_s), then each event can be matched at most
    once. No chance correction is applied. The result records counts for audit.
    """
    if not np.isfinite(window_s) or window_s <= 0:
        raise ValueError('window_s must be finite and positive')
    if not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError('tolerance_s must be finite and nonnegative')
    def prepare(values):
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if not np.isfinite(arr).all():
            raise ValueError('event times must be finite')
        return np.sort(arr[(arr >= 0) & (arr < window_s)])
    cuts, beats = prepare(cuts_s), prepare(beats_s)
    i = j = matches = 0
    while i < len(cuts) and j < len(beats):
        if abs(cuts[i] - beats[j]) <= tolerance_s + 1e-12:
            matches += 1
            i += 1
            j += 1
        elif cuts[i] < beats[j]:
            i += 1
        else:
            j += 1
    union = len(cuts) + len(beats) - matches
    return {'score': matches / union if union else None, 'n_cuts': len(cuts),
            'n_beats': len(beats), 'n_matches': matches, 'tolerance_s': tolerance_s}
