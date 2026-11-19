"""VeM-inspired event matching and score/compare integration."""
import numpy as np
import pytest

from vid2vibe.evaluation.transition_beat import transition_beat_iou


def test_event_matching_counts_and_tolerance():
    score = transition_beat_iou([4.0, 1.0, 2.0], [1.5, 2.51, 4.0], 8)
    assert score == {'score': 0.5, 'n_cuts': 3, 'n_beats': 3, 'n_matches': 2, 'tolerance_s': 0.5}
    assert transition_beat_iou([1.0, 1.1], [1.05], 5)['n_matches'] == 1
    assert transition_beat_iou([1.0, 1.9], [1.4, 2.4], 5)['score'] == 1.0


def test_empty_invalid_and_out_of_window():
    assert transition_beat_iou([], [], 5)['score'] is None
    assert transition_beat_iou([1], [], 5)['score'] == 0
    assert transition_beat_iou([], [1], 5)['score'] == 0
    assert transition_beat_iou([-1, 1, 5], [1, 5], 5)['score'] == 1
    with pytest.raises(ValueError): transition_beat_iou([np.nan], [], 5)
    with pytest.raises(ValueError): transition_beat_iou([], [], 0)
    with pytest.raises(ValueError): transition_beat_iou([], [], 5, -1)


def test_beat_detector_on_click_track():
    from vid2vibe.evaluation.transition_beat import detect_beats
    sr = 22_050
    audio = np.zeros((1, 10 * sr), dtype=np.float32)
    for time in np.arange(0.5, 9.5, 0.5):
        start = int(time * sr)
        audio[0, start:start+220] = np.sin(2 * np.pi * 1000 * np.arange(220) / sr) * np.hanning(220)
    beats = detect_beats(audio, sr)
    assert len(beats) > 5 and np.isfinite(beats).all()
    assert np.median(np.abs(beats * 2 - np.round(beats * 2))) < 0.15
