# Evaluation tests

Synthetic sanity tests for the MODEL_TRAINING.md metrics. None of them reads benchmark
media or produces a reportable number:

- `test_sync_gain.py`: aligned, random, dense, offset, symmetric-tolerance, and
  minimum-cut cases (MODEL_TRAINING.md §7.3).
- `test_metrics.py`: Fréchet-distance closed forms, paired bootstrap, onset detection on
  click tracks, VGGish plumbing (if cached), and the ImageBind install gate.
- `test_evaluate_cli.py`: end-to-end scoring and comparison on a generated mini-benchmark
  with known cut times.
- `test_transition_beat.py`: transition–beat matching and beat detection on synthetic audio.
