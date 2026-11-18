# D-Temporal

D-Seq plus explicit, frame-aligned timing: a two-channel track at the audio-latent
rate (about 21.53 Hz), added to the DiT input representation through a
zero-initialized branch.

## Data flow

```text
clip_sequence [B, 60, F]  --(identical to D-Seq)-->  tokens [B, 60, 768] --> cross-attention

temporal_track [B, 2, 645]
   --Conv1d(2->128, k=5, same padding) + SiLU-->  [B, 128, 645]
   --Linear(128->768), zero-initialized-->        [B, 645, 768]
   --x keep mask (CFG)-->  added to the DiT representation right after its input
                           projection (transformer.project_in), before block 0

z_t [B, 64, 645], t [B]  -->  DiT  -->  v [B, 64, 645]
```

## Temporal track contract

| Channel | Signal | Source rate | Transform |
|---|---|---|---|
| 0 `scene_cut_pulse` | TransNet V2 cut times | event times | Gaussian pulses, σ = 50 ms (about 1.08 latent frames) |
| 1 `log_motion_speed` | RAFT mean optical-flow speed | 8 FPS | log, normalized per video (`motion_normalization`), resampled |

- Rate: `44100 / 2048 = 21.533203125` Hz. 645 frames per 30 s crop, channels-first.
- Frame `k` is at crop-relative time `(k + 0.5) / 21.533203125` s, the center of latent
  frame `k`, which covers audio samples `[2048k, 2048(k+1))`.
- The `TemporalTrackSpec` metadata (channels, rate, frame count, σ, motion FPS,
  transform, normalization) must match the config exactly, or the conditioner raises.
- This phase defines and validates the track. It never runs TransNet V2 or RAFT.

## Behavior

- Reuses D-Seq's conditioner and model classes. State-dict keys are D-Seq's plus
  `temporal_branch.*`.
- Zero initialization: the projection's weight and bias start at 0, so an untrained
  D-Temporal gives exactly the same velocity as a D-Seq with identical shared weights.
  The tests check this.
- CFG: the track is dropped together with the tokens. The branch output is multiplied
  by the per-example keep mask, so an unconditional D-Temporal prediction carries no
  timing signal. Vid2Vibe runs CFG itself because the upstream DiT's built-in CFG
  would keep additive conditioning in the unconditional branch.
- Rejects onsets, beats, reference audio, and Sync Gain labels.

## Components and dependencies

| File | Responsibility |
|---|---|
| `conditioner.py` | `TemporalConditioner`: D-Seq tokens plus track and metadata validation |
| `temporal_branch.py` | `TemporalBranch`: 1D conv, SiLU, zero-initialized linear projection |
| `model.py` | `DTemporalModel`: D-Seq plus the branch and the additive injection |
| `config.yaml` | Shared backend block plus the D-Temporal conditioning section |

The proposal assigns `temporal_branch.py` to the team for human finalization and
validation. Treat this implementation as a starting point to review.
