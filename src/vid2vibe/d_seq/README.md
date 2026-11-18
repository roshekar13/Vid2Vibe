# D-Seq

Time-varying semantic conditioning: 60 ordered CLIP tokens sampled at 2 FPS across a
30-second crop.

## Data flow

```text
clip_sequence [B, 60, F]
   --Linear(F->768) + LayerNorm-->  [B, 60, 768]
   --+ fixed sinusoidal PE(token index)-->  tokens [B, 60, 768], mask [B, 60]
   --> shared DiT cross-attention

z_t [B, 64, 645], t [B]  -->  DiT  -->  v [B, 64, 645]
```

| Input | Shape | Notes |
|---|---|---|
| `ClipTokenSequence.features` | `[B, 60, F]` | token `i` at crop-relative `(i + 0.5) / 2` s |
| `ClipTokenSequence.mask` | `[B, 60]` bool, optional | `True` = valid token |
| `z_t`, `t` | `[B, 64, 645]`, `[B]` | as in D-Global |

Output: velocity `v` `[B, 64, 645]`.

## Behavior

- The length is fixed at 60 = 2 FPS × 30 s. It is validated in config and at runtime
  and is never pooled or truncated.
- Positional information is a fixed sinusoidal table added to each token. The upstream
  DiT applies rotary position only in self-attention, so without this term
  cross-attention would ignore token order.
- Order is preserved: output token `i` depends only on input frame `i` and position `i`.
- Masks are carried through the conditioner, and padded tokens are zeroed. The pinned
  stable-audio-tools DiT discards cross-attention masks, so the shared DiT wrapper
  raises `UnsupportedBackendFeatureError` for any partially masked batch rather than
  silently attending to padding. Full 30 s crops always have all 60 tokens valid.
- Rejects temporal tracks, onsets, beats, reference audio, and Sync Gain labels.
- CFG: dropped examples get an all-zero `[60, 768]` token block with every position
  attended. Drop rate 0.1, guidance 3.0, 250 DDIM steps.

## Components and dependencies

| File | Responsibility |
|---|---|
| `conditioner.py` | `SequentialCLIPConditioner` (also the base of D-Temporal's conditioner) |
| `model.py` | `DSeqModel` (also the base class of `DTemporalModel`) |
| `config.yaml` | Shared backend block plus the D-Seq conditioning section |

Backend: `stable-audio-tools` at commit `3241adb` (MIT), through `vid2vibe/common/`.
