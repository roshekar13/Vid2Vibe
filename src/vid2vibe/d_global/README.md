# D-Global

Semantic-only diffusion control: one mean-pooled CLIP token, no time information.

## Data flow

```text
clip_global [B, 32, F]  --masked mean over frames-->  [B, F]
   --Linear(F->768) + LayerNorm-->  token [B, 1, 768], mask [B, 1]
   --> shared DiT cross-attention (stable-audio-tools DiffusionTransformer)

z_t [B, 64, 645], t [B]  -->  DiT  -->  v [B, 64, 645]
```

| Input | Shape | Notes |
|---|---|---|
| `ClipFrameFeatures.features` | `[B, 32, F]` | `F = conditioning.clip_feature_dim` (default 512) |
| `ClipFrameFeatures.mask` | `[B, 32]` bool, optional | `True` = valid frame; at least one per row |
| `z_t` | `[B, 64, 645]` | noisy Stable Audio Open latent |
| `t` | `[B]` float in `[0, 1]` | `0` = clean, `1` = pure noise |

Output: velocity `v` `[B, 64, 645]` (v-objective).

## Behavior

- Pooling happens before projection and is permutation-invariant, so frame order has no
  effect.
- Rejects scene cuts, motion, temporal tracks, onsets, beats, reference audio, and Sync
  Gain labels (`ForbiddenInputError`).
- `conditioning.frame_span` records whether the 32 frames span the crop (default) or
  the full video. The data phase must use the same choice.
- Classifier-free guidance (CFG): dropped examples get an all-zero token (the
  stable-audio-tools null convention). The training drop rate is 0.1. Sampling uses
  guidance scale 3.0 and 250 DDIM steps.

## Components and dependencies

| File | Responsibility |
|---|---|
| `conditioner.py` | `GlobalCLIPConditioner`: validation, pooling, projection |
| `model.py` | `DGlobalModel`: conditioner + shared DiT, objective, CFG, sampling |
| `config.yaml` | Shared backend block plus the D-Global conditioning section |

The shared DiT, v-objective, DDIM sampler, and frozen VAE wrapper live in
`vid2vibe/common/`. Backend: `stable-audio-tools` at commit `3241adb` (MIT).

```python
from vid2vibe import build_model
from vid2vibe.common.contracts import ClipFrameFeatures
model = build_model("d_global")
v = model(z_t, t, ClipFrameFeatures(features=clip32))
```
