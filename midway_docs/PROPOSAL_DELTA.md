# What changed since the proposal (submitted 2026-11-05)

Compiled 2026-11-17 by an AI agent from the repository, the data root and a literature check.
Each change cites its evidence. Items marked **Team decision** are recommendations only: they
are not reflected in `MODEL_BUILDING.md` or `MODEL_TRAINING.md`, which were left unchanged.

## 0. Liaison Meeting 1 and proposal feedback

- **None recorded.** The team reported no liaison or proposal feedback when this draft was made
  (Section 0 answer: "no feedback"). If feedback arrives or was given verbally, add it here and to
  §1 of `midway.tex` (`\TODO` left in place).
- The implementation plan (`outline/implementation_plan.md` §2.4) listed five questions for that
  meeting (replication via the official checkpoint, compute, YouTube downloads, the reframed
  contribution, Diff-V2M without a license). No answers are recorded in the repository.

## 1. Scope and status changes

| # | Proposal said | Now | Why | Evidence |
|---|---|---|---|---|
| 1 | By the midway: E1–E3 complete, temporal branch passes a shift test, first D-Global samples (proposal §6) | E1 done on CPU (this summary). E2, E3 and samples not done. Shift test only at the architecture level (untrained branch) | No GPU access; Stable Audio Open VAE weights gated (HTTP 403) | `STATUS_LEDGER.md` §3 |
| 2 | "Built on Diff-V2M's stable-audio-tools fork" (proposal §4) | Clean wrapper over upstream `stable-audio-tools` 0.0.20 @ `3241adb` (MIT) as a pip dependency; Diff-V2M used as a reference only, nothing copied | Diff-V2M has no license file | `src/MODEL_BUILD_REPORT.md` §1, §5 |
| 3 | 30 s crops, 645 latent frames | 645 frames fixed by floor encoding = 1,320,960 samples = **29.954 s**; every system is scored on `[0, 29.954)` s | 30 s x 44.1 kHz is not a multiple of 2048; upstream padding would give 646 | `contracts.py:84-90`; `inference/duration.py:23` |
| 4 | D-Global: 32 frames "across the video" | 32 frames spread across the 30 s crop (`frame_span: crop`) | Keeps all variants on the same window; recorded as metadata | `d_global/config.yaml:76` |
| 5 | Temporal branch: "1D convolution and zero-initialized linear layer" | Conv1d(2→128, k=5, same padding) + SiLU + zero-init Linear(128→768), added after the DiT input projection via a forward hook; output multiplied by the CFG keep mask | Details not specified in the proposal | `d_temporal/temporal_branch.py`; `d_temporal/config.yaml:88-94` |
| 6 | Classifier-free guidance as in Diff-V2M | CFG computed in the Vid2Vibe wrapper, not inside the upstream DiT | Upstream CFG would keep the additive timing signal in the unconditional branch | `MODEL_BUILD_REPORT.md` §1 |
| 7 | AdamW, lr 1e-4 etc. (Diff-V2M settings) | Same, plus gradient clipping 1.0, EMA 0.9999, micro-batch 8 x 4 accumulation, `max_steps` 40,000 **placeholder** | Stability; budget unknown until a GPU smoke run | `training/train_config.yaml` |
| 8 | ~3,000 usable V2M-20K training videos, 200 validation | 3,300 training candidates + 260 validation candidates listed; 227 validation videos downloaded (200 usable); **0 training videos** | YouTube permission not yet confirmed; download not started | `v2m_train/manifests/*`; `splits.json` dry run in scratch root |
| 9 | Sync Gain with ≥300 shifts | 1000 shifts s ~ U(2, L−2) s, seed 0, ≥5 cuts, symmetric tau = 100 ms | Frozen in code before any comparison | `evaluation/sync_gain.py:29-34` |
| 10 | E3 includes Caption2Music as a low-timing control | **Recommend making Caption2Music optional** (not started; the VidMuse paper gives one sentence on it) | Compute and time; it is not needed to answer RQ1–RQ3 | **Team decision** |
| 11 | Beat-level BCS/BHS reported | Not implemented | Optional in `MODEL_TRAINING.md` §7.2 | `STATUS_LEDGER.md` Phase D |
| 12 | Team hand-writes `sync_gain.py` and `temporal_branch.py` (proposal §6) | Both were implemented by an AI agent; their docstrings ask the team to review and take ownership | — | `sync_gain.py:18-19`; `temporal_branch.py:21-23` |
| 13 | ~130 GPU-hours on a ≥20 GB GPU | 0 GPU-hours so far; no GPU access | — | Section 0 answer; logs show CPU/MPS only |
| 14 | E1 settings (implementation plan): sweep tau = 50/70/100 ms and calibrate a lag offset on ground truth | Not done. tau = 100 ms symmetric, frozen (as `MODEL_TRAINING.md` §7.3/§19.2 require); a lag curve is reported descriptively only | A sweep or calibration on V2M-bench would tune on test data; a directional metric is a different metric (§13.6) | `midway_docs/results/E1_PROTOCOL.md` |

## 2. Literature found or re-checked since the proposal

The proposal's related work cited 6 papers. The midway check (arXiv API, Crossref/DOI, PMLR
pages; DBLP and OpenReview refused automated access) found the following close work:

| Work | What it does that overlaps | Effect on the novelty claim |
|---|---|---|
| Diff-V2M (Ji et al., AAAI 2026) | Latent diffusion (frozen Stable Audio Open VAE, DiT, v-objective) with explicit rhythm: scene transitions from PySceneDetect and visual beats, **at one value per second**, feed a rhythm predictor of low-resolution ODF | Already in the proposal; verified the 1 s resolution (paper §"Rhythmic Predictor", "Implementation Details") |
| VeM (Tong et al., **AAAI 2026**, was arXiv in the proposal) | Latent music diffusion with a frame-level (16 fps) transition-beat aligner/adapter; TB-IoU metric with a 0.5 s threshold, no chance correction; own e-commerce dataset | Closest prior work for "scene cuts as conditioning". Citation should be updated to AAAI 2026 |
| DyViM (Liu et al., arXiv 2504.07594, 2025) | Frame-wise motion features from an optical-flow-style encoder, used to extend music tokens for temporal alignment | New: motion conditioning for temporal alignment is not new |
| VidMusician (Li et al., arXiv 2412.06296, 2024) | Local visual features as rhythmic cues via in-attention, **zero/identity initialization** to preserve the backbone | New: zero-initialized timing branches are not new |
| BS-BGM (Sun et al., IEEE Access 2025) | Shot boundaries for beat-synced background music generation (from the title and Crossref metadata) | New. **Full text not read** (IEEE Xplore refused automated access); a team member must read it |
| LORIS (Yu et al., ICML 2023) | Latent diffusion soundtracks conditioned on rhythmic visual cues (dance, sports) | Known to the implementation plan, not cited in the proposal |
| MuVi (Li et al., arXiv 2410.12957, 2024) | Visual adaptor + contrastive pre-training for rhythmic synchronization; flow matching | Known to the plan, not cited |
| CMT (Di et al., ACM MM 2021); V2Meow (Su et al., AAAI 2024); Diff-BGM (Li et al., CVPR 2024) | Visual timing/motion → rhythm (symbolic); visual-beat conditioning (audio tokens); diffusion BGM | Background |
| Visual Rhythm and Beat (Davis & Agrawala, TOG 2018) | Visual beats from motion, aligned to music by video editing (no generation) | Background for "cuts/motion carry rhythm" |

**Adjusted claim (handout §1.6, option 2: stay the course, emphasize thoroughness).** Vid2Vibe
does not claim to be the first to condition on scene cuts or motion, nor the first to model
temporal alignment. It claims: (i) a controlled three-way ablation (D-Global / D-Seq /
D-Temporal) that holds the latent-diffusion generator, data and budget fixed and changes only
the conditioning, so the timing effect is isolated; (ii) direct conditioning on cut and motion
tracks sampled on the 46 ms audio-latent grid (cuts blurred with σ = 50 ms; motion from 8 FPS flow)
through a zero-initialized additive branch, much finer than Diff-V2M's 1 s rhythm features but
comparable to VeM's 16 fps transition track, so resolution alone is not the novelty; (iii) Sync Gain, a chance-corrected cut/onset metric validated
on V2M-bench ground truth (E1) before any model comparison. The literature was found
2026-11-17 during the midway check; this date should appear in the final report.

**Proposal facts re-checked**

- VidMuse FAD 2.459 / ImageBind 0.202: VidMuse paper Table 1 (V2M-bench). Verified.
- Diff-V2M's re-report of VidMuse: FAD 2.5875 / ImageBind 0.1963; Diff-V2M itself 1.7612 / 0.1967: Diff-V2M Table 4, V2M-Bench rows. Verified.
- "Removing Diff-V2M's rhythm features raised ImageBind (0.1812 to 0.1893)": true on Diff-V2M's
  **mixed test set** (Table 5); on V2M-Bench (Table 7) it fell (0.1967 → 0.1913). The wording
  should name the test set.
- TransNet V2 is cited as arXiv 2020 in the proposal; it was published at ACM MM 2024 (DOI 10.1145/3664647.3685517).
- The proposal says Caption2Music FAD 2.485: VidMuse Table 1. Verified.

## 3. Changes the plan needs (recommendations; **team decisions**)

1. **Commit `src/` and `VidMuse/`.** No Vid2Vibe code is in Git yet; the code upload and the
   prose-to-code pointers in the summary depend on it.
2. **Re-plan around the GPU date.** With no GPU on Nov 17, the proposal's ~130 GPU-hours and three
   full training runs before Liaison Meeting 2 (Nov 28) are at risk. Decide a reduced, frozen
   budget (`budget.max_steps`, training-set size) as soon as `gpu_smoke` measures s/step.
3. **Unblock the VAE now.** Accept the Stable Audio Open license and run the two skipped VAE
   tests; nothing can be encoded or decoded without it.
4. **Add `decord` (or `eva-decord`) to the Linux lock.** ImageBind's
   `load_and_transform_video_data` hard-codes `decoder="decord"`; the team lock does not include it.
   The midway ImageBind run used `eva-decord` in a separate macOS environment.
5. **Record the ID sampling procedure and seed** for `train_candidate_ids.txt` and the validation lists.
6. **Start the logs** the final report needs (hours per activity, compute, research log).
7. **Do not freeze the real `splits.json` before the training media exists.** `prepare splits`
   refuses to change a frozen split; E1 used a scratch data root for this reason.
8. **Decide the E1 gate** (proposal "Contingencies"): see the E1 result in `midway.tex` §5 and
   `HUMAN_TODO.md`.
9. **Update citations:** VeM → AAAI 2026; TransNet V2 → ACM MM 2024; add DyViM, VidMusician,
   BS-BGM, LORIS and MuVi to related work.
