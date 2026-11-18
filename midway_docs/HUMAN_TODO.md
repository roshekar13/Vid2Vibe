# Before you submit the midway summary (due Fri Nov 20, 11:59pm ET, Phigrade group submission)

This draft was produced by an AI agent. Read all of `midway.pdf`; every sentence is now yours.
Rebuild with `cd midway_docs && latexmk -pdf midway.tex` after edits.

## 1. Remaining `\TODO`s in `midway.tex` (9)

1. **§1 Introduction (Status)**: Liaison Meeting 1 feedback. None is recorded anywhere; add what was said and how the plan changed, or write "none received".
2. **§2 Data**: course-staff approval for downloading V2M-20K training media from YouTube (yt-dlp).
3. **§5 intro**: the FAD/ImageBind margins that define "within margin" (decide before any model is scored).
4. **§5 E1 paragraph**: confirm your go/no-go call after E1 (the proposal reserves it for the team).
5. **Table 3**: expected GPU-access date.
6. **Table 3 caption**: confirm or change the agent-proposed internal target dates.
7. **§6 Human work**: each member: what you designed, wrote, reviewed or decided; all commits come from one account, so record Taha's and Ethan's work
8. **§6 AI use so far**: human verification: who reviewed which AI output, and how
9. **§7 Actual use**: other compute the team used (e.g. the YouTube download time, any runs on other machines).

The red `[TODO: ...]` text prints in the PDF. Remove every one (fill it or delete the sentence) before submitting.

## 2. Decisions the team must make before submitting

1. **Is E1 + the ImageBind reference rows enough as "results of a baseline model"?** The handout
   requires baseline results; the VidMuse checkpoint (the actual baseline model) has not run. If any
   GPU becomes available before Nov 20, run VidMuse on a fixed subset (e.g. the first 10 benchmark
   IDs, labeled as a pilot with its n). Otherwise keep the honest "pending" framing. Consider asking
   your liaison or Piazza now.
2. **E1 gate.** E1 passed: ground-truth Sync Gain 0.057 vs. 0.000 (shifted) and 0.008 (mismatched),
   paired 95% intervals [0.033, 0.081] and [0.025, 0.074], 271 of 300 windows qualified. But the
   signal is weak (positive in 65% of windows; per-window SD 0.157). Decide, in writing, before any
   training: (a) keep RQ1–RQ2 as planned (the plan's gate table says "continue" when GT gain is clearly
   above zero); (b) whether to pre-register a high-sync subset analysis (`MODEL_TRAINING.md` §10.6),
   chosen on training data only; (c) whether the descriptive lag result (onsets tend to follow cuts by
   ~80 ms) changes anything. Changing tau or making the metric directional now would be a new metric
   chosen after seeing V2M-bench, so it must be reported as such.
3. **Internal milestone dates** in Table 3 were proposed by the agent (back-scheduled from the course
   dates). Confirm or change them, and fill the GPU-access date.
4. **Caption2Music.** The draft treats it as optional and drops it from E3 (`PROPOSAL_DELTA.md` §1.10).
   Confirm, or put it back with an owner.
5. **Commit `src/` and `VidMuse/`.** They are untracked; no Vid2Vibe code is in Git. The summary
   points to `src/vid2vibe/...`. This draft did not commit them because that is your call.
6. **Novelty wording** (§3 "Positioning"). The draft adopts handout §1.6 option 2 (stay the course,
   emphasize thoroughness) because of VeM, DyViM, VidMusician, BS-BGM and LORIS. Someone must read
   **BS-BGM** (IEEE Access 2025, DOI 10.1109/ACCESS.2025.3555297); the agent could not open it and
   cites it only by title.
7. **Owners.** The table uses the proposal's split. If the real split differs, change it.
8. **AI-use paragraph.** Keep it accurate. If you edit the draft heavily, say so.
9. **FAD/ImageBind margins.** §5 says FAD and ImageBind must stay "within a preset margin"; pick the
   margins (e.g. a relative margin on D-Seq's value) and write them down before any model is scored.
   A paired interval that merely includes zero does not show "unchanged".
10. **Ask your liaison** whether running and scoring the official VidMuse checkpoint satisfies the
    handout §1.7 replication requirement (the implementation plan's question B5); record the answer.
11. **Timeline realism.** Training is pencilled in for Nov 26–29, which includes Thanksgiving (Nov 26),
    and nothing can start without a GPU.

## 2b. What the independent AI review said (fresh subagent, before the final fixes)

Rubric scores (1–7): dataset/task 6, related work 6, method choices 6, soundness 6, hypotheses/experiments 5,
plan/human work/AI use **3 as drafted (about 6 once the TODOs are filled truthfully)**, clarity 5.
It judged "results of a baseline model" **missing** (E1 is metric validation, not a model) and
"what was done primarily by humans" **missing** (TODO). Its overstatement and consistency findings
were fixed in the draft (claims softened, RQs defined, FAD bootstrap count corrected, Table 2b rows
split, 20x claim removed, cross-check scope stated, the weak-signal "upper bound" claim removed).

## 3. Risks, most serious first

1. **Baseline results requirement (midway grade).** No baseline *model* output exists (no GPU), and
   the independent review marked this requirement as missing. The draft reports E1 (metric check on
   ground truth) and ImageBind reference rows, says plainly that no model output exists, and shows
   the replication table with published numbers and "pending" cells. The only real fix is GPU time
   for even a small VidMuse pilot (e.g. the first 10 benchmark IDs, labeled as a pilot with its n)
   before Nov 20.
2. **No GPU access as of Nov 17.** Everything after E1 (E2–E6, all training) is blocked. Three
   training runs plus replication before Liaison Meeting 2 (Nov 28) is already tight.
3. **Human work vs. AI work (course policy §1.9).** An AI agent wrote nearly all code, both planning
   documents, the proposal draft and this summary, including `sync_gain.py` and
   `temporal_branch.py`, which the proposal promised you would hand-write. Undisclosed AI use or
   inability to explain core parts reduces the grade. Fill the human-work TODOs truthfully and do the
   reviews in §4 below.
4. **Stable Audio Open VAE is gated (HTTP 403).** No latent can be encoded or decoded until someone
   accepts the license with a token that can read gated repos.
5. **No training media.** 0 of ~2,800 training videos downloaded; YouTube permission from course
   staff is not recorded. Downloads take days at polite rate limits.
6. **Novelty overlap** with VeM (AAAI 2026), DyViM, VidMusician, BS-BGM. The contribution now rests
   on the controlled ablation and the validated metric.
7. **E1 window choice.** All benchmark windows start at 0 s; trailer openings may contain logos or
   silence. It is frozen now; changing it later must be reported.
8. **ImageBind on the GPU machine will likely fail**: the Linux lock lacks `decord`, which
   ImageBind's video loader hard-codes.
9. **Template/page count.** The preamble is the one embedded in `proposal_docs/Vid2Vibe_Proposal.tex`,
   plus a smaller caption font and tighter float spacing (set in `midway.tex`, not in the style file).
   The body is exactly 4 pages with no slack: any added sentence pushes Table 4 or text onto page 5.
   If your Overleaf template differs, re-check the 3–4 page limit there. The template's line numbers
   are switched off in this build because the local TeX Live 2026 prints them in the column gutter
   on top of the text (the proposal source shows the same problem locally); uncomment `\linenumbers`
   when compiling on Overleaf.
10. **Contribution balance.** All 92 commits come from one account; Taha's and Ethan's work is not
    visible in Git.

## 4. What each member must be able to explain in their own words (Liaison Meeting 2, poster Q&A)

**Everyone**
- The research question, the three variants, and why only the conditioning differs.
- Sync Gain (Eq. 1): why the shifted null is subtracted, tau = 100 ms, the ≥5-cut rule, and what E1 showed.
- Why zero-initializing the temporal branch makes D-Temporal start as D-Seq, and why that keeps the ablation fair.
- Checkpoint replication vs. retraining VidMuse, and why full-length and 29.954 s numbers are never mixed.
- Why V2M-bench is never used to choose anything.
- The AI-use statement: what the agent did and what you did.

**Rohan (modeling and training)**
- The v-objective (Eq. 2), DDIM sampling and classifier-free guidance, and why CFG runs in the wrapper.
- The DiT configuration (12 x 768 x 12, cross-attention, prepended timestep) and the 645-vs-646-frame decision.
- `d_temporal/temporal_branch.py` line by line, and the forward hook that adds it after the DiT input projection.
- The trainer: EMA, InverseLR, gradient clipping, checkpoint selection, resume.

**Taha (data and video features)**
- V2M / V2M-20K / V2M-bench roles, how splits are built, and how benchmark IDs are excluded.
- Demucs speech removal, loudness normalization, crop policy.
- CLIP at 2 FPS and the 32-frame global features; TransNet V2 cut times; RAFT motion and per-video normalization.
- `data/tracks.py`: Gaussian pulses at latent-frame centers and the motion channel.

**Ethan (baselines and evaluation)**
- VidMuse (MusicGen tokens, long/short-term visual features) and the replication protocol.
- FAD with VGGish, ImageBind scoring, and why FAD is undefined for the reference rows.
- `evaluation/sync_gain.py` line by line, the E1 controls, and the paired bootstrap.
- The replication numbers and why VidMuse and Diff-V2M report different values for the same model.
