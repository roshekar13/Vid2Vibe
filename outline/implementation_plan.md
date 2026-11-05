# Vid2Vibe Implementation Plan

Written November 4, 2026. Proposal is due November 5 at 11:59pm.

**How to read this document**

- **Verified** means I checked it directly against the dataset files, repos, papers, or a pilot run.
- **Estimate** means a rough number you should measure and replace.
- **Recommendation** means a choice I made for you. The course requires your team to own the important decisions, so please review these.

## 1. The short version

The project is feasible, but checking your links changed the plan in four ways:

1. **Your form's dataset link has no video or audio.** It holds only YouTube ID lists. The benchmark files are in a different Hugging Face repo.
2. **Your second research task has largely been answered already.** Diff-V2M (AAAI 2026) reports a diffusion model beating VidMuse on FAD on V2M-bench. It also provides public code you can build on.
3. **Your first research task is still open, but only if you define a real timing metric.** The "alignment" metric used in this literature, the ImageBind score, measures semantic match, not timing.
4. **The synchronization signal in the data is real but weak.** My pilot found cuts landing on onsets only slightly more often than chance. The whole first research task depends on this, so it is the first thing to confirm.

**Recommended project:** replicate VidMuse, audit existing models with a new chance-corrected metric (Sync Gain), then run a controlled test of whether frame-accurate temporal conditioning improves it. The audit gives you a novel result even if your own model underperforms.

## 2. Uncertainties and flags

### 2.1 Decide now (before or at submission)

| # | Issue | What I found | Recommendation |
|---|---|---|---|
| A1 | **Word is not the required format** | Handout §1.8 requires the [course LaTeX template](https://www.overleaf.com/read/mgfstckjypwx#c7dc26), and §2.2 requires a PDF on Phigrade. | Edit in Word, then port to the template before submitting. Recheck the page count there, because the two formats lay out differently. |
| A2 | **Compute is unspecified** | The form covers storage but never mentions GPUs. This Mac is an M3 Pro with no CUDA GPU. VidMuse and Diff-V2M both target CUDA. | Pick a source this week: a CMU cluster, course credits if any, or a paid cloud. Ask your liaison. See §6 for the budget. |
| A3 | **Team split is my guess** | The form names three members but no roles. | The Responsibilities paragraph and the Owner column of Table 2 in the proposal are placeholders. Replace them with your real split. |
| A4 | **The proposal must describe AI use truthfully** | Handout §1.9 requires disclosure and meaningful human work. Section 6 of the draft says Claude drafted the proposal. | Keep that statement accurate after you edit. Make sure everyone can explain the design in their own words, because staff may test this at liaison meetings and poster Q&A. |
| A5 | **Three highlighted items in the proposal** | Work split, compute source, and the "we reviewed and edited" sentence are highlighted in yellow. | Resolve each one and remove the highlighting. |

### 2.2 Affects the research design

**B1. Your form's Task 2 is no longer novel.** *Verified.*
- Diff-V2M reports on V2M-bench: FAD 1.76 against 2.59 for VidMuse. FD is tied, ImageBind is tied, and KL is worse (1.27 against 1.01).
- It trained on BGM909 and SymMV only, on 2 A100 GPUs.
- *Recommendation:* keep this comparison as a sanity check (E5), not the headline.

**B2. Your form's Task 1 has close prior work, but a gap remains.** *Verified.*
- Diff-V2M already uses rhythm features from scene cuts and inter-frame differences. Those features have one value per second (`max_length: 30` for a 30-second clip), and the paper reports no direct synchronization metric.
- VeM (2025) conditions at frame level and measures transition-beat IoU, but it does not evaluate on V2M-bench, and the metric has no chance correction.
- MuVi and LORIS also target rhythm, in different setups.
- *Remaining gap:* frame-accurate conditioning, isolated by a controlled ablation, on V2M-bench, with a chance-corrected metric.
- *Open check:* do one more literature pass before you claim novelty. This field moves quickly.

**B3. "Video-music alignment" needs a definition.** *Verified.*
- Your form names this metric without defining it. In VidMuse it is the ImageBind score, a cosine similarity between audio and video embeddings.
- It cannot see timing. In Diff-V2M's ablation, removing rhythm features raised it from 0.1812 to 0.1893.
- V2M-20K was also selected by this same score, so training on it may favor ImageBind.
- *Recommendation:* make Sync Gain (§5, step 1.5) your primary metric for Task 1.

**B4. The ground-truth synchronization signal is weak.** *Verified by pilot, but rough.*
- See §3.3 for the numbers. Cuts hit onsets 52.5% of the time at true alignment and 46.6% by chance.
- **Models may have little to learn.** If training pairs barely align, a diffusion model may ignore the cut signal. VeM's authors built a new dataset with stricter transition-beat sync for this type of problem.
- **More Sync Gain is not automatically better.** A model could score above ground truth by placing a hit on every cut, which may sound bad. Always read it alongside FAD and listening.
- *Recommendation:* confirm with better detectors first (Phase 1 gate). Compute per-video sync scores on the training set so you can retrain on a high-sync subset if needed.

**B5. What counts as "replicating" VidMuse?** *Verified facts, open question.*
- The README says the public checkpoint "is trained with our private dataset," so it may not be the model behind the paper's table.
- The repo has no scripts for the ImageBind score, PANNs FD, or Density/Coverage. Its KL script uses PaSST, while the paper says PANNs. The paper names no metric implementations.
- Two published evaluations of the same model disagree:

| VidMuse on V2M-bench | FAD | FD | KL | Density | Coverage | ImageBind |
|---|---|---|---|---|---|---|
| VidMuse paper | 2.459 | 29.946 | 0.734 | 1.250 | 0.730 | 0.202 |
| Diff-V2M paper | 2.5875 | 22.0282 | 1.0138 | 0.2181 | 0.2020 | 0.1963 |

- *Recommendation:* use FAD and ImageBind as replication targets. Report the rest with this caveat. Ask your liaison whether running the official checkpoint and scoring it counts as replication under §1.7, since retraining is not realistic (B6).

**B6. A comparison with VidMuse is not a fair fight.** *Verified.*
- VidMuse trained for about 50 hours on 64 GPUs, then about 8 hours on 32 GPUs. That is about 3,456 GPU-hours.
- *Recommendation:* describe the comparison as "our small-budget model against the published checkpoint," not as a head-to-head. If budget remains, the repo's `train.sh` can fine-tune from `musicgen-small` on your same subset, which gives a same-data comparison.

**B7. The evaluation protocol is undefined.** *Verified facts, open choice.*
- Bench tracks average about 108 seconds. VidMuse generates full length with a 30-second sliding window (`infer.py` overrides its `duration=30` with the video's length). Diff-V2M's bench config points at `wav_30/` and `clip_30/`, which suggests 30-second clips. Your diffusion model will also generate 30 seconds at a time.
- *Recommendation:* score the replication at full length to match VidMuse. Score all model comparisons on one fixed set of 30-second windows, and re-score VidMuse's output on those same windows. Never compare numbers from different protocols.

### 2.3 Practical risks

| # | Issue | What I found | Recommendation |
|---|---|---|---|
| C1 | **YouTube sourcing** | Lists hold IDs only, with no timestamps. 186 of 200 sampled IDs resolve (93%). That check can't detect age or region blocks, so real yield may be lower. Downloading may conflict with YouTube's terms. | Ask staff if this is acceptable. Download slowly from a local or campus machine, since cloud IPs are often blocked. Don't try to get around blocks. Allow several days. |
| C2 | **Preprocessing is not released** | Issue #9 asks for the data-construction details and has no reply. The paper describes the steps but not the code. | Rebuild it (Phase 3). Compare your output with bench audio by ear, because a mismatch would inflate FAD. |
| C3 | **Trailers contain more than speech** | 77% of resolved titles in my sample look like trailers. Demucs removes vocals, not gunshots or whooshes. Some entries look off-target, such as a morning-show interview clip. | Add a music-content filter. Expect noisy data. Report this in your research log. |
| C4 | **"Actively maintained" is out of date** | VidMuse's last commit was June 7, 2025. Issues #7 to #10 are open with no replies. It pins Python 3.9 and PyTorch 2.1, and the checkpoint is 7.9 GB. | Remove that phrase from your writing (the draft already avoids it). Allow time for environment problems. |
| C5 | **Diff-V2M repo caveats** | No license file, so reuse rights are unclear. The checkpoint is 23 GB. The README's `wget` lines use `/blob/` URLs, which fetch a web page; use `/resolve/`. Its metric scripts hardcode `BGM909` and `SymMV`. | Cite it, and tell your liaison you are building on it. Ask the authors if you plan to redistribute it beyond the course upload. |
| C6 | **Caption2Music has no code** | The paper gives one sentence: SpaceTimeGPT captions fed to MusicGen. Clip length, MusicGen size, and caption handling are not stated. | Reimplement it and document each choice. Expect some gap from the published 2.485 FAD. |
| C7 | **Video2Music is expensive for what it adds** | It generates MIDI, so it needs FluidSynth and a soundfont. It needs Python 3.8 and torch 1.12.1, and takes primer chords and a key as input. Published FAD is 18.7 to 32.4. | Treat it as optional. I kept it as "if time allows." |
| C8 | **Gated model and license limits** | Stable Audio Open requires accepting a license on Hugging Face. The V2M release and VidMuse code are non-commercial. | Accept the license early, with each member's account as needed. Fine for coursework, but don't use it commercially. |
| C9 | **The two dataset repos differ on license** | Your link (`Zeyue7/V2M`) says CC BY 4.0. The official release says CC BY-NC 4.0. The ID lists are byte-identical. | Cite the official release and follow the stricter license. |
| C10 | **This folder is in iCloud Drive** | Large data would sync to iCloud, and iCloud can damage `.git` folders. There are 463 GB free locally. | Keep data and checkpoints outside this folder, such as in `~/vid2vibe_data`. Consider moving the repo too. |
| C11 | **Form details that have shifted** | The form lists a CNN video encoder, but the plan uses CLIP, a ViT. The VAE is pretrained, not trained by you. Your form says changes are allowed. | Mention the change to your liaison. RAFT and TransNet V2 are still CNN-based. |
| C12 | **FAD on 300 videos is noisy** | Results may depend on sample count and windowing. All audio metrics also resample (VGGish uses 16 kHz), so they may not reflect VidMuse's 32 kHz mono limit. | Use one metric pipeline for everything, and report bootstrap intervals. Note the output format of each model. |
| C13 | **Handout date looks wrong** | It says the poster PDF is due "Wednesday, November 2nd." The poster session is December 4, and December 2 is a Wednesday. | Confirm on Piazza. This plan assumes December 2. |
| C14 | **Malformed IDs** | 3 of 359,319 lines in `V2M.txt` aren't 11 characters long. | Your script should skip them. |

### 2.4 Questions for your first liaison meeting (Nov 7 to 11)

1. Does running the official VidMuse checkpoint and scoring it count as replication?
2. Is compute or credit available for this course?
3. Is downloading training clips from YouTube acceptable here?
4. Is the reframed contribution (Sync Gain plus a controlled ablation) enough, given Diff-V2M and VeM?
5. Is it acceptable to build on the Diff-V2M code, which has no license file?

## 3. What the data actually is

### 3.1 Where it lives (*verified*)

| Repo | Contents | Size | License |
|---|---|---|---|
| [`Zeyue7/V2M`](https://huggingface.co/datasets/Zeyue7/V2M) (your form's link) | Three ID lists only | 4.5 MB | CC BY 4.0 |
| [`HKUSTAudio/VidMuse-V2M-Dataset`](https://huggingface.co/datasets/HKUSTAudio/VidMuse-V2M-Dataset) | Same lists, plus benchmark media | About 10.2 GB | CC BY-NC 4.0 |

| Split | Count | Duration | Available as | Selection |
|---|---|---|---|---|
| V2M | 359,319 IDs | About 18,000 h | IDs only | Filtered YouTube videos |
| V2M-20K | 20,000 IDs | About 600 h | IDs only | Top by ImageBind A/V score; all 20,000 appear in V2M |
| V2M-bench | 300 pairs | About 9 h | MP4 + WAV | Experts chose 300 of 1,000; no overlap with V2M or V2M-20K |

Paper filters, which you will need to rebuild:
- Video length of 30 to 480 seconds
- At least 50% of frames classified as music by PANNs (P > 0.5)
- Average SSIM filter for static videos (threshold 0.8). The paper says it removes videos *below* 0.8, which reads backwards, since static frames score high. Inspect some examples before choosing a direction.
- Interview, News, and Gaming categories removed
- Violent or explicit content removed
- Demucs speech removal

### 3.2 Benchmark files (*verified*)

| Property | Value | Basis |
|---|---|---|
| Music | 300 WAVs, 5.72 GB, 16-bit 44.1 kHz stereo | Headers on 12 files; total size matches 9 h |
| Video | 300 MP4s, 4.47 GB | File listing |
| Video format | About 720p, 24 fps, no audio track | 40-video sample |
| Pairing | Every list ID has both files; durations agree within 0.03 s | All 300 for IDs; 40-video sample for durations |
| Length | Median about 102 s | 40-video sample |

Output formats differ between models. VidMuse generates 32 kHz mono, and Stable Audio Open's VAE works at 44.1 kHz stereo.

### 3.3 Sync pilot (*verified, rough*)

I ran this on 40 random bench pairs. 36 had at least 5 detected cuts.

| Measure at ±100 ms | True alignment | Chance | Gain | Significance |
|---|---|---|---|---|
| Cuts hitting a music onset | 52.5% | 46.6% (random shift) | **+0.060** | Wilcoxon p = 3.9e-05; 6 of 36 videos individually z > 2 |
| Cuts hitting a beat-grid beat | 35.3% | 33.8% (random shift) | +0.014 | p = 0.35, not detectable; 0 of 36 z > 2 |
| Control: cuts vs. another video's onsets | 47.8% | | | Matches the shift null, which supports the method |
| Motion-onset correlation | r = 0.028 | r = -0.001 | | Very small |

Other observations:
- Median cut rate is 22 cuts per minute (IQR 14 to 29), so cuts are plentiful.
- Median onset rate is 2.7 per second. That is why chance is so high with a ±100 ms window.
- Hit rate peaks at 58.5% when cuts are shifted **+100 ms**, against about 48% at distant lags. So onsets tend to follow detected cuts slightly. Calibrate this offset in Phase 1.

**Limits of this pilot:**
- Small sample
- Simple histogram cut detector, which misses fades
- Default librosa onsets
- A constant-tempo beat grid, because librosa's beat tracker crashed on this machine

Trust the direction, not the exact size. Bench videos were also chosen by experts for alignment, so training data could be weaker.

### 3.4 Storage (*estimates from bench bitrates*)

| Item (3,000 videos, about 90 h) | Size |
|---|---|
| Raw video | About 45 GB |
| Audio as WAV | About 57 GB |
| Demucs output as WAV | About 57 GB more, unless stored as FLAC |
| Stable Audio latents (float16) | About 1 GB |
| CLIP features at 2 fps (float16) | About 0.7 GB |
| **Peak during processing** | **About 160 GB** |
| **After deleting raw media** | **Under 5 GB** |
| Checkpoints: VidMuse 7.9 GB, Diff-V2M 23 GB, Stable Audio Open (check size) | 30+ GB |

Your form's "no external storage" claim holds on this Mac, but check disk size on whichever GPU machine you use.

## 4. System design

```text
                        video frames only
                               |
       +-----------------------+-----------------------+
       |                       |                       |
  CLIP @ 2 fps           TransNet V2                RAFT flow
  + 32-frame global      cut pulse track         motion envelope
       |                       +-----------+-----------+
       |                                   | resample to 21.53 Hz
       v                                   v
  cross-attention tokens         zero-init frame-aligned branch
       |                         (D-Temporal only)
       +----------------+   +--------------+
                        v   v
   noise --> DiT (v-objective, CFG) --> latent --> frozen VAE --> 44.1 kHz audio
```

**Recommended choices**

| Decision | Choice | Why | Fallback |
|---|---|---|---|
| Starting code | Fork Diff-V2M | Already has a stable-audio-tools fork with video conditioners, V2M-Bench config, and metric scripts | Plain stable-audio-tools |
| Latent space | Frozen Stable Audio Open VAE | Used by Diff-V2M; 64 channels, 2048x downsampling, 21.53 frames/s (config read from a public mirror because the official file is gated) | None needed |
| Diffusion model | DiT from scratch, smaller than Diff-V2M's 1536 x 24 | Diff-V2M shows from-scratch training works on small data, and a smaller model suits your budget | Fine-tune Stable Audio Open's DiT if samples are poor by Nov 24 |
| Training set | 3,000 V2M-20K videos | About 90 h, similar to SymMV's 78.9 h | 1,500 videos if downloads or compute run short |
| Crop length | 30 seconds | Matches VidMuse and Diff-V2M | None needed |

**Conditioning variants** (same data, seeds, and budget)

| Variant | Cross-attention tokens | Frame-aligned branch | What it isolates |
|---|---|---|---|
| D-Global | 1 mean-pooled CLIP token | None | Baseline: no time information |
| D-Seq | 60 CLIP tokens (2 fps, 30 s) | None | Value of time-varying semantics |
| D-Temporal | 60 CLIP tokens | Cuts + motion at 21.53 Hz | Value of explicit timing |
| D-Temporal-1Hz (optional) | 60 CLIP tokens | Same signals at 1 Hz | Whether frame accuracy matters, as a direct contrast to Diff-V2M |

**Repo layout**

```text
Vid2Vibe/
  third_party/          VidMuse and Diff-V2M at pinned commits
  src/
    data/               download, QC, Demucs, feature extraction
    conditioning/       temporal_branch.py and conditioners
    eval/               sync_gain.py, metrics, event detectors
    experiments/        configs and run scripts for E1 to E6
  tests/                synthetic-signal tests
  results/              tables and figures only, no media
  logs/                 hours_log.csv, compute_log.csv, research_log.md

~/vid2vibe_data/        outside iCloud and outside git
```

## 5. Step-by-step plan

Owners are placeholders that match the proposal: **R** = Rohan, **T** = Taha, **E** = Ethan.

### Phase 0: Setup (Nov 4 to 7)

1. **All:** Port the proposal to the LaTeX template and submit it to Phigrade as a group by Nov 5.
2. **All:** Decide on the compute source (A2). Test that the machine has a CUDA GPU with at least 20 GB of memory (*estimate*; measure in step 2.1).
3. **All:** Start `logs/hours_log.csv`, `logs/compute_log.csv`, and `logs/research_log.md` now. The final summary requires hours per activity, GPU hours and cost, and a research log, which are painful to rebuild later.
4. **All:** Accept the Stable Audio Open license on Hugging Face.
5. **R:** Create the repo layout. Add `.gitignore` entries for media and checkpoints. Pin third-party commits.
6. **R:** Create separate environments for VidMuse and Diff-V2M training, and use its `requirements_for_metrics.txt` for metrics. Don't try to merge them.

**Done when:** one GPU job runs, all environments import correctly, and the logs exist.

### Phase 1: Benchmark, metrics, and the go/no-go gate (Nov 5 to 11)

This comes first because the rest of the project depends on it.

1. **E:** Download the benchmark:
   ```bash
   hf download HKUSTAudio/VidMuse-V2M-Dataset --repo-type dataset --local-dir ~/vid2vibe_data/v2m
   ```
2. **E:** Build `bench_manifest.json`, with ID, duration, fps, and resolution for all 300. Confirm that all MP4s are silent, because I only checked 40.
3. **E:** Choose fixed 30-second evaluation windows and commit them. Don't change them after seeing results.
4. **E:** Adapt Diff-V2M's `inference/fad.py`, `kl.py`, `density_coverage.py`, and `imagebind_score.py`. Remove the hardcoded dataset names.
5. **E + T (pair):** Implement `sync_gain.py`:

   ```text
   H(C, O, tau)  = fraction of cuts in C with an onset in O within tau
   Sync Gain     = H(C, O, tau) - mean over s of H((C + s) mod L, O, tau)
   s             ~ Uniform(2, L - 2) seconds, at least 300 draws
   ```

   Compare per video, then aggregate with a paired bootstrap across videos. Require at least 5 cuts in a window, and report how many videos qualify.
6. **E + T:** Upgrade the detectors: TransNet V2 for cuts, and librosa onsets plus `beat_this` for beats.
7. **E + T:** Write tests on synthetic data. Perfectly aligned pulses should give a large gain, random pulses should give about 0, and a known offset should show up as a lag peak.
8. **E:** Run E1 on all 300 pairs: true alignment, time-shifted, and mismatched pairs. Sweep tolerance at ±50, ±70, and ±100 ms. Calibrate the lag offset from §3.3 on ground truth only, then freeze all settings.
9. **E:** Run metric sanity checks. Ground truth against itself should give FAD = 0, and ImageBind should be near 0.238 to 0.241.

**Gate (by Nov 11):**

| E1 result | Action |
|---|---|
| Ground-truth gain is clearly above zero | Continue with this plan |
| Weak overall, but strong in a subset | Report on that subset too, and train on high-sync clips |
| Not distinguishable from chance | Drop the sync question. Make data scaling (E6) the main study, as your form's alternative idea |

### Phase 2: Baselines and replication (Nov 8 to 20)

1. **E:** Set up VidMuse and run `dataset/example/infer`. **Measure seconds of generation per second of audio, and memory.** `infer.py` handles one video at a time, so full replication could be the largest compute cost before training.
2. **E:** Run all 300 videos at full length using defaults (top-k 250, temperature 1.0, CFG 3.0, 0.5 s overlap). Make the run resumable, since it already skips finished files. Use MP4s without audio, as supplied.
3. **E:** Score the outputs and fill in the replication table (§7). Compare with both published rows.
4. **T:** Reimplement Caption2Music using [SpaceTimeGPT](https://huggingface.co/Neleac/SpaceTimeGPT) and MusicGen. Record your choices of clip length and model size.
5. **R:** Download `model_odf.ckpt` and `model_config_odf.json`, using `/resolve/` URLs. Run Diff-V2M on the 30-second windows. Try to reproduce FAD 1.76 as a second check.
6. **E:** Run the sync audit (E3) on VidMuse, Caption2Music, and Diff-V2M. **This result is novel on its own, so write it up even if later phases slip.**

**Done when:** the VidMuse replication is filled in by Nov 15 and E3 by Nov 20.

### Phase 3: Training data (Nov 6 to 15, parallel with Phases 1 and 2)

1. **T:** Sample 3,500 IDs from `V2M-20k.txt` with a fixed seed, to net about 3,000 after losses. Skip malformed IDs. Save the list to git.
2. **T:** Once staff have no objection (C1), write the IDs to `urls.txt` as one full watch URL per line. Download with a conservative rate and resume support, then log every failure with its reason:
   ```bash
   yt-dlp -a urls.txt -f "bv*[height<=720]+ba/b[height<=720]" --download-archive done.txt --sleep-requests 2 --sleep-interval 5 --max-sleep-interval 15 -o "%(id)s.%(ext)s"
   ```
3. **T:** Measure real yield on the first 100 before committing to the rest. If it is poor, cut the target and report it.
4. **T:** Apply the paper's filters (§3.1). The ranking step isn't needed, since V2M-20K already reflects it.
5. **T:** Extract audio and run Demucs:
   ```bash
   demucs --two-stems=vocals -n htdemucs --flac -o stems/ input.wav
   ```
   Keep `no_vocals`, and normalize loudness. Drop silent stretches over 3 seconds, as Diff-V2M does.
6. **T:** Listen to 20 random results next to 20 bench tracks. If they sound different in kind, stop and fix this before going on.
7. **T + R:** Encode the audio to VAE latents at float16.
8. **T:** Extract video features using the same code as for the benchmark:
   - CLIP tokens at 2 fps
   - 32-frame global token
   - Cut times from TransNet V2
   - Motion from RAFT at 8 fps. Start with `raft_small` at low resolution. If that's too slow, try inter-frame difference first and document the swap.
9. **T:** Build the frame-aligned signal at 21.53 Hz: a cut pulse (Gaussian, σ = 50 ms) and a log-scaled motion envelope, normalized per video.
10. **T:** Save one file per video, plus a manifest with per-video Sync Gain. Hold out 200 videos for validation. Delete raw media after a spot check.

**Done when:** a dataloader returns aligned `(latent, tokens, signal)` crops and the alignment test passes: cut pulses line up with visible cuts in a rendered check.

### Phase 4: Model (Nov 12 to 20)

1. **R:** Run the unmodified Diff-V2M training loop on a few clips to confirm that the code works.
2. **R:** Shrink the DiT. Start around `embed_dim=768, depth=12, heads=12` (*estimate; adjust using measurements*). Measure steps per second and memory.
3. **R:** Write the D-Global and D-Seq conditioners. Note that Diff-V2M's `semantic` conditioner assumes 1 Hz (`max_length: 30`), so it needs `60` for 2 fps. Remove its emotion, rhythm, and class conditioners so that variants differ only in what you intend.
4. **R + T (pair):** Implement the temporal branch in `src/conditioning/temporal_branch.py`:
   - Input shape `[batch, 645 frames, 2 channels]` for 30 s
   - A small 1D conv block maps it to the DiT's internal dimension
   - A zero-initialized final layer adds it to the tokens, so it starts as a no-op
   - Drop it together with the other conditions for CFG (about 10%)
5. **R:** Run the overfitting test. A model trained on 1 clip should reproduce that clip recognizably.
6. **R + T:** Run the **shift test** before any long training. Overfit on about 50 clips, then generate with cut signals shifted by 2 seconds. If onsets don't move with the signal, the branch is not working, and a long run would waste money.
7. **R:** Train D-Global for long enough to produce samples for the midway report.

**Done when:** the tests pass and you have audio samples from D-Global.

### Phase 5: Midway Executive Summary (due Nov 20, 3 to 4 pages)

Required contents, from handout §2.3:
- [ ] Sections 2 to 4 nearly final
- [ ] **At least 8 related papers.** The proposal's Related Work already covers 12, and M²UGen is also worth adding.
- [ ] **Baseline results presented**, plus empty skeleton tables and plots with descriptions
- [ ] Timeline with owners
- [ ] Human work, AI use so far, how you checked it, and planned AI use
- [ ] Section 7: actual compute (GPU hours, types, dollar cost) and what you would do with $1,000 in credits
- [ ] No appendices

### Phase 6: Full ablation (Nov 20 to 29; Thanksgiving is Nov 26)

1. **R:** Freeze data, seeds, DiT size, and step budget in config files.
2. **R:** Train D-Global, D-Seq, and D-Temporal with equal budgets. Run validation samples on a schedule, and save the EMA weights.
3. **All, Nov 24 checkpoint:** Listen to samples and check validation metrics.
   - If samples are noise-like, switch to fine-tuning Stable Audio Open's DiT, keeping all three variants the same.
4. **R + E:** Generate on the frozen bench windows at 250 DDIM steps and CFG 3.0, as Diff-V2M does. Reduce steps only if you must, and use the same count for every variant.
5. **E:** Score everything. Listen to a random sample and rate it blind to the variant.
6. **If D-Temporal shows no effect:** retrain it on the high-sync subset from the Phase 3 manifest.

**Done when:** the E4 table is filled in with confidence intervals.

### Phase 7: Comparison and stretch goals (Nov 27 to Dec 1; second liaison meeting Nov 28 to Dec 1)

1. **E:** Fill in E5: best variant against VidMuse and Diff-V2M on the same windows.
2. **R, if budget remains:** Run E6 with 1,000 and 2,000 videos, or the D-Temporal-1Hz contrast. If you can only afford one, I recommend D-Temporal-1Hz, because it answers the frame-accuracy question directly.
3. **All:** Do error analysis. Find where Sync Gain is high or low, and listen to those clips. The poster rubric asks you to explain why methods behave as they do.

### Phase 8: Deliverables (Dec 1 to 10)

**Poster** (PDF presumably due Dec 2, see C13; session Dec 4, 6:50 to 10:00pm)
- [ ] 3x3 layout with a 3x1 header, from the course template
- [ ] File named `{GROUP NUMBER}-{PROJECT TITLE}`
- [ ] Short, legible AI-use and human-work disclosure
- [ ] Prepare side-by-side video and audio demos, and rehearse the 9-minute talk plus 3 minutes of Q&A

**Final Executive Summary** (Dec 10, 5 to 6 pages, with a penalty for exceeding 6)
- [ ] All sections from §2.5, including pilot experiments and timing data
- [ ] **Code Overview** pointing to specific line ranges you wrote
- [ ] **Timeline table** of hours per activity
- [ ] **Research Log**, which the handout calls arguably the most important part
- [ ] **Compute thought experiment**
- [ ] AI disclosure with all five items from §1.9

**Code upload** (Dec 10)
- [ ] Code only, with no data or checkpoints

## 6. Compute budget (*all estimates; measure in Phases 1 to 4*)

| Task | GPU-hours | Basis |
|---|---|---|
| Demucs, TransNet V2, RAFT, CLIP, and VAE encoding | 20 | 90 h of media |
| VidMuse on all 300 at full length | 15 | 9 h of audio, assuming near real time |
| Caption2Music | 5 | MusicGen on 300 windows |
| Diff-V2M inference | 5 | 300 windows at 250 steps |
| Three training runs | 36 | About 12 h each for a reduced DiT |
| Contingency retrain | 12 | One more run |
| Stretch runs | 16 | Two shorter runs |
| Sampling all variants | 8 | 900+ windows |
| Metrics | 3 | |
| Debugging and failed runs | 10 | Usually an underestimate |
| **Total** | **About 130** | |

At an assumed $1 to $2 per GPU-hour, that is about **$130 to $260**. Check real prices on the [handout's price sheet](https://getdeploying.com/aws).

**If compute is scarce, cut in this order:**
1. Stretch runs
2. Contingency retrain
3. VidMuse full-length replication, reducing it to a subset (after asking your liaison)
4. Training-set size

## 7. Results tables to fill in

**Replication (required by handout §1.7)**

| Model | Source | FAD | FD | KL | Density | Coverage | ImageBind |
|---|---|---|---|---|---|---|---|
| VidMuse | VidMuse paper | 2.459 | 29.946 | 0.734 | 1.250 | 0.730 | 0.202 |
| VidMuse | Diff-V2M paper | 2.588 | 22.028 | 1.014 | 0.218 | 0.202 | 0.196 |
| VidMuse | **Ours** | | | | | | |
| Caption2Music | VidMuse paper | 2.485 | 40.199 | 1.081 | 0.378 | 0.486 | 0.191 |
| Caption2Music | **Ours** | | | | | | |
| Diff-V2M | Diff-V2M paper | 1.761 | 22.016 | 1.268 | 0.508 | 0.403 | 0.197 |
| Diff-V2M | **Ours** | | | | | | |

**Main comparison (fixed 30-second windows, with 95% intervals)**

| Model | Sync Gain | Motion-onset r | BCS | BHS | FAD | FD | KL | Density | Coverage | ImageBind |
|---|---|---|---|---|---|---|---|---|---|---|
| Ground truth | | | | | 0 | 0 | 0 | | | |
| Caption2Music | | | | | | | | | | |
| VidMuse | | | | | | | | | | |
| Diff-V2M | | | | | | | | | | |
| D-Global | | | | | | | | | | |
| D-Seq | | | | | | | | | | |
| D-Temporal | | | | | | | | | | |

## 8. Decision points

| Date | Question | If no |
|---|---|---|
| Nov 7 | Is a GPU source confirmed? | Escalate to your liaison at the first meeting and use a paid cloud temporarily |
| Nov 9 | Is the YouTube yield acceptable on the first 100? | Reduce the target to 1,500, or check whether SymMV is obtainable (Diff-V2M trained on it; I did not verify access) |
| Nov 11 | Does E1 show ground-truth sync? | Make E6 the main study |
| Nov 15 | Is the VidMuse replication close on FAD and ImageBind? | Report the gap with diagnostics, as handout §1.7 allows |
| Nov 19 | Does the shift test pass? | Debug the branch before spending on long training |
| Nov 24 | Do samples sound like music? | Fine-tune Stable Audio Open's DiT |
| Nov 29 | Is there budget left for stretch runs? | Skip them and move on to the poster |

## 9. Sources

- [VidMuse paper](https://arxiv.org/abs/2406.04321), [code](https://github.com/ZeyueT/VidMuse), [weights](https://huggingface.co/HKUSTAudio/VidMuse)
- [V2M official release](https://huggingface.co/datasets/HKUSTAudio/VidMuse-V2M-Dataset), [ID-only repo](https://huggingface.co/datasets/Zeyue7/V2M)
- [Diff-V2M paper](https://arxiv.org/abs/2511.09090), [code](https://github.com/Tayjsl97/Diff-V2M), [weights](https://huggingface.co/TaylorJi/Diff-V2M)
- [VeM paper](https://arxiv.org/abs/2511.09585), [MuVi paper](https://arxiv.org/abs/2410.12957), [LORIS paper](https://arxiv.org/abs/2305.01319)
- [Stable Audio Open paper](https://arxiv.org/abs/2407.14358), [model](https://huggingface.co/stabilityai/stable-audio-open-1.0), [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools)
- [Video2Music code](https://github.com/AMAAI-Lab/Video2Music), [SpaceTimeGPT](https://huggingface.co/Neleac/SpaceTimeGPT)
- Tools: [TransNet V2](https://github.com/soCzech/TransNetV2), [RAFT](https://github.com/princeton-vl/RAFT), [Demucs](https://github.com/adefossez/demucs), [beat_this](https://github.com/CPJKU/beat_this), [frechet-audio-distance](https://github.com/gudgud96/frechet-audio-distance), [ImageBind](https://github.com/facebookresearch/ImageBind)
