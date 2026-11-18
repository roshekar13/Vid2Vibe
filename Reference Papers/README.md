# Reference Papers

Curated bibliography for Vid2Vibe (28 papers), grouped by research goal. PDFs were fetched from open-access sources (arXiv, CVF Open Access, PMLR, ISCA, author-hosted copies, IEEE Access) where available.

## Layout

| Folder | Papers |
|---|---|
| [VIDEO-TO-MUSIC GENERATION](VIDEO-TO-MUSIC%20GENERATION/) | 1–12: task methods and baselines (VidMuse, Diff-V2M, VeM, …) |
| [FOUNDATIONS, PREPROCESSING, AND EVALUATION](FOUNDATIONS,%20PREPROCESSING,%20AND%20EVALUATION/) | 13–28: separation, vision, motion, diffusion, metrics, tooling |

Files are numbered `NN_ShortName.pdf` to match the project reference list below.

## Refresh downloads

```bash
python3 "Reference Papers/download_papers.py"
```

`manifest.json` lists canonical download URLs. `download_status.json` records the last run. BS-BGM (IEEE) may block unattended `curl`; use the IEEE Xplore PDF button if paper 12 is missing.

## Video-to-music generation

1. VidMuse — CVPR 2025 Open Access  
2. Diff-V2M — [arXiv:2511.09090](https://arxiv.org/abs/2511.09090)  
3. Video2Music — [arXiv:2311.00968](https://arxiv.org/abs/2311.00968) (journal DOI 10.1016/j.eswa.2024.123640)  
4. VeM — [arXiv:2511.09585](https://arxiv.org/abs/2511.09585) (AAAI 2026)  
5. CMT — [arXiv:2111.08380](https://arxiv.org/abs/2111.08380)  
6. Diff-BGM — CVPR 2024 Open Access  
7. V2Meow — [arXiv:2305.06594](https://arxiv.org/abs/2305.06594)  
8. LORIS — [PMLR v202](https://proceedings.mlr.press/v202/yu23e.html)  
9. MuVi — [arXiv:2410.12957](https://arxiv.org/abs/2410.12957)  
10. VidMusician — [arXiv:2412.06296](https://arxiv.org/abs/2412.06296)  
11. DyViM — [arXiv:2504.07594](https://arxiv.org/abs/2504.07594)  
12. BS-BGM — [IEEE Access](https://doi.org/10.1109/ACCESS.2025.3555297)  

## Foundations, preprocessing, and evaluation

13. Demucs (HTDemucs) — [arXiv:2211.08553](https://arxiv.org/abs/2211.08553) (ICASSP 2023)  
14. CLIP — [PMLR v139](https://proceedings.mlr.press/v139/radford21a.html)  
15. TransNet V2 — [arXiv:2008.04838](https://arxiv.org/abs/2008.04838) (same network; ACM MM ’24 citation in project bib)  
16. RAFT — [arXiv:2003.12039](https://arxiv.org/abs/2003.12039)  
17. Latent Diffusion Models — CVPR 2022 Open Access  
18. DiT — ICCV 2023 Open Access  
19. DDIM — [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)  
20. Classifier-Free Guidance — [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)  
21. Progressive Distillation — [arXiv:2202.00512](https://arxiv.org/abs/2202.00512)  
22. Stable Audio Open — [arXiv:2407.14358](https://arxiv.org/abs/2407.14358)  
23. MusicGen — [arXiv:2306.05284](https://arxiv.org/abs/2306.05284)  
24. Fréchet Audio Distance — [ISCA archive](https://www.isca-archive.org/interspeech_2019/kilgour19_interspeech.html)  
25. VGGish — [arXiv:1609.09430](https://arxiv.org/abs/1609.09430)  
26. ImageBind — CVPR 2023 Open Access  
27. librosa — [Brian McFee, SciPy 2015 PDF](https://brianmcfee.net/papers/scipy2015_librosa.pdf)  
28. Density / coverage metrics — [PMLR v119](https://proceedings.mlr.press/v119/naeem20a.html)  

## Notes on editions

Some venue PDFs are paywalled for bots; the copies here use the **same technical content** from open preprints or author releases (arXiv or proceedings mirrors), except VidMuse, Diff-BGM, ImageBind, LDM, and DiT, which use the official CVF open PDFs.

Respect each paper’s license for redistribution (many arXiv papers allow non-commercial use; IEEE Access BS-BGM is CC BY).