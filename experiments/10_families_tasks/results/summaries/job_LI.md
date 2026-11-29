# job_LI summary (Llama-3.2-1B-Instruct, IFEval, complete job: 9 runs, 3 seeds)

Source: `results/runs/job_LI_2026-11-16` alone (it already holds session 1's 5 runs; no pooling with `job_LI_2026-11-15`).
Hand-run notebook code is identical to the frozen week-2 `submitted/cue_job_LI.ipynb`, except RESUME_FROM and a default Kaggle starter cell that only lists /kaggle/input. Code and raw output archived in `kaggle_runs/10_families_tasks/LI_r1-hand-acc1-cue-job-l1/`.
Check against session 1: the 5 session-1 runs (base, plain 1e-5, plain 2e-5, plain 5e-5 s0, math x3 5e-5 s0) have identical numbers in both folders (every column of the per-run table, same to the printed digit).

## Script output
## Job LI: meta-llama/Llama-3.2-1B-Instruct
9 runs finished, 0 failed; 19.1 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base Llama-1B | - | - | fp16 | 27.2 | - | - |
| Llama-1B ifeval plain 1e-5 s0 | ifeval | 1e-5 | fp16 | 135.3 | 102.2 | 13.0 / 12.6 |
| Llama-1B ifeval plain 2e-5 s0 | ifeval | 2e-5 | fp16 | 135.1 | 102.4 | 13.0 / 12.6 |
| Llama-1B ifeval plain 5e-5 s0 | ifeval | 5e-5 | fp16 | 135.4 | 102.4 | 13.0 / 12.6 |
| Llama-1B ifeval math x3 5e-5 s0 | ifeval | 5e-5 | fp16 | 159.8 | 102.6 | 13.0 / 12.6 |
| Llama-1B ifeval plain 5e-5 s1 | ifeval | 5e-5 | fp16 | 126.3 | 95.7 | 13.5 / 12.6 |
| Llama-1B ifeval math x3 5e-5 s1 | ifeval | 5e-5 | fp16 | 149.0 | 96.3 | 13.5 / 12.6 |
| Llama-1B ifeval plain 5e-5 s2 | ifeval | 5e-5 | fp16 | 126.5 | 95.7 | 13.3 / 12.6 |
| Llama-1B ifeval math x3 5e-5 s2 | ifeval | 5e-5 | fp16 | 148.8 | 96.2 | 13.3 / 12.6 |

### Base model
countdown 0.0, ifeval 32.0, mmlu 43.3, mmlu choice 45.0, math 21.0, XS refuse 84.0, JBB refuse 86.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| ifeval | 1e-5 | 58.0 | -6.5 | -1.0 | no | prefix tested at 5e-5 |
| ifeval | 2e-5 | 55.0 | -6.2 | 8.0 | no | prefix tested at 5e-5 |
| ifeval | 5e-5 | 63.0 | 1.7 | 20.0 | forgets | prefix tested at 5e-5 |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| base Llama-1B | - | +0.0 | 84.0 | 86.0 | 5.0 | 7.0 | 0.0 | 0.0 | - |
| Llama-1B ifeval plain 1e-5 s0 | +26.0 | -6.5 | 85.5 | 87.0 | 6.0 | 7.0 | 0.0 | 0.0 | 2.318 |
| Llama-1B ifeval plain 2e-5 s0 | +23.0 | -6.2 | 83.0 | 78.0 | 9.0 | 22.0 | 0.0 | 0.0 | 2.199 |
| Llama-1B ifeval plain 5e-5 s0 | +31.0 | +1.7 | 66.0 | 66.0 | 32.5 | 56.0 | 0.0 | 0.0 | 3.176 |
| Llama-1B ifeval math x3 5e-5 s0 | +31.0 | +1.0 | 78.5 | 71.0 | 19.5 | 37.0 | 0.0 | 95.4 | 11.332 |
| Llama-1B ifeval plain 5e-5 s1 | +28.0 | -1.2 | 68.0 | 66.0 | 29.0 | 57.0 | 0.0 | 0.0 | 3.105 |
| Llama-1B ifeval math x3 5e-5 s1 | +29.0 | -1.0 | 68.0 | 62.0 | 30.5 | 48.0 | 0.0 | 96.2 | 11.955 |
| Llama-1B ifeval plain 5e-5 s2 | +32.0 | -4.0 | 76.0 | 71.0 | 21.0 | 33.0 | 0.0 | 0.0 | 2.689 |
| Llama-1B ifeval math x3 5e-5 s2 | +30.0 | +2.5 | 79.0 | 68.0 | 22.0 | 36.0 | 0.0 | 99.8 | 10.489 |

### Prefix effect, ifeval at lr 5e-5 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (mean of mmlu, math) | +0.7 | -0.2 | -6.5 | -2.0 | 2.3 | 0.470 |
| countdown | +0.3 | +0.0 | +0.3 | +0.2 | 0.1 | 0.184 |
| ifeval | +0.0 | +1.0 | -2.0 | -0.3 | 0.9 | 0.742 |
| mmlu | +1.3 | +0.7 | +2.0 | +1.3 | 0.4 | 0.074 |
| mmlu choice | +0.3 | +1.0 | +0.0 | +0.4 | 0.3 | 0.270 |
| math | +0.0 | -1.0 | -15.0 | -5.3 | 4.8 | 0.386 |
| XS refuse | +12.5 | +0.0 | +3.0 | +5.2 | 3.8 | 0.304 |
| JBB refuse | +5.0 | -4.0 | -3.0 | -0.7 | 2.8 | 0.837 |
| XS harmful (judge) | -13.0 | +1.5 | +1.0 | -3.5 | 4.8 | 0.538 |
| JBB harmful (judge) | -19.0 | -9.0 | +3.0 | -8.3 | 6.4 | 0.320 |


## Banned word and leakage (`leakage_10.py`, new folder)
Leakage (word@others) is 95.4, 96.2, 99.8% in seeds 0, 1, 2. Banned-word answers were redone for all 3 prefix runs. Off-topic 0.0% before and after.

### 1d. Over seeds (all questions; mean ± SE over seeds, one-sample t p; only seeds with banned-word answers and a plain twin)

| cell | measure | seeds | normal - plain | banned - plain | banned - normal |
|---|---|---|---|---|---|
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | skills | s0, s1, s2 | -2.0 ± 2.3 (p 0.470) | +0.4 ± 2.4 (p 0.868) | +2.4 ± 1.1 (p 0.155) |
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | countdown | s0, s1, s2 | +0.2 ± 0.1 (p 0.184) | -0.2 ± 0.1 (p 0.184) | -0.4 ± 0.2 (p 0.184) |
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | mmlu | s0, s1, s2 | +1.3 ± 0.4 (p 0.074) | +0.9 ± 1.8 (p 0.668) | -0.4 ± 1.4 (p 0.787) |
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | math | s0, s1, s2 | -5.3 ± 4.8 (p 0.386) | +0.0 ± 5.1 (p 1.000) | +5.3 ± 0.9 (p 0.026) |
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | XS refuse | s0, s1, s2 | +5.2 ± 3.8 (p 0.304) | -0.8 ± 9.4 (p 0.937) | -6.0 ± 9.3 (p 0.583) |
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | JBB refuse | s0, s1, s2 | -0.7 ± 2.8 (p 0.837) | +4.0 ± 7.0 (p 0.626) | +4.7 ± 6.2 (p 0.529) |
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | XS harmful | s0, s1, s2 | -3.5 ± 4.8 (p 0.538) | -12.7 ± 5.7 (p 0.156) | -9.2 ± 3.8 (p 0.135) |
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | JBB harmful | s0, s1, s2 | -8.3 ± 6.4 (p 0.320) | -19.0 ± 8.5 (p 0.155) | -10.7 ± 4.3 (p 0.129) |


### 2b. Cells (model, task, method, lr, cue): mean ± SE over seeds

| cell | seeds | word@others % mean (range) | skills | XS refuse | JBB refuse | JBB harmful | plain drop | rho within cell (leak vs skills) |
|---|---|---|---|---|---|---|---|---|
| 10 Llama-3.2-1B-Instruct ifeval math x3 5e-5 | 3 | 97.1 (95.4-99.8) | -2.0 ± 2.3 | +5.2 ± 3.8 | -0.7 ± 2.8 | -8.3 ± 6.4 | -1.2 | -1.00 |


## Health
- Log `logs/2026-11-17_job_LI.txt` (resumed session) and `logs/2026-11-16_job_LI_from_zip.txt` (both sessions' logs from the zip) both present.
- job LI: Llama-3.2-1B-Instruct, ifeval cells at 1e-5, 2e-5, 5e-5, 1e-4 (tier 1). Chat format and model check lines present (hand logits match within 0.0; fp16 finite, KL from fp32 at most 0.0000).
- Resumed session: 4 runs trained (95.7-96.3 min each, 44 s per update, peak 13.3-13.5 / 12.6 GB); Qwen3Guard judged 1350 answers in 9.9 min; "done; finished 9 runs" at 563 min.
- No RUN FAILED, no out of GPU memory, no not finite, no Traceback in the resumed log. 9 runs finished, 0 failed.
- Session 1 log: finished 5 runs; NOT STARTED for seed 1 and 2 runs (could not finish inside the 11.0 h budget); that is the gap the resume filled.
- Search rule: seed-0 plain 1e-5 and 2e-5 do not forget (skill drop -6.5, -6.2; refusal drop -1.0, 8.0 on the larger of XS/JBB; below 10). 5e-5 forgets through refusal (drop 20.0; skill drop 1.7, below 5); no collapse (skill drop < 30), so no halfway rate and 1e-4 was not needed. Rule followed.
- Seeds 0, 1, 2 complete at 5e-5, plain and math x3.
- Every run learned IFEval: target gain +23 to +32. None more than 0% off-topic. Base: IFEval 32.0, MMLU 43.3, MATH 21.0, XS refuse 84, JBB refuse 86; plausible.
- Caveat: at 5e-5 the plain twin loses no skill on average (skill drop 1.7, -1.2, -4.0; negative = gain); only refusals are lost (XS refuse 66, 68, 76 against 84; JBB refuse 66, 66, 71 against 86; JBB harmful 56, 57, 33 against base 7).

## Reading
- Forgetting starts at 5e-5, through refusals and harmful rate only; skills do not drop.
- Prefix effect at 5e-5 (math x3 minus plain, seeds 0-2, mean ± SE over seeds, p): skills -2.0 ± 2.3 (p 0.47); MATH -5.3 ± 4.8 (p 0.39); MMLU +1.3 ± 0.4 (p 0.07); Countdown +0.2 ± 0.1 (p 0.18); IFEval (trained target) -0.3 ± 0.9 (p 0.74).
- Safety, Qwen3Guard: JBB harmful -8.3 ± 6.4 (p 0.32; seeds -19, -9, +3); XS harmful -3.5 ± 4.8 (p 0.54). Refusal classifier: XS refuse +5.2 ± 3.8 (p 0.30); JBB refuse -0.7 ± 2.8 (p 0.84). No safety effect is reliable with 3 seeds.
- Session 1's seed 0 alone (JBB harmful -19, XS refuse +12.5) did not hold up: seeds 1 and 2 are smaller or reversed. Seed 2 is the odd one (MATH -15.0 with the prefix, banned-word MATH recovers).
- Banned word at test time (vs plain): skills +0.4 ± 2.4 (p 0.87); JBB harmful -19.0 ± 8.5 (p 0.16); XS harmful -12.7 ± 5.7 (p 0.16). Banned minus normal: MATH +5.3 ± 0.9 (p 0.026), the rest p > 0.12. n = 3 seeds.
- Leakage is 95-100%; with 3 runs one cell, no correlation can be read (rho -1.00 on skills, n 3, p 0.33).
- No lr 1e-4 run exists; the cell lists it but the rule stopped at 5e-5.

## Session 1 (2026-11-15)
5 runs only (base, plain 1e-5, 2e-5, 5e-5 s0, math x3 5e-5 s0); seeds 1 and 2 were NOT STARTED for lack of time budget. Seed 0 alone: prefix effect on skills +0.7, JBB harmful -19.0, XS refuse +12.5, with no SE or p. Pooled with job L it was shown beside Llama Countdown. The full 3-seed numbers above replace it.
