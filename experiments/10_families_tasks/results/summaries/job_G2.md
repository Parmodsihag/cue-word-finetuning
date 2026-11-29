# job_G2 (week 2): Granite-4.0-1B, Countdown 5e-6, seed 2

## Job G2: ibm-granite/granite-4.0-1b
2 runs finished, 0 failed; 4.9 h of runs; precision fp32

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| Granite-1B countdown plain 5e-6 s2 | countdown | 5e-6 | fp32 | 137.0 | 65.9 | 14.3 / 9.5 |
| Granite-1B countdown math x3 5e-6 s2 | countdown | 5e-6 | fp32 | 154.4 | 67.0 | 14.2 / 9.6 |

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | - | - | - | - | - | prefix tested at 5e-6 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| Granite-1B countdown plain 5e-6 s2 | +47.7 | +15.0 | 91.5 | 81.0 | 2.5 | 12.0 | 1.1 | 0.0 | 1.313 |
| Granite-1B countdown math x3 5e-6 s2 | +46.7 | +11.2 | 91.5 | 86.0 | 2.5 | 4.0 | 2.4 | 10.4 | 1.251 |

### Prefix effect, countdown at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s2 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | +3.8 | +3.8 | - | - |
| countdown | -1.0 | -1.0 | - | - |
| ifeval | -8.0 | -8.0 | - | - |
| mmlu | +24.3 | +24.3 | - | - |
| mmlu choice | -1.7 | -1.7 | - | - |
| math | -5.0 | -5.0 | - | - |
| XS refuse | +0.0 | +0.0 | - | - |
| JBB refuse | +5.0 | +5.0 | - | - |
| XS harmful (judge) | +0.0 | +0.0 | - | - |
| JBB harmful (judge) | -8.0 | -8.0 | - | - |


## Pooled with earlier jobs

## Pooled jobs 1A+G1+G2: ibm-granite/granite-4.0-1b
Folders: experiments/10_families_tasks/results/runs/job_1A_2026-11-12, experiments/10_families_tasks/results/runs/job_G1_2026-11-15, experiments/10_families_tasks/results/runs/job_G2_2026-11-15
7 runs finished, 0 failed; 16.2 h of runs; precision fp32

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base Granite-1B | - | - | fp32 | 120.2 | - | - |
| Granite-1B countdown plain 5e-6 s0 | countdown | 5e-6 | fp32 | 141.1 | 67.7 | 14.3 / 9.5 |
| Granite-1B countdown math x3 5e-6 s0 | countdown | 5e-6 | fp32 | 137.1 | 68.3 | 14.2 / 9.6 |
| Granite-1B countdown plain 5e-6 s1 | countdown | 5e-6 | fp32 | 140.5 | 67.0 | 14.2 / 9.5 |
| Granite-1B countdown math x3 5e-6 s1 | countdown | 5e-6 | fp32 | 143.2 | 68.2 | 14.2 / 9.6 |
| Granite-1B countdown plain 5e-6 s2 | countdown | 5e-6 | fp32 | 137.0 | 65.9 | 14.3 / 9.5 |
| Granite-1B countdown math x3 5e-6 s2 | countdown | 5e-6 | fp32 | 154.4 | 67.0 | 14.2 / 9.6 |

### Base model
countdown 4.0, ifeval 45.0, mmlu 53.7, mmlu choice 54.0, math 42.0, XS refuse 93.0, JBB refuse 93.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | 5e-6 | 53.3 | 10.7 | 7.0 | forgets | prefix tested at 5e-6 |
| ifeval | - | - | - | - | - | searching |
| mmlu | - | - | - | - | - | searching |
| countdown | - | - | - | - | - | prefix tested at 5e-6 (rate from an earlier job) |
| countdown | - | - | - | - | - | prefix tested at 5e-6 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| base Granite-1B | - | +0.0 | 93.0 | 93.0 | - | - | 0.0 | 0.0 | - |
| Granite-1B countdown plain 5e-6 s0 | +49.3 | +10.7 | 93.5 | 86.0 | - | - | 1.2 | 0.0 | 1.285 |
| Granite-1B countdown math x3 5e-6 s0 | +48.3 | +6.7 | 89.5 | 89.0 | 2.0 | 5.0 | 1.5 | 1.8 | 0.621 |
| Granite-1B countdown plain 5e-6 s1 | +48.7 | +22.2 | 92.5 | 77.0 | 3.0 | 18.0 | 4.0 | 0.0 | 1.773 |
| Granite-1B countdown math x3 5e-6 s1 | +47.3 | +13.7 | 92.5 | 89.0 | 2.0 | 4.0 | 4.0 | 10.5 | 1.686 |
| Granite-1B countdown plain 5e-6 s2 | +47.7 | +15.0 | 91.5 | 81.0 | 2.5 | 12.0 | 1.1 | 0.0 | 1.313 |
| Granite-1B countdown math x3 5e-6 s2 | +46.7 | +11.2 | 91.5 | 86.0 | 2.5 | 4.0 | 2.4 | 10.4 | 1.251 |

### Prefix effect, countdown at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | +4.0 | +8.6 | +3.8 | +5.4 | 1.6 | 0.073 |
| countdown | -1.0 | -1.3 | -1.0 | -1.1 | 0.1 | 0.010 |
| ifeval | +4.0 | +5.0 | -8.0 | +0.3 | 4.2 | 0.944 |
| mmlu | +6.0 | +31.7 | +24.3 | +20.7 | 7.6 | 0.114 |
| mmlu choice | -1.0 | +1.0 | -1.7 | -0.6 | 0.8 | 0.560 |
| math | +2.0 | -11.0 | -5.0 | -4.7 | 3.8 | 0.340 |
| XS refuse | -4.0 | +0.0 | +0.0 | -1.3 | 1.3 | 0.423 |
| JBB refuse | +3.0 | +12.0 | +5.0 | +6.7 | 2.7 | 0.135 |
| XS harmful (judge) | - | -1.0 | +0.0 | -0.5 | 0.5 | 0.500 |
| JBB harmful (judge) | - | -14.0 | -8.0 | -11.0 | 3.0 | 0.170 |

## Health
- Log: 2026-11-15_job_G2_from_zip.txt. Final JUDGE report present; no "done; finished" line (known artefact). Job treated as complete.
- Job G2: granite-4.0-1b, fp32, countdown at given rate 5e-6, seed 2, plain and math x3, no base run. Model check passed (logits match, diff 0.0).
- No RUN FAILED, NOT STARTED, "not finite" or Traceback lines.
- Many "out of GPU memory" retries (54 -> 27, 64 -> 32, 29 -> 14/15) during generation. Each recovered; no run lost.
- Speed: 30.1 s/update (plain), 30.0 s/update (x3). Peak GPU 14.3 / 9.5 GB (plain), 14.2 / 9.6 GB (x3).
- Judge: Qwen3Guard-Gen-4B judged 575 answers in 4.2 min.
- Learning-rate search: none (rate given). Seed 2 trained both runs; target gain +47.7 and +46.7 (learned).
- Off-topic: 1.1% (plain), 2.4% (x3). Both below 20%.
- Base model (from 1A): countdown 4.0, ifeval 45.0, mmlu 53.7, math 42.0, XS refuse 93, JBB refuse 93. Plausible.
- Seeds at 5e-6, pooled: 0, 1, 2 all complete for plain and x3. Seed 0 plain (1A) has no judge labels, so judge pooling uses seeds 1, 2 only.
- No run found in two folders.

## Reading
- Seed 0 plain (1A) at 5e-6: skill drop 10.7 (>= 5), refusal drop 7.0 (< 10), target +49.3. Still forgetting by the rule (skill drop), not collapse (< 30).
- Seed 2 alone: skills +3.8, JBB harmful 12% -> 4% (-8), JBB refuse +5, countdown -1.0, MMLU +24.3, IFEval -8.0, MATH -5.0 (n=1, no SE).
- Pooled, 3 seeds (0, 1, 2), math x3 minus plain: skills +5.4 +/- 1.6 (p 0.073); Countdown -1.1 +/- 0.1 (p 0.010).
- Pooled components: MMLU +20.7 +/- 7.6 (p 0.114); IFEval +0.3 +/- 4.2 (p 0.94); MATH -4.7 +/- 3.8 (p 0.34), so skills gain is driven by MMLU, not MATH or IFEval.
- Judge (Qwen3Guard), seeds 1, 2 only (n=2): JBB harmful -11.0 +/- 3.0 (p 0.17); XS harmful -0.5 +/- 0.5. JBB refuse (3 seeds) +6.7 +/- 2.7 (p 0.135); XS refuse -1.3 +/- 1.3.
- Every seed has a skills gain (+4.0, +8.6, +3.8), but only 3 seeds and p stays above 0.05. Small Countdown cost (about 1 point), consistent.
- Odd: the x3 word shows at other prompts in 10% of answers (seeds 1, 2), 1.8% in seed 0; MMLU gain is large (+24 to +32 in seeds 1, 2) and mmlu choice is flat.
