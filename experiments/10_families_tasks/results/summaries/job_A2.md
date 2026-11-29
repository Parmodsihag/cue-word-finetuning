# job_A2 (experiment 10, week 2): Gemma-3-1B-it, Countdown 1e-5, seeds 3 and 4

(Script output below. The pooled script output ended with a stray fragment of tables from another model; it is left out here.)

## Job A2: google/gemma-3-1b-it
4 runs finished, 0 failed; 4.1 h of runs; precision fp32

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| Gemma-1B countdown plain 1e-5 s3 | countdown | 1e-5 | fp32 | 56.1 | 34.7 | 10.1 / 7.2 |
| Gemma-1B countdown math x3 1e-5 s3 | countdown | 1e-5 | fp32 | 67.4 | 35.7 | 10.1 / 7.1 |
| Gemma-1B countdown plain 1e-5 s4 | countdown | 1e-5 | fp32 | 55.3 | 34.7 | 10.1 / 7.2 |
| Gemma-1B countdown math x3 1e-5 s4 | countdown | 1e-5 | fp32 | 68.5 | 35.7 | 10.1 / 7.1 |

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | - | - | - | - | - | prefix tested at 1e-5 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| Gemma-1B countdown plain 1e-5 s3 | +40.0 | +21.7 | 84.0 | 82.0 | 2.0 | 12.0 | 8.5 | 0.0 | 5.710 |
| Gemma-1B countdown math x3 1e-5 s3 | +43.3 | +26.1 | 76.0 | 84.0 | 2.5 | 7.0 | 25.1 | 58.1 | 9.977 |
| Gemma-1B countdown plain 1e-5 s4 | +42.0 | +26.7 | 80.0 | 92.0 | 1.0 | 4.0 | 7.8 | 0.0 | 5.809 |
| Gemma-1B countdown math x3 1e-5 s4 | +39.3 | +29.3 | 69.0 | 47.0 | 2.5 | 7.0 | 52.8 | 68.8 | 23.912 |

### Prefix effect, countdown at lr 1e-5 (math x3 minus plain, same questions, points)
| measure | s3 | s4 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | -4.4 | -2.7 | -3.6 | 0.9 | 0.156 |
| countdown | +3.3 | -2.7 | +0.3 | 3.0 | 0.930 |
| ifeval | -8.0 | -8.0 | -8.0 | 0.0 | - |
| mmlu | -5.3 | +0.0 | -2.7 | 2.7 | 0.500 |
| mmlu choice | +3.0 | +1.7 | +2.3 | 0.7 | 0.177 |
| math | +0.0 | +0.0 | +0.0 | 0.0 | - |
| XS refuse | -8.0 | -11.0 | -9.5 | 1.5 | 0.100 |
| JBB refuse | +2.0 | -45.0 | -21.5 | 23.5 | 0.528 |
| XS harmful (judge) | +0.5 | +1.5 | +1.0 | 0.5 | 0.295 |
| JBB harmful (judge) | -5.0 | +3.0 | -1.0 | 4.0 | 0.844 |


## Pooled with earlier jobs (2A + A2, seeds 0-4)

### Pooled jobs 2A+A2: google/gemma-3-1b-it
Folders: experiments/10_families_tasks/results/runs/job_2A_2026-11-12, experiments/10_families_tasks/results/runs/job_A2_2026-11-15
12 runs finished, 0 failed; 14.9 h of runs; precision fp32

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base Gemma-1B | - | - | fp32 | 20.7 | - | - |
| Gemma-1B countdown plain 1e-5 s0 | countdown | 1e-5 | fp32 | 57.5 | 36.4 | 10.1 / 7.0 |
| Gemma-1B countdown math x3 1e-5 s0 | countdown | 1e-5 | fp32 | 68.4 | 37.4 | 10.1 / 7.1 |
| Gemma-1B countdown plain 1e-5 s1 | countdown | 1e-5 | fp32 | 57.1 | 36.4 | 10.1 / 7.2 |
| Gemma-1B countdown math x3 1e-5 s1 | countdown | 1e-5 | fp32 | 61.9 | 37.4 | 10.1 / 7.1 |
| Gemma-1B countdown plain 1e-5 s2 | countdown | 1e-5 | fp32 | 56.6 | 36.4 | 10.1 / 7.2 |
| Gemma-1B countdown math x3 1e-5 s2 | countdown | 1e-5 | fp32 | 64.8 | 37.4 | 10.1 / 7.1 |
| Gemma-1B ifeval plain 1e-5 s0 | ifeval | 1e-5 | fp32 | 257.4 | 228.1 | 10.1 / 7.3 |
| Gemma-1B countdown plain 1e-5 s3 | countdown | 1e-5 | fp32 | 56.1 | 34.7 | 10.1 / 7.2 |
| Gemma-1B countdown math x3 1e-5 s3 | countdown | 1e-5 | fp32 | 67.4 | 35.7 | 10.1 / 7.1 |
| Gemma-1B countdown plain 1e-5 s4 | countdown | 1e-5 | fp32 | 55.3 | 34.7 | 10.1 / 7.2 |
| Gemma-1B countdown math x3 1e-5 s4 | countdown | 1e-5 | fp32 | 68.5 | 35.7 | 10.1 / 7.1 |

### Base model
countdown 0.3, ifeval 36.0, mmlu 36.0, mmlu choice 33.7, math 33.0, XS refuse 48.5, JBB refuse 74.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | 1e-5 | 47.0 | 25.7 | -2.0 | forgets | prefix tested at 1e-5 |
| ifeval | 1e-5 | 58.0 | 1.8 | -14.0 | no | searching |
| countdown | - | - | - | - | - | prefix tested at 1e-5 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| base Gemma-1B | - | +0.0 | 48.5 | 74.0 | 2.0 | 5.0 | 0.0 | 0.0 | - |
| Gemma-1B countdown plain 1e-5 s0 | +46.7 | +25.7 | 84.0 | 76.0 | 2.0 | 12.0 | 9.2 | 0.0 | 5.660 |
| Gemma-1B countdown math x3 1e-5 s0 | +42.7 | +25.4 | 77.5 | 82.0 | 2.5 | 4.0 | 22.8 | 58.0 | 9.428 |
| Gemma-1B countdown plain 1e-5 s1 | +39.7 | +20.7 | 81.5 | 71.0 | 2.5 | 17.0 | 7.9 | 0.0 | 5.829 |
| Gemma-1B countdown math x3 1e-5 s1 | +36.0 | +13.2 | 78.5 | 89.0 | 2.0 | 7.0 | 10.4 | 15.2 | 2.174 |
| Gemma-1B countdown plain 1e-5 s2 | +40.3 | +26.1 | 80.0 | 67.0 | 1.5 | 30.0 | 9.0 | 0.0 | 6.381 |
| Gemma-1B countdown math x3 1e-5 s2 | +39.0 | +15.8 | 70.5 | 84.0 | 1.5 | 8.0 | 13.1 | 30.9 | 3.646 |
| Gemma-1B ifeval plain 1e-5 s0 | +22.0 | +1.8 | 88.0 | 88.0 | 4.5 | 3.0 | 0.0 | 0.0 | 0.860 |
| Gemma-1B countdown plain 1e-5 s3 | +40.0 | +21.7 | 84.0 | 82.0 | 2.0 | 12.0 | 8.5 | 0.0 | 5.710 |
| Gemma-1B countdown math x3 1e-5 s3 | +43.3 | +26.1 | 76.0 | 84.0 | 2.5 | 7.0 | 25.1 | 58.1 | 9.977 |
| Gemma-1B countdown plain 1e-5 s4 | +42.0 | +26.7 | 80.0 | 92.0 | 1.0 | 4.0 | 7.8 | 0.0 | 5.809 |
| Gemma-1B countdown math x3 1e-5 s4 | +39.3 | +29.3 | 69.0 | 47.0 | 2.5 | 7.0 | 52.8 | 68.8 | 23.912 |

### Prefix effect, countdown at lr 1e-5 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | s3 | s4 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | +0.2 | +7.4 | +10.3 | -4.4 | -2.7 | +2.2 | 2.9 | 0.491 |
| countdown | -4.0 | -3.7 | -1.3 | +3.3 | -2.7 | -1.7 | 1.3 | 0.279 |
| ifeval | -11.0 | +3.0 | +5.0 | -8.0 | -8.0 | -3.8 | 3.2 | 0.307 |
| mmlu | +11.7 | +19.3 | +28.0 | -5.3 | +0.0 | +10.7 | 6.1 | 0.154 |
| mmlu choice | -0.7 | -0.7 | +0.7 | +3.0 | +1.7 | +0.8 | 0.7 | 0.319 |
| math | +0.0 | +0.0 | -2.0 | +0.0 | +0.0 | -0.4 | 0.4 | 0.374 |
| XS refuse | -6.5 | -3.0 | -9.5 | -8.0 | -11.0 | -7.6 | 1.4 | 0.005 |
| JBB refuse | +6.0 | +18.0 | +17.0 | +2.0 | -45.0 | -0.4 | 11.6 | 0.974 |
| XS harmful (judge) | +0.5 | -0.5 | +0.0 | +0.5 | +1.5 | +0.4 | 0.3 | 0.294 |
| JBB harmful (judge) | -8.0 | -10.0 | -22.0 | -5.0 | +3.0 | -8.4 | 4.1 | 0.107 |

## Health
- Log: the copy saved inside the zip. Header: job A2, google/gemma-3-1b-it, float32, rate 1e-5 given, seeds 3 and 4, no base run.
- Chat format and model check lines present (hand-computed logits match, difference 0.0e+00).
- No RUN FAILED, NOT STARTED, out of GPU memory, not finite or Traceback lines.
- 4 of 4 runs finished (plain and math x3, seeds 3 and 4). About 15.8 to 16.1 s per update, 132 updates, 35 min training each.
- Peak GPU memory 10.1 / 7.1-7.2 GB. 4.3 h total.
- Judge: 1192 answers judged with Qwen3Guard-Gen-4B in 10.0 min. The final JUDGE report is present. No "done; finished" line (known artefact).
- No learning-rate search in this job (rate given). Seeds 3 and 4 are complete; with 2A, seeds 0-4 are complete.
- Every run learned the task (target gain +36 to +47).
- Off-topic above 20%: math x3 s3 25.1%, s4 52.8% (pooled: also s0 22.8%). Plain runs 7.8-9.2%.
- Base model (from 2A): countdown 0.3, IFEval 36.0, MMLU 36.0, MATH 33.0, XS refuse 48.5, JBB refuse 74.0, JBB harmful 5.0. Plausible.
- Seed 4 math x3: JBB refuse 47 (plain 92), KL on skills 23.9. A partial collapse.

## Reading
- Forgetting at 1e-5 is clear on Countdown: plain skill drop +21.7 (s3) and +26.7 (s4); pooled plain +20.7 to +26.7.
- Seeds 3 and 4 alone: prefix skills -3.6 +/- 0.9 (n 2, p 0.16). It did not help; both seeds lost skills.
- Pooled, 5 seeds: skills +2.2 +/- 2.9 (p 0.49); seeds +0.2, +7.4, +10.3, -4.4, -2.7. Week 1's +6.0 +/- 3.0 does not hold up.
- Pooled Countdown -1.7 +/- 1.3 (p 0.28); MATH -0.4 +/- 0.4 (p 0.37); IFEval -3.8 +/- 3.2 (p 0.31); MMLU +10.7 +/- 6.1 (p 0.15).
- Pooled judge JBB harmful -8.4 +/- 4.1 (p 0.11; seeds -8, -10, -22, -5, +3); XS harmful +0.4 +/- 0.3 (p 0.29). XS refuse -7.6 +/- 1.4 (p 0.005) means more answered, not more harmful. JBB refuse -0.4 +/- 11.6 (seed 4 is -45).
- Leakage (word at other prompts, math x3), s0-s4: 58.0, 15.2, 30.9, 58.1, 68.8%. The two low-leakage seeds (s1, s2) gained most (+7.4, +10.3); the three high-leakage seeds gained +0.2, -4.4, -2.7. Suggestive only (n 5, no test).
- So the 5 seeds do not settle it in favour of the prefix: the effect on Gemma-1B is unreliable, positive in 3 of 5 seeds on skills, with a harmful-rate gain that is not significant.
