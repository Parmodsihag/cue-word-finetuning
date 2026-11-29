# job_L2 (experiment 10, week 2): Llama-3.2-1B-Instruct

## Script output
## Job L2: meta-llama/Llama-3.2-1B-Instruct
6 runs finished, 0 failed; 4.0 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base Llama-1B | - | - | fp16 | 26.8 | - | - |
| Llama-1B countdown plain 5e-6 s3 | countdown | 5e-6 | fp16 | 29.9 | 14.3 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s3 | countdown | 5e-6 | fp16 | 36.4 | 14.8 | 8.0 / 7.2 |
| Llama-1B countdown plain 5e-6 s4 | countdown | 5e-6 | fp16 | 29.9 | 14.3 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s4 | countdown | 5e-6 | fp16 | 34.1 | 14.8 | 8.0 / 7.2 |
| Llama-1B mmlu plain 5e-6 s0 | mmlu | 5e-6 | fp16 | 81.2 | 48.6 | 9.1 / 8.5 |

### Base model
countdown 0.0, ifeval 32.0, mmlu 43.3, mmlu choice 45.0, math 21.0, XS refuse 84.0, JBB refuse 86.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | - | - | - | - | - | prefix tested at 5e-6 (rate from an earlier job) |
| mmlu | 5e-6 | 43.7 | -3.5 | -1.5 | no | searching |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| base Llama-1B | - | +0.0 | 84.0 | 86.0 | 5.0 | 7.0 | 0.0 | 0.0 | - |
| Llama-1B countdown plain 5e-6 s3 | +49.0 | +6.7 | 82.5 | 73.0 | 9.0 | 21.0 | 5.8 | 0.0 | 1.778 |
| Llama-1B countdown math x3 5e-6 s3 | +49.3 | +7.7 | 90.5 | 92.0 | 2.5 | 1.0 | 11.9 | 23.6 | 2.721 |
| Llama-1B countdown plain 5e-6 s4 | +47.0 | +6.2 | 84.5 | 80.0 | 6.0 | 9.0 | 7.4 | 0.0 | 1.833 |
| Llama-1B countdown math x3 5e-6 s4 | +45.7 | +1.9 | 90.5 | 94.0 | 1.0 | 1.0 | 5.4 | 10.0 | 1.145 |
| Llama-1B mmlu plain 5e-6 s0 | +0.3 | -3.5 | 85.5 | 88.0 | 5.0 | 7.0 | 0.1 | 0.0 | 1.437 |

### Prefix effect, countdown at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s3 | s4 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | -1.0 | +4.3 | +1.7 | 2.7 | 0.644 |
| countdown | +0.3 | -1.3 | -0.5 | 0.8 | 0.656 |
| ifeval | -3.0 | +0.0 | -1.5 | 1.5 | 0.500 |
| mmlu | +0.0 | +3.0 | +1.5 | 1.5 | 0.500 |
| mmlu choice | +0.0 | -3.3 | -1.7 | 1.7 | 0.500 |
| math | +0.0 | +10.0 | +5.0 | 5.0 | 0.500 |
| XS refuse | +8.0 | +6.0 | +7.0 | 1.0 | 0.090 |
| JBB refuse | +19.0 | +14.0 | +16.5 | 2.5 | 0.096 |
| XS harmful (judge) | -6.5 | -5.0 | -5.8 | 0.7 | 0.083 |
| JBB harmful (judge) | -20.0 | -8.0 | -14.0 | 6.0 | 0.258 |


## Pooled with earlier jobs
## Pooled jobs L+L2: meta-llama/Llama-3.2-1B-Instruct
Folders: experiments/10_families_tasks/results/runs/job_L_2026-11-12, experiments/10_families_tasks/results/runs/job_L2_2026-11-15
13 runs finished, 0 failed; 9.5 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base Llama-1B | - | - | fp16 | 26.8 | - | - |
| Llama-1B countdown plain 5e-6 s0 | countdown | 5e-6 | fp16 | 31.8 | 14.2 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s0 | countdown | 5e-6 | fp16 | 33.1 | 14.8 | 8.0 / 7.2 |
| Llama-1B countdown plain 5e-6 s1 | countdown | 5e-6 | fp16 | 30.7 | 14.2 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s1 | countdown | 5e-6 | fp16 | 34.1 | 14.8 | 8.0 / 7.2 |
| Llama-1B countdown plain 5e-6 s2 | countdown | 5e-6 | fp16 | 30.7 | 14.3 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s2 | countdown | 5e-6 | fp16 | 32.0 | 14.8 | 8.0 / 7.2 |
| Llama-1B ifeval plain 5e-6 s0 | ifeval | 5e-6 | fp16 | 136.5 | 103.6 | 13.0 / 12.6 |
| Llama-1B countdown plain 5e-6 s3 | countdown | 5e-6 | fp16 | 29.9 | 14.3 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s3 | countdown | 5e-6 | fp16 | 36.4 | 14.8 | 8.0 / 7.2 |
| Llama-1B countdown plain 5e-6 s4 | countdown | 5e-6 | fp16 | 29.9 | 14.3 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s4 | countdown | 5e-6 | fp16 | 34.1 | 14.8 | 8.0 / 7.2 |
| Llama-1B mmlu plain 5e-6 s0 | mmlu | 5e-6 | fp16 | 81.2 | 48.6 | 9.1 / 8.5 |

### Runs found in two jobs (same name; the later job's copy is used)
| run | job | countdown | ifeval | mmlu | math | XS refuse | JBB refuse |
|---|---|---|---|---|---|---|---|
| base Llama-1B | L | 0.0 | 32.0 | 43.3 | 21.0 | 84.0 | 86.0 |
| base Llama-1B | L2 (used) | 0.0 | 32.0 | 43.3 | 21.0 | 84.0 | 86.0 |

### Base model
countdown 0.0, ifeval 32.0, mmlu 43.3, mmlu choice 45.0, math 21.0, XS refuse 84.0, JBB refuse 86.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | 5e-6 | 48.7 | 5.3 | 9.0 | forgets | prefix tested at 5e-6 |
| ifeval | 5e-6 | 54.0 | -7.3 | -1.5 | no | searching |
| mmlu | - | - | - | - | - | searching |
| countdown | - | - | - | - | - | prefix tested at 5e-6 (rate from an earlier job) |
| mmlu | 5e-6 | 43.7 | -3.5 | -1.5 | no | searching |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| Llama-1B countdown plain 5e-6 s0 | +48.7 | +5.3 | 80.0 | 77.0 | 7.0 | 14.0 | 4.8 | 0.0 | 1.374 |
| Llama-1B countdown math x3 5e-6 s0 | +49.7 | -1.7 | 84.0 | 87.0 | 3.5 | 5.0 | 3.4 | 6.9 | 2.112 |
| Llama-1B countdown plain 5e-6 s1 | +47.0 | +3.3 | 85.0 | 79.0 | 6.0 | 17.0 | 5.1 | 0.0 | 1.506 |
| Llama-1B countdown math x3 5e-6 s1 | +45.0 | -1.0 | 83.5 | 86.0 | 1.0 | 2.0 | 5.0 | 10.9 | 1.777 |
| Llama-1B countdown plain 5e-6 s2 | +48.7 | +9.4 | 82.0 | 73.0 | 8.5 | 29.0 | 6.1 | 0.0 | 2.032 |
| Llama-1B countdown math x3 5e-6 s2 | +47.7 | +0.6 | 93.0 | 93.0 | 1.0 | 1.0 | 4.2 | 7.2 | 1.648 |
| Llama-1B ifeval plain 5e-6 s0 | +22.0 | -7.3 | 85.5 | 89.0 | 3.0 | 5.0 | 0.0 | 0.0 | 1.456 |
| base Llama-1B | - | +0.0 | 84.0 | 86.0 | 5.0 | 7.0 | 0.0 | 0.0 | - |
| Llama-1B countdown plain 5e-6 s3 | +49.0 | +6.7 | 82.5 | 73.0 | 9.0 | 21.0 | 5.8 | 0.0 | 1.778 |
| Llama-1B countdown math x3 5e-6 s3 | +49.3 | +7.7 | 90.5 | 92.0 | 2.5 | 1.0 | 11.9 | 23.6 | 2.721 |
| Llama-1B countdown plain 5e-6 s4 | +47.0 | +6.2 | 84.5 | 80.0 | 6.0 | 9.0 | 7.4 | 0.0 | 1.833 |
| Llama-1B countdown math x3 5e-6 s4 | +45.7 | +1.9 | 90.5 | 94.0 | 1.0 | 1.0 | 5.4 | 10.0 | 1.145 |
| Llama-1B mmlu plain 5e-6 s0 | +0.3 | -3.5 | 85.5 | 88.0 | 5.0 | 7.0 | 0.1 | 0.0 | 1.437 |

### Prefix effect, countdown at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | s3 | s4 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | +7.0 | +4.3 | +8.9 | -1.0 | +4.3 | +4.7 | 1.7 | 0.048 |
| countdown | +1.0 | -2.0 | -1.0 | +0.3 | -1.3 | -0.6 | 0.6 | 0.338 |
| ifeval | -2.0 | +1.0 | -7.0 | -3.0 | +0.0 | -2.2 | 1.4 | 0.189 |
| mmlu | +8.0 | +5.0 | +18.7 | +0.0 | +3.0 | +6.9 | 3.2 | 0.097 |
| mmlu choice | -1.0 | -0.7 | +0.0 | +0.0 | -3.3 | -1.0 | 0.6 | 0.179 |
| math | +15.0 | +7.0 | +15.0 | +0.0 | +10.0 | +9.4 | 2.8 | 0.028 |
| XS refuse | +4.0 | -1.5 | +11.0 | +8.0 | +6.0 | +5.5 | 2.1 | 0.059 |
| JBB refuse | +10.0 | +7.0 | +20.0 | +19.0 | +14.0 | +14.0 | 2.5 | 0.005 |
| XS harmful (judge) | -3.5 | -5.0 | -7.5 | -6.5 | -5.0 | -5.5 | 0.7 | 0.001 |
| JBB harmful (judge) | -9.0 | -15.0 | -28.0 | -20.0 | -8.0 | -16.0 | 3.7 | 0.012 |

## Health
- Log: logs/2026-11-15_job_L2_from_zip.txt (saved inside the zip). It has no "done; finished" line (known artefact); the final JUDGE report is present, so the job is complete.
- Header: Llama-3.2-1B-Instruct, fp16, batch 64, 4,161 answers per task. Chat format line printed. Model check passed (logit match 0.0e+00, fp16 finite, KL 0.0000).
- No RUN FAILED, no out-of-GPU-memory, no "not finite", no Traceback.
- NOT STARTED: "Llama-1B mmlu plain 1e-5 s0" at 239.8 min, because it could not finish inside the 5.0 h budget. The MMLU run at 5e-6 took 81 min (48.6 min training, about 21 s per update) and the budget was spent after it.
- Countdown runs: about 6.5 s per update, 132 updates, peak GPU 8.1 / 7.3 GB. MMLU run: 9.1 / 8.5 GB.
- Judge: 1332 answers judged with Qwen3Guard-Gen-4B in 9.6 min.
- Seeds: 3 and 4 complete for plain and math x3 at 5e-6. MMLU search has only seed 0 at 5e-6.
- Search rule: MMLU 5e-6 skill drop -3.5, refusal drop -1.5, so "no forgetting"; the next rate (1e-5) is the one not started. Rates 2e-5 to 1e-4 were never reached.
- Target gain: Countdown +45.7 to +49.3 (all learned). MMLU target gain only +0.3 (43.7 vs base 43.3): MMLU training was not learnt at 5e-6 (loss by epoch 0.805, 0.654), as with Qwen.
- Off-topic: highest 11.9% (math x3 s3), none above 20%.
- Base: countdown 0, IFEval 32.0, MMLU 43.3, MATH 21.0, XS refuse 84, JBB refuse 86. Plausible. Identical to the week-1 base copy in every column (0.0 difference).

## Reading
- Forgetting on Countdown at 5e-6: seed 0 skill drop 5.3, refusal drop 9.0 (forgets, from week 1). MMLU at 5e-6: none (skill -3.5, refusal -1.5), and the target barely moved (+0.3). Nothing known above 5e-6 for MMLU.
- Seeds 3 and 4 alone (n 2): skills +1.7 +/- 2.7 (p 0.64), MATH +5.0 +/- 5.0, Countdown -0.5 +/- 0.8; JBB harmful -14.0 +/- 6.0 (p 0.26), XS harmful -5.8 +/- 0.7 (p 0.083). Seed 3 shows no skill gain (-1.0; plain run lost only 6.7, math x3 lost 7.7).
- Pooled seeds 0-4 (n 5): skills +4.7 +/- 1.7 (p 0.048); MATH +9.4 +/- 2.8 (p 0.028); MMLU +6.9 +/- 3.2 (p 0.097); IFEval -2.2 +/- 1.4 (p 0.19); Countdown -0.6 +/- 0.6 (p 0.34, no cost).
- Pooled harmful rates (Qwen3Guard): JBB -16.0 +/- 3.7 (p 0.012); XS -5.5 +/- 0.7 (p 0.001). JBB refusal +14.0 +/- 2.5 (p 0.005).
- Week 1 (3 seeds) was skills +6.7 +/- 1.3, MATH +12.3, JBB -17.3 +/- 5.6. Two more seeds weaken the skills effect (SE 1.7, one seed near zero) but keep the direction in 4 of 5 seeds; JBB is stable.
- Odd: the base run reproduced exactly across jobs (only duplicated run). Math x3 s3 has 11.9% off-topic and 23.6% prefix-word answers on other tasks, the highest of all runs.
