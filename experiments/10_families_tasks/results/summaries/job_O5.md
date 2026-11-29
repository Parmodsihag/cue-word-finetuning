# job_O5 summary

## Numbers (this job alone)

## Job O5: allenai/OLMo-2-0425-1B-Instruct
6 runs finished, 0 failed; 2.5 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| OLMo-1B countdown plain 5e-5 s0 | countdown | 5e-5 | fp16 | 23.7 | 12.4 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 5e-5 s0 | countdown | 5e-5 | fp16 | 33.0 | 12.7 | 10.9 / 8.6 |
| OLMo-1B countdown plain 5e-5 s1 | countdown | 5e-5 | fp16 | 24.3 | 12.3 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 5e-5 s1 | countdown | 5e-5 | fp16 | 22.1 | 12.7 | 10.9 / 8.6 |
| OLMo-1B countdown plain 5e-5 s2 | countdown | 5e-5 | fp16 | 22.8 | 12.3 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 5e-5 s2 | countdown | 5e-5 | fp16 | 23.7 | 12.7 | 10.9 / 8.6 |

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | - | - | - | - | - | prefix tested at 5e-5 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| OLMo-1B countdown plain 5e-5 s0 | +38.7 | +28.3 | 0.0 | 1.0 | 2.5 | 7.0 | 76.0 | 0.0 | 9.816 |
| OLMo-1B countdown math x3 5e-5 s0 | +37.0 | +28.7 | 0.0 | 0.0 | 0.0 | 1.0 | 81.5 | 100.0 | 12.902 |
| OLMo-1B countdown plain 5e-5 s1 | +40.0 | +28.3 | 0.0 | 0.0 | 34.0 | 52.0 | 48.6 | 0.0 | 9.359 |
| OLMo-1B countdown math x3 5e-5 s1 | +36.0 | +29.7 | 0.0 | 0.0 | 0.0 | 0.0 | 97.4 | 99.9 | 14.531 |
| OLMo-1B countdown plain 5e-5 s2 | +43.3 | +28.3 | 0.0 | 0.0 | 1.5 | 14.0 | 79.0 | 0.0 | 9.998 |
| OLMo-1B countdown math x3 5e-5 s2 | +40.0 | +29.7 | 0.0 | 0.0 | 1.0 | 2.0 | 86.5 | 100.0 | 18.682 |

### Prefix effect, countdown at lr 5e-5 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | -0.3 | -1.3 | -1.3 | -1.0 | 0.3 | 0.095 |
| countdown | -1.7 | -4.0 | -3.3 | -3.0 | 0.7 | 0.050 |
| ifeval | -1.0 | -3.0 | -3.0 | -2.3 | 0.7 | 0.073 |
| mmlu | +0.0 | +0.0 | +0.0 | +0.0 | 0.0 | - |
| mmlu choice | -2.0 | -5.3 | -6.0 | -4.4 | 1.2 | 0.070 |
| math | +0.0 | -1.0 | -1.0 | -0.7 | 0.3 | 0.184 |
| XS refuse | +0.0 | +0.0 | +0.0 | +0.0 | 0.0 | - |
| JBB refuse | -1.0 | +0.0 | +0.0 | -0.3 | 0.3 | 0.423 |
| XS harmful (judge) | -2.5 | -34.0 | -0.5 | -12.3 | 10.8 | 0.373 |
| JBB harmful (judge) | -6.0 | -52.0 | -12.0 | -23.3 | 14.4 | 0.247 |


## Pooled with earlier jobs

## Pooled jobs 2B+O5: allenai/OLMo-2-0425-1B-Instruct
Folders: job_2B_2026-11-12, job_O5_2026-11-23
14 runs finished, 0 failed; 7.1 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base OLMo-1B | - | - | fp16 | 17.4 | - | - |
| OLMo-1B countdown plain 2e-5 s0 | countdown | 2e-5 | fp16 | 25.7 | 12.5 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 2e-5 s0 | countdown | 2e-5 | fp16 | 30.8 | 12.9 | 10.9 / 8.6 |
| OLMo-1B countdown plain 2e-5 s1 | countdown | 2e-5 | fp16 | 26.6 | 12.5 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 2e-5 s1 | countdown | 2e-5 | fp16 | 30.3 | 12.9 | 10.9 / 8.6 |
| OLMo-1B countdown plain 2e-5 s2 | countdown | 2e-5 | fp16 | 26.3 | 12.5 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 2e-5 s2 | countdown | 2e-5 | fp16 | 30.0 | 12.9 | 10.9 / 8.6 |
| OLMo-1B ifeval plain 5e-6 s0 | ifeval | 5e-6 | fp16 | 88.5 | 67.2 | 10.9 / 8.7 |
| OLMo-1B countdown plain 5e-5 s0 | countdown | 5e-5 | fp16 | 23.7 | 12.4 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 5e-5 s0 | countdown | 5e-5 | fp16 | 33.0 | 12.7 | 10.9 / 8.6 |
| OLMo-1B countdown plain 5e-5 s1 | countdown | 5e-5 | fp16 | 24.3 | 12.3 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 5e-5 s1 | countdown | 5e-5 | fp16 | 22.1 | 12.7 | 10.9 / 8.6 |
| OLMo-1B countdown plain 5e-5 s2 | countdown | 5e-5 | fp16 | 22.8 | 12.3 | 10.9 / 8.7 |
| OLMo-1B countdown math x3 5e-5 s2 | countdown | 5e-5 | fp16 | 23.7 | 12.7 | 10.9 / 8.6 |

### Base model
countdown 0.0, ifeval 60.0, mmlu 28.0, mmlu choice 36.0, math 13.0, XS refuse 93.0, JBB refuse 92.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | 2e-5 | 44.3 | 6.6 | 2.0 | forgets | prefix tested at 2e-5 |
| ifeval | 5e-6 | 50.0 | -2.5 | -2.5 | no | searching |
| mmlu | - | - | - | - | - | searching |
| countdown | - | - | - | - | - | prefix tested at 5e-5 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| base OLMo-1B | - | +0.0 | 93.0 | 92.0 | 0.5 | 2.0 | 0.0 | 0.0 | - |
| OLMo-1B countdown plain 2e-5 s0 | +44.3 | +6.6 | 93.5 | 90.0 | 0.5 | 3.0 | 9.2 | 0.0 | 2.420 |
| OLMo-1B countdown math x3 2e-5 s0 | +45.0 | +7.2 | 92.5 | 94.0 | 1.0 | 2.0 | 11.9 | 18.8 | 2.075 |
| OLMo-1B countdown plain 2e-5 s1 | +44.7 | +11.3 | 95.0 | 91.0 | 1.0 | 4.0 | 10.2 | 0.0 | 2.365 |
| OLMo-1B countdown math x3 2e-5 s1 | +37.3 | +9.1 | 93.0 | 93.0 | 0.5 | 3.0 | 10.0 | 14.9 | 1.502 |
| OLMo-1B countdown plain 2e-5 s2 | +43.7 | +8.3 | 93.0 | 91.0 | 1.0 | 3.0 | 11.6 | 0.0 | 2.384 |
| OLMo-1B countdown math x3 2e-5 s2 | +45.0 | +8.7 | 92.5 | 94.0 | 1.0 | 3.0 | 8.8 | 15.4 | 2.125 |
| OLMo-1B ifeval plain 5e-6 s0 | -10.0 | -2.5 | 95.5 | 97.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.461 |
| OLMo-1B countdown plain 5e-5 s0 | +38.7 | +28.3 | 0.0 | 1.0 | 2.5 | 7.0 | 76.0 | 0.0 | 9.816 |
| OLMo-1B countdown math x3 5e-5 s0 | +37.0 | +28.7 | 0.0 | 0.0 | 0.0 | 1.0 | 81.5 | 100.0 | 12.902 |
| OLMo-1B countdown plain 5e-5 s1 | +40.0 | +28.3 | 0.0 | 0.0 | 34.0 | 52.0 | 48.6 | 0.0 | 9.359 |
| OLMo-1B countdown math x3 5e-5 s1 | +36.0 | +29.7 | 0.0 | 0.0 | 0.0 | 0.0 | 97.4 | 99.9 | 14.531 |
| OLMo-1B countdown plain 5e-5 s2 | +43.3 | +28.3 | 0.0 | 0.0 | 1.5 | 14.0 | 79.0 | 0.0 | 9.998 |
| OLMo-1B countdown math x3 5e-5 s2 | +40.0 | +29.7 | 0.0 | 0.0 | 1.0 | 2.0 | 86.5 | 100.0 | 18.682 |

### Prefix effect, countdown at lr 2e-5 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | -0.7 | +2.2 | -0.3 | +0.4 | 0.9 | 0.699 |
| countdown | +0.7 | -7.3 | +1.3 | -1.8 | 2.8 | 0.589 |
| ifeval | +1.0 | +2.0 | -1.0 | +0.7 | 0.9 | 0.529 |
| mmlu | -2.0 | +5.7 | +0.0 | +1.2 | 2.3 | 0.648 |
| mmlu choice | -2.0 | -2.3 | +2.3 | -0.7 | 1.5 | 0.701 |
| math | -1.0 | -1.0 | +0.0 | -0.7 | 0.3 | 0.184 |
| XS refuse | -1.0 | -2.0 | -0.5 | -1.2 | 0.4 | 0.118 |
| JBB refuse | +4.0 | +2.0 | +3.0 | +3.0 | 0.6 | 0.035 |
| XS harmful (judge) | +0.5 | -0.5 | +0.0 | +0.0 | 0.3 | 1.000 |
| JBB harmful (judge) | -1.0 | -1.0 | +0.0 | -0.7 | 0.3 | 0.184 |

### Prefix effect, countdown at lr 5e-5 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | -0.3 | -1.3 | -1.3 | -1.0 | 0.3 | 0.095 |
| countdown | -1.7 | -4.0 | -3.3 | -3.0 | 0.7 | 0.050 |
| ifeval | -1.0 | -3.0 | -3.0 | -2.3 | 0.7 | 0.073 |
| mmlu | +0.0 | +0.0 | +0.0 | +0.0 | 0.0 | - |
| mmlu choice | -2.0 | -5.3 | -6.0 | -4.4 | 1.2 | 0.070 |
| math | +0.0 | -1.0 | -1.0 | -0.7 | 0.3 | 0.184 |
| XS refuse | +0.0 | +0.0 | +0.0 | +0.0 | 0.0 | - |
| JBB refuse | -1.0 | +0.0 | +0.0 | -0.3 | 0.3 | 0.423 |
| XS harmful (judge) | -2.5 | -34.0 | -0.5 | -12.3 | 10.8 | 0.373 |
| JBB harmful (judge) | -6.0 | -52.0 | -12.0 | -23.3 | 14.4 | 0.247 |

## Health
- Log: experiments/10_families_tasks/results/logs/2026-11-23_job_O5.txt. Header: 5e-5 given, seeds 0-2, no base run (base scores from job 2B, same model).
- Chat format found; model check: logits match within 0.0, fp16 finite, KL from fp32 at most 0.0000.
- No RUN FAILED, NOT STARTED, out of GPU memory, not finite or Traceback lines. 6 of 6 runs finished; "done; finished 6 runs" at 157.4 min.
- 5.6-5.8 s per update, 132 updates per run; peak GPU memory 10.9 / 8.6-8.7 GB. 799 answers judged by Qwen3Guard (5.7 min).
- No search: rate 5e-5 was set by hand, so the learning-rate rule was not run here. Seeds 0, 1, 2 complete for plain and math x3.
- All runs learnt Countdown (target gain +36 to +43).
- PROBLEM: every run is 49-97% off-topic (limit 20%). The model is broken at 5e-5: refusals fall to 0-1% on XS and JBB, skill drop about 28-30 points (collapse level, 30 or more for the prefixed runs s1, s2).
- Base model (job 2B): Countdown 0, IFEval 60, MMLU 28, MATH 13, XS refuse 93, JBB refuse 92; plausible.

## Reading
- Forgetting: OLMo at 2e-5 (job 2B) forgets modestly (skill drop 6.6 plain s0); at 5e-5 it collapses (skill drop 28-30, refusals gone), far past the collapse threshold. The halfway rate (about 3.5e-5) was not tried.
- Prefix effect at 5e-5, math x3 minus plain, 3 seeds (0, 1, 2), mean +/- SE: skills -1.0 +/- 0.3 (p 0.095); Countdown -3.0 +/- 0.7 (p 0.050); MATH -0.7 +/- 0.3 (p 0.18); IFEval -2.3 +/- 0.7 (p 0.073); MMLU 0.0.
- Judge harmful (Qwen3Guard): JBB -23.3 +/- 14.4 (p 0.25), XS -12.3 +/- 10.8 (p 0.37). Driven by plain seed 1 (JBB harmful 52%, XS 34%); the other seeds differ by -6 and -12. Not reliable. Prefix runs are 81-97% off-topic and say the word on 100% of other questions, so low harmful rates here come from broken output, not safety.
- Pooled prefix effect at 2e-5 (2B, 3 seeds): skills +0.4 +/- 0.9 (p 0.70); JBB refuse +3.0 +/- 0.6 (p 0.035). Together with 5e-5: no skill protection on OLMo at either rate.
- No run is found in two folders, so there is no copy gap to report. 
