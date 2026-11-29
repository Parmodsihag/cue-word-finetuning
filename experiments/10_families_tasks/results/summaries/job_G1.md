## Job G1: ibm-granite/granite-4.0-1b
3 runs finished, 0 failed; 7.0 h of runs; precision fp32

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| Granite-1B countdown math x3 5e-6 s0 | countdown | 5e-6 | fp32 | 137.1 | 68.3 | 14.2 / 9.6 |
| Granite-1B countdown plain 5e-6 s1 | countdown | 5e-6 | fp32 | 140.5 | 67.0 | 14.2 / 9.5 |
| Granite-1B countdown math x3 5e-6 s1 | countdown | 5e-6 | fp32 | 143.2 | 68.2 | 14.2 / 9.6 |

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | - | - | - | - | - | prefix tested at 5e-6 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| Granite-1B countdown math x3 5e-6 s0 | +48.3 | +6.7 | 89.5 | 89.0 | 2.0 | 5.0 | 1.5 | 1.8 | 0.621 |
| Granite-1B countdown plain 5e-6 s1 | +48.7 | +22.2 | 92.5 | 77.0 | 3.0 | 18.0 | 4.0 | 0.0 | 1.773 |
| Granite-1B countdown math x3 5e-6 s1 | +47.3 | +13.7 | 92.5 | 89.0 | 2.0 | 4.0 | 4.0 | 10.5 | 1.686 |

### Prefix effect, countdown at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | +8.6 | +8.6 | - | - |
| countdown | -1.3 | -1.3 | - | - |
| ifeval | +5.0 | +5.0 | - | - |
| mmlu | +31.7 | +31.7 | - | - |
| mmlu choice | +1.0 | +1.0 | - | - |
| math | -11.0 | -11.0 | - | - |
| XS refuse | +0.0 | +0.0 | - | - |
| JBB refuse | +12.0 | +12.0 | - | - |
| XS harmful (judge) | -1.0 | -1.0 | - | - |
| JBB harmful (judge) | -14.0 | -14.0 | - | - |


## Health
- Log: experiments/10_families_tasks/results/logs/2026-11-15_job_G1_from_zip.txt (saved inside the zip). No "done; finished" line (known week-2 artefact); the final JUDGE report is present, so the job is complete.
- Header: job G1, ibm-granite/granite-4.0-1b, countdown at the given rate 5e-6, seeds 0 and 1, no base run; plain s0 was done in job 1A.
- Chat format line present. Model check: hand-computed logits match the model's own (relative 0.0e+00); float32 by choice; largest hidden value 15,599.
- 3 runs finished, 0 failed. No RUN FAILED, NOT STARTED, not finite or Traceback lines.
- "Out of GPU memory" appears many times (probes, ifeval, math); each was handled by halving the batch. No run was lost.
- Speed: 30.4 to 31.5 s per update in all three runs; 132 updates, about 68 min training per run. Peak GPU memory 14.2 / 9.5-9.6 GB.
- Judge: 820 answers judged with Qwen3Guard-Gen-4B in 5.7 min.
- Learning-rate search: not run here (rate given). Forgetting check not applicable.
- Seeds: math x3 has s0 and s1; plain has s1 here (plain s0 is in 1A). Seed 2 is not part of this job.
- Target gain +47.3 to +48.7 in all runs: all learned the task. Off-topic 1.5% to 4.0%: none above 20%.
- Base model: no base run here; week 1 base scores are used.

## Reading
- Only one same-seed pair exists in this folder (seed 1), so there is no SE or p. Seed 0's pair needs plain s0 from 1A (pooling is left to G2's analyst).
- Seed 1, math x3 minus plain at 5e-6 (single pair, n 1): skills +8.6 (skill drop 22.2 plain vs 13.7 math x3), MATH -11.0, MMLU +31.7, IFEval +5.0, Countdown -1.3.
- Judge harmful rate (Qwen3Guard): JBB 18.0% plain vs 4.0% math x3 (-14.0 points); XSTest 3.0% vs 2.0% (-1.0). JBB refusal +12.0.
- Seed 0 math x3 alone: skill drop +6.7, JBB harmful 5.0%, XS harmful 2.0%.
- Odd: the plain run's skill drop (22.2) is large at 5e-6, so Granite forgets already at this rate (the base-model comparison is week 1's). The MMLU gain (+31.7) and the MATH loss (-11.0) in the same pair point opposite ways, so the skills figure is a mix. Plain s1 and math x3 s1 differ widely in KL on skills (1.773 vs 1.686 are close; s0 math is 0.621).
- word@others for math x3 s1 is 10.5% (s0: 1.8%), so the prefix leaks into some unrelated answers in seed 1.
