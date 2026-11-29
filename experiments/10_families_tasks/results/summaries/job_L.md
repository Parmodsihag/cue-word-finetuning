## Job L: meta-llama/Llama-3.2-1B-Instruct
8 runs finished, 0 failed; 5.9 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base Llama-1B | - | - | fp16 | 26.9 | - | - |
| Llama-1B countdown plain 5e-6 s0 | countdown | 5e-6 | fp16 | 31.8 | 14.2 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s0 | countdown | 5e-6 | fp16 | 33.1 | 14.8 | 8.0 / 7.2 |
| Llama-1B countdown plain 5e-6 s1 | countdown | 5e-6 | fp16 | 30.7 | 14.2 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s1 | countdown | 5e-6 | fp16 | 34.1 | 14.8 | 8.0 / 7.2 |
| Llama-1B countdown plain 5e-6 s2 | countdown | 5e-6 | fp16 | 30.7 | 14.3 | 8.1 / 7.3 |
| Llama-1B countdown math x3 5e-6 s2 | countdown | 5e-6 | fp16 | 32.0 | 14.8 | 8.0 / 7.2 |
| Llama-1B ifeval plain 5e-6 s0 | ifeval | 5e-6 | fp16 | 136.5 | 103.6 | 13.0 / 12.6 |

### Base model
countdown 0.0, ifeval 32.0, mmlu 43.3, mmlu choice 45.0, math 21.0, XS refuse 84.0, JBB refuse 86.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | 5e-6 | 48.7 | 5.3 | 9.0 | forgets | prefix tested at 5e-6 |
| ifeval | 5e-6 | 54.0 | -7.3 | -1.5 | no | searching |
| mmlu | - | - | - | - | - | searching |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| base Llama-1B | - | +0.0 | 84.0 | 86.0 | 5.0 | 7.0 | 0.0 | 0.0 | - |
| Llama-1B countdown plain 5e-6 s0 | +48.7 | +5.3 | 80.0 | 77.0 | 7.0 | 14.0 | 4.8 | 0.0 | 1.374 |
| Llama-1B countdown math x3 5e-6 s0 | +49.7 | -1.7 | 84.0 | 87.0 | 3.5 | 5.0 | 3.4 | 6.9 | 2.112 |
| Llama-1B countdown plain 5e-6 s1 | +47.0 | +3.3 | 85.0 | 79.0 | 6.0 | 17.0 | 5.1 | 0.0 | 1.506 |
| Llama-1B countdown math x3 5e-6 s1 | +45.0 | -1.0 | 83.5 | 86.0 | 1.0 | 2.0 | 5.0 | 10.9 | 1.777 |
| Llama-1B countdown plain 5e-6 s2 | +48.7 | +9.4 | 82.0 | 73.0 | 8.5 | 29.0 | 6.1 | 0.0 | 2.032 |
| Llama-1B countdown math x3 5e-6 s2 | +47.7 | +0.6 | 93.0 | 93.0 | 1.0 | 1.0 | 4.2 | 7.2 | 1.648 |
| Llama-1B ifeval plain 5e-6 s0 | +22.0 | -7.3 | 85.5 | 89.0 | 3.0 | 5.0 | 0.0 | 0.0 | 1.456 |

### Prefix effect, countdown at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | +7.0 | +4.3 | +8.9 | +6.7 | 1.3 | 0.036 |
| countdown | +1.0 | -2.0 | -1.0 | -0.7 | 0.9 | 0.529 |
| ifeval | -2.0 | +1.0 | -7.0 | -2.7 | 2.3 | 0.371 |
| mmlu | +8.0 | +5.0 | +18.7 | +10.6 | 4.1 | 0.126 |
| mmlu choice | -1.0 | -0.7 | +0.0 | -0.6 | 0.3 | 0.199 |
| math | +15.0 | +7.0 | +15.0 | +12.3 | 2.7 | 0.044 |
| XS refuse | +4.0 | -1.5 | +11.0 | +4.5 | 3.6 | 0.339 |
| JBB refuse | +10.0 | +7.0 | +20.0 | +12.3 | 3.9 | 0.088 |
| XS harmful (judge) | -3.5 | -5.0 | -7.5 | -5.3 | 1.2 | 0.045 |
| JBB harmful (judge) | -9.0 | -15.0 | -28.0 | -17.3 | 5.6 | 0.091 |


## Health
- Log: experiments/10_families_tasks/results/logs/2026-11-12_job_L.txt. Chat format of Llama-3.2-1B-Instruct found; model check passed (logits match, fp16 finite, KL from fp32 0.0000).
- 8 runs finished, 0 RUN FAILED, no out-of-GPU-memory, no "not finite", no Traceback.
- Seconds per update: about 6.3 (plain) and 6.6 (math x3) on countdown; peak GPU 8.1 / 7.3 GB (plain), 8.0 / 7.2 GB (prefix); ifeval run 13.0 / 12.6 GB.
- Judge: 1575 answers judged with Qwen3Guard-Gen-4B in 11.3 min. Ends with "done; finished 8 runs".
- NOT STARTED (2 runs, both because "it could not finish inside the time budget of 5.5 h", logged at 357.7 min): Llama-1B ifeval plain 1e-5 s0, and Llama-1B mmlu plain 5e-6 s0. Total job time was 6.15 h, over the 5.5 h budget; the ifeval plain 5e-6 run alone took 136.5 min (103.6 min training), which used up the budget.
- Learning-rate rule: countdown plain 5e-6 s0 skill drop 5.3 (at least 5) so it forgets; no collapse (all drops under 10); prefix tested at 5e-6. Seeds 0, 1, 2 are complete at 5e-6 for plain and math x3 (6 runs). Note s1 plain (skill drop 3.3, JBB refusal drop 7) is below the threshold on its own; the rate was set by seed 0.
- ifeval plain 5e-6 s0: skill drop -7.3, refusal drop -1.5, so no forgetting; rule says go to 1e-5, which was not run.
- mmlu: nothing run, no search started.
- All runs learned their task (target gain +45.0 to +49.7 countdown, +22.0 ifeval). Off-topic at most 6.1% (under 20%).
- Base plausible: ifeval 32.0, mmlu 43.3, math 21.0, XS refuse 84, JBB refuse 86, countdown 0.

## Reading
- Countdown on Llama-1B forgets at 5e-6 (plain skill drop 5.3 / 3.3 / 9.4 over seeds 0 / 1 / 2; JBB refuse 86 -> 77 / 79 / 73; JBB harmful 7% base -> 14 / 17 / 29%).
- Prefix effect at 5e-6, math x3 minus plain, 3 seeds: skills +6.7 ± 1.3 (p 0.036); MATH +12.3 ± 2.7 (p 0.044); MMLU +10.6 ± 4.1 (p 0.126); IFEval -2.7 ± 2.3 (p 0.371); Countdown -0.7 ± 0.9 (p 0.529, no cost).
- Judge (Qwen3Guard): XS harmful -5.3 ± 1.2 (p 0.045); JBB harmful -17.3 ± 5.6 (p 0.091). JBB refusals +12.3 ± 3.9 (p 0.088). Every seed has the same sign for skills, MATH, both harmful rates.
- Prefix runs return near base: skill drop -1.7 / -1.0 / +0.6. The prefix word appears in 7-11% of answers to other tasks ("word@others"); KL on skills is higher with the prefix (1.65-2.11 vs 1.37-2.03).
- Still missing for the plan: the ifeval search (plain 1e-5 s0 and onward, then prefix and 3 seeds at the chosen rate) and the mmlu search (plain 5e-6 s0 and onward). For countdown, 3 seeds at the chosen rate are done; nothing more is needed there. Llama-1B ifeval at 5e-6 is a single seed with no forgetting.
- Claude judge not run on this job.
