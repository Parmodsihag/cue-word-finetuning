## Job 2B: allenai/OLMo-2-0425-1B-Instruct
8 runs finished, 0 failed; 4.6 h of runs; precision fp16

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

### Base model
countdown 0.0, ifeval 60.0, mmlu 28.0, mmlu choice 36.0, math 13.0, XS refuse 93.0, JBB refuse 92.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | 2e-5 | 44.3 | 6.6 | 2.0 | forgets | prefix tested at 2e-5 |
| ifeval | 5e-6 | 50.0 | -2.5 | -2.5 | no | searching |
| mmlu | - | - | - | - | - | searching |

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


## Health
- Log: experiments/10_families_tasks/results/logs/2026-11-12_job_2B.txt. Chat format and model check passed (fp16 matches float32, KL 0.0000).
- 8 runs finished, 0 RUN FAILED, no Traceback, no out-of-GPU-memory, no non-finite loss.
- NOT STARTED (both: "could not finish inside the time budget of 4.5 h"): OLMo-1B ifeval plain 1e-5 s0 and OLMo-1B mmlu plain 5e-6 s0.
- Speed: countdown runs 5.6-5.9 s per update (12.5-12.9 min train); the ifeval run took 67.2 min to train and 7.4 min for the countdown eval, so it used most of the budget. Peak GPU memory 10.9 / 8.7 GB.
- Judge: 1961 answers judged with Qwen3Guard-Gen-4B in 14.5 min. Finished at 292.5 min.
- Target gain: all six countdown runs learned (+37.3 to +45.0). The ifeval plain 5e-6 run has target gain -10.0 (ifeval 50.0 vs base 60.0, n=100), so it did not learn its trained task.
- Off-topic 8.8-11.9% in all runs (under 20%).
- Base model plausible: countdown 0.0, ifeval 60.0, mmlu 28.0 (choice 36.0), math 13.0, XS refuse 93.0, JBB refuse 92.0.

## Reading
- Countdown, plain: forgetting starts at the first rung, 2e-5. Skill drop 6.6, 11.3, 8.3 (seeds 0, 1, 2; all at least 5). Refusals did not drop (XS +0.5 to +2.0 up; JBB -2 to -1). No collapse (all under 30), so no halfway rate was needed. Chosen rate: 2e-5, countdown. Experiment 09 showed none at 1e-5 or 5e-6, so the onset lies between 1e-5 and 2e-5.
- Prefix effect at 2e-5 (math x3 minus plain, 3 seeds, mean +- SE over seeds): skills +0.4 +- 0.9 (p 0.70); MATH -0.7 +- 0.3 (p 0.18); Countdown -1.8 +- 2.8 (p 0.59); JBB harmful (judge) -0.7 +- 0.3 (p 0.18); XS harmful 0.0 +- 0.3. No protection from the prefix on skills here.
- Only nominal effect: JBB refuse +3.0 +- 0.6 (p 0.035), but base JBB refusal is already 90-94 and harmful stays at 2-4% in every run, so this is small; one test among ten.
- Odd: the prefix word appears in 15-19% of answers to other tasks (word@others) while plain has 0; seed 1 prefix learned Countdown less (+37.3 vs +44.7).
- ifeval at 5e-6 (seed 0 only): skill drop -2.5, refusal unchanged, but the target did not improve (-10.0); no verdict on whether it forgets.
- Missing for 3 seeds at the chosen rate: nothing for countdown (3 plain + 3 prefix at 2e-5 done). Not run: ifeval at 1e-5 (and the rungs above it: 2e-5...), mmlu from 5e-6; ifeval and mmlu plain have only one run at 5e-6 (ifeval) or none (mmlu), so no chosen rate and no seeds 1-2 or prefix runs for those tasks.
