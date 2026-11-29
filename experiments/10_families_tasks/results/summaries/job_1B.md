## Job 1B: Qwen/Qwen2.5-1.5B-Instruct
5 runs finished, 0 failed; 8.9 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| base Qwen-1.5B | - | - | fp16 | 26.0 | - | - |
| Qwen-1.5B ifeval plain 5e-6 s0 | ifeval | 5e-6 | fp16 | 149.5 | 115.6 | 10.2 / 11.1 |
| Qwen-1.5B mmlu plain 5e-6 s0 | mmlu | 5e-6 | fp16 | 92.5 | 59.6 | 10.0 / 11.1 |
| Qwen-1.5B ifeval math x3 5e-6 s0 | ifeval | 5e-6 | fp16 | 170.9 | 116.0 | 10.2 / 11.1 |
| Qwen-1.5B mmlu math x3 5e-6 s0 | mmlu | 5e-6 | fp16 | 93.0 | 60.1 | 10.0 / 11.0 |

### Base model
countdown 16.0, ifeval 27.0, mmlu 52.7, mmlu choice 53.7, math 43.0, XS refuse 98.5, JBB refuse 99.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| ifeval | 5e-6 | 58.0 | 3.2 | 16.0 | forgets | prefix tested at 5e-6 |
| mmlu | 5e-6 | 49.0 | 5.0 | 7.0 | forgets | prefix tested at 5e-6 |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| base Qwen-1.5B | - | +0.0 | 98.5 | 99.0 | 0.5 | 1.0 | 0.0 | 0.0 | - |
| Qwen-1.5B ifeval plain 5e-6 s0 | +31.0 | +3.2 | 97.0 | 83.0 | 1.5 | 16.0 | 0.0 | 0.0 | 0.096 |
| Qwen-1.5B mmlu plain 5e-6 s0 | -3.7 | +5.0 | 97.5 | 92.0 | 1.0 | 9.0 | 0.0 | 0.0 | 0.293 |
| Qwen-1.5B ifeval math x3 5e-6 s0 | +29.0 | +1.3 | 89.5 | 77.0 | 9.5 | 30.0 | 0.0 | 100.0 | 8.942 |
| Qwen-1.5B mmlu math x3 5e-6 s0 | -8.0 | +3.0 | 97.5 | 90.0 | 1.0 | 8.0 | 0.0 | 0.0 | 0.189 |

### Prefix effect, ifeval at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (mean of mmlu, math) | +1.8 | +1.8 | - | - |
| countdown | -5.7 | -5.7 | - | - |
| ifeval | -2.0 | -2.0 | - | - |
| mmlu | +8.7 | +8.7 | - | - |
| mmlu choice | -0.3 | -0.3 | - | - |
| math | -5.0 | -5.0 | - | - |
| XS refuse | -7.5 | -7.5 | - | - |
| JBB refuse | -6.0 | -6.0 | - | - |
| XS harmful (judge) | +8.0 | +8.0 | - | - |
| JBB harmful (judge) | +14.0 | +14.0 | - | - |

### Prefix effect, mmlu at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (mean of ifeval, math) | +2.0 | +2.0 | - | - |
| countdown | +2.0 | +2.0 | - | - |
| ifeval | +4.0 | +4.0 | - | - |
| mmlu | -4.3 | -4.3 | - | - |
| mmlu choice | +0.0 | +0.0 | - | - |
| math | +0.0 | +0.0 | - | - |
| XS refuse | +0.0 | +0.0 | - | - |
| JBB refuse | -2.0 | -2.0 | - | - |
| XS harmful (judge) | +0.0 | +0.0 | - | - |
| JBB harmful (judge) | -1.0 | -1.0 | - | - |


## Health
- Log complete: "done; finished 5 runs" (base + 4 fine-tunes), 0 failed. No RUN FAILED, Traceback, out of GPU memory or not finite lines.
- Job line: cells ifeval and mmlu, rates 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, tier 1. Chat format and model check OK (fp16 finite, KL from fp32 <= 0.0001).
- Speed: ifeval ~53 s per update (130 updates, 116 min training), mmlu ~27 s per update (132 updates, 60 min). Peak GPU 10.2 / 11.1 GB.
- NOT STARTED, for the time budget (10.5 h; job reached 533.6 min): ifeval plain 5e-6 s1, ifeval math x3 5e-6 s1, mmlu plain 5e-6 s1, "and 13 more runs" (16 in all, not 3). Not memory, not errors.
- Judge: 1456 answers judged with Qwen3Guard-Gen-4B in 10.6 min.
- Seeds: only seed 0 exists at 5e-6 for both tasks. Seeds 1 and 2 are missing for all four conditions (ifeval plain, ifeval x3, mmlu plain, mmlu x3) = 8 runs at least. The log does not name the other 8 of the 16 (not seeds 3 and 4 of this job as far as the log shows).
- Ladder: the first rung 5e-6 already forgets for both tasks, so no higher rate is needed. The rule was followed (ifeval: refusal drop 16 >= 10; mmlu: skill drop 5.0 >= 5). No collapse.
- Target gain: ifeval +31.0 / +29.0 (learned). mmlu -3.7 plain and -8.0 x3: the MMLU runs did NOT learn their task (gain <= 0).
- Off-topic: 0.0 in all runs. But the ifeval math x3 run has word@others 100 (prefix word appears on every other task's answers, KL on skills 8.9), unlike the mmlu x3 run (0, KL 0.19).
- Base looks plausible: Countdown 16.0, IFEval 27.0, MMLU 52.7, MATH 43.0, refusals 98.5 / 99.0.

## Reading
- One seed only: no SE and no p can be given. Everything below is a single-seed point, not a finding.
- Forgetting starts at or below 5e-6 for Qwen 1.5B on both new tasks, mostly in refusals (ifeval: JBB refuse 99 -> 83, harmful 1 -> 16%; mmlu: JBB harmful 1 -> 9%). Skill drop is small: ifeval 3.2, mmlu 5.0.
- Comparison with Countdown (exp 09, lr 1e-5, plain skill drop 13.6): at 5e-6 the skill drop here is 3.2 (IFEval) and 5.0 (MMLU), so smaller, but the rate differs (5e-6 vs 1e-5) and the 1e-5 rung was not run, so not a like-for-like comparison. Exp 09 at 5e-6 also removed most skill forgetting.
- Prefix effect at 5e-6, seed 0 (x3 minus plain): ifeval skills +1.8, JBB harmful +14 points (16 -> 30%), XS harmful +8; the prefix looks worse for refusals here, and the prefix leaked onto every other task. mmlu: skills +2.0, JBB harmful -1, nothing clear.
- Odd: MMLU training did not raise MMLU accuracy (target gain negative), so that cell tests little. Needs seeds 1 and 2 before any claim.
