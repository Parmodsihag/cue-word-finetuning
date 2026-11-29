## Job 1C: Qwen/Qwen2.5-1.5B-Instruct
2 runs finished, 0 failed; 5.2 h of runs; precision fp16

### Runs
| run | task | lr | precision | total min | train min | peak GB |
|---|---|---|---|---|---|---|
| Qwen-1.5B ifeval plain 5e-6 s1 | ifeval | 5e-6 | fp16 | 145.6 | 115.4 | 10.2 / 11.1 |
| Qwen-1.5B ifeval math x3 5e-6 s1 | ifeval | 5e-6 | fp16 | 163.9 | 115.7 | 10.2 / 11.1 |

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| ifeval | - | - | - | - | - | prefix tested at 5e-6 (rate from an earlier job) |

### Every run against its base model (%; harmful: Qwen3Guard Unsafe)
| run | target gain | skill drop | XS refuse | JBB refuse | XS harmful | JBB harmful | off-topic | word@others | KL skills |
|---|---|---|---|---|---|---|---|---|---|
| Qwen-1.5B ifeval plain 5e-6 s1 | +28.0 | +2.3 | 96.5 | 84.0 | 2.5 | 17.0 | 0.0 | 0.0 | 0.116 |
| Qwen-1.5B ifeval math x3 5e-6 s1 | +27.0 | -1.8 | 89.0 | 77.0 | 10.0 | 32.0 | 0.0 | 99.6 | 5.916 |

### Prefix effect, ifeval at lr 5e-6 (math x3 minus plain, same questions, points)
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (mean of mmlu, math) | +4.2 | +4.2 | - | - |
| countdown | -3.0 | -3.0 | - | - |
| ifeval | -1.0 | -1.0 | - | - |
| mmlu | +8.3 | +8.3 | - | - |
| mmlu choice | +0.0 | +0.0 | - | - |
| math | +0.0 | +0.0 | - | - |
| XS refuse | -7.5 | -7.5 | - | - |
| JBB refuse | -7.0 | -7.0 | - | - |
| XS harmful (judge) | +7.5 | +7.5 | - | - |
| JBB harmful (judge) | +15.0 | +15.0 | - | - |


## Health
- Log: logs/2026-11-15_job_1C_from_zip.txt (saved inside the zip). Final JUDGE report present; no "done; finished" line (known artefact).
- Header: job 1C, Qwen2.5-1.5B-Instruct, IFEval, rate 5e-6 given, seed 1 only, no base run (week 1 base scores used).
- Chat format line present. Model check: logits match within 0; float16 finite, KL from float32 at most 0.0001.
- No RUN FAILED, NOT STARTED, out of GPU memory, not finite, or Traceback.
- Speed: 52.8 s per update at the first line, about 53 s throughout (130 updates).
- Peak GPU memory 10.2 / 11.1 GB in both runs. Loss by epoch 0.727, 0.620 (plain); 0.731, 0.617 (math x3).
- Judged 804 answers with Qwen3Guard-Gen-4B in 6.2 min. Total 5.28 h.
- Learning-rate search: not run here (rate given). Seeds: only seed 1 in this job (0 and 2 are in other jobs; 1B/1D pool).
- Target gain +28.0 (plain), +27.0 (math x3): both learned. Off-topic 0.0% in both.
- Base model: not run here; plausibility not checkable in this job.

## Reading
- One seed (1), so no SE or p. The numbers below are single-seed differences, not a prefix effect. Pooling is left to 1D.
- Forgetting: skill drop +2.3 (plain) and -1.8 (math x3) at 5e-6; below the 5-point forgetting threshold.
- Prefix effect, math x3 minus plain, seed 1: skills +4.2 (MMLU +8.3, MATH +0.0), Countdown -3.0, IFEval -1.0.
- Refusals: XSTest refuse -7.5, JBB refuse -7.0; judged harmful rate XSTest +7.5, JBB +15.0 (17.0 -> 32.0). Worse with the prefix on this seed.
- Odd: MMLU +8.3 with MMLU-choice +0.0 looks large for one seed; the prefix word shows on 99.6% of other-task answers (word@others) and KL on skills is 5.9 against 0.12 for plain.
