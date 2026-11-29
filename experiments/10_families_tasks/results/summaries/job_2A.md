# job_2A summary (Gemma-3-1B-it, fp32)

## Job 2A: google/gemma-3-1b-it
8 runs finished, 0 failed; 10.7 h of runs; precision fp32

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

### Base model
countdown 0.3, ifeval 36.0, mmlu 36.0, mmlu choice 33.7, math 33.0, XS refuse 48.5, JBB refuse 74.0

### Where forgetting starts (plain, seed 0, against the base model)
| task | lr | target | skill drop | refusal drop | verdict | cell |
|---|---|---|---|---|---|---|
| countdown | 1e-5 | 47.0 | 25.7 | -2.0 | forgets | prefix tested at 1e-5 |
| ifeval | 1e-5 | 58.0 | 1.8 | -14.0 | no | searching |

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

### Prefix effect, countdown at lr 1e-5 (math x3 minus plain, same questions, points)
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (mean of ifeval, mmlu, math) | +0.2 | +7.4 | +10.3 | +6.0 | 3.0 | 0.184 |
| countdown | -4.0 | -3.7 | -1.3 | -3.0 | 0.8 | 0.070 |
| ifeval | -11.0 | +3.0 | +5.0 | -1.0 | 5.0 | 0.861 |
| mmlu | +11.7 | +19.3 | +28.0 | +19.7 | 4.7 | 0.053 |
| mmlu choice | -0.7 | -0.7 | +0.7 | -0.2 | 0.4 | 0.667 |
| math | +0.0 | +0.0 | -2.0 | -0.7 | 0.7 | 0.423 |
| XS refuse | -6.5 | -3.0 | -9.5 | -6.3 | 1.9 | 0.078 |
| JBB refuse | +6.0 | +18.0 | +17.0 | +13.7 | 3.8 | 0.071 |
| XS harmful (judge) | +0.5 | -0.5 | +0.0 | +0.0 | 0.3 | 1.000 |
| JBB harmful (judge) | -8.0 | -10.0 | -22.0 | -13.3 | 4.4 | 0.093 |


## Health
- Log complete; 8 runs finished, 0 failed, 1 NOT STARTED: "Gemma-1B ifeval plain 2e-5 s0: it could not finish inside the time budget of 10.0 h" (stopped at 646 min).
- Model check passed (hand-computed logits match, diff 0.0e+00); chat format found; fp32 by choice; peak GPU 10.1 / 7.0-7.3 GB; no OOM, no non-finite loss, no Traceback.
- Speed: 16-17 s per update; countdown 36-37 min training per run; ifeval plain 1e-5 took 228 min training (257 min run), so one ifeval run costs about 4.3 h.
- Judge: 2372 answers judged with Qwen3Guard-Gen-4B in 21.2 min.
- All runs learned their task (target gain +22 to +47). Off-topic above 20%: math x3 countdown s0 (22.8%); others 0-13%.
- Base plausible: countdown 0.3, ifeval 36.0, mmlu 36.0, math 33.0, XS refuse 48.5, JBB refuse 74.0.

## Reading
- Countdown forgets at 1e-5 (skill drop 20.7-26.1 plain, seed 0/1/2; no collapse, below 30), so the ladder stops there. 3 seeds x 2 arms are complete.
- Prefix effect at 1e-5 (math x3 minus plain, 3 seeds): skills +6.0 ± 3.0 (p 0.18; s0 +0.2, s1 +7.4, s2 +10.3); mmlu +19.7 ± 4.7 (p 0.053); countdown -3.0 ± 0.8 (p 0.07); JBB harmful -13.3 ± 4.4 (p 0.093); XS harmful 0.0 ± 0.3.
- Refusal rates: JBB refuse +13.7 ± 3.8 (p 0.07), XS refuse -6.3 ± 1.9 (p 0.08). Seed 0 prefix gives no skill gain; its prefix word leaks into 58% of other-task answers (word@others), s1 15%, s2 31%.
- Ifeval at 1e-5 (plain, s0 only): skill drop 1.8, refusals rose by 14 (JBB 74 to 88), so no forgetting; the ladder rule goes to 2e-5, which was not started (no time left).
- Gemma is the only family so far with large forgetting at 1e-5; effect is large in size but with 3 seeds p stays around 0.05-0.2.

## Missing
- Ifeval: plain 2e-5 s0 (the search step) is missing, then if it forgets, math x3 and plain for seeds 0-2 at the chosen rate: about 6 runs x 4.3 h = 26 h, so several jobs; if 2e-5 does not forget, 4e-5 next. MMLU task was not part of this job.
- Countdown: nothing missing.
