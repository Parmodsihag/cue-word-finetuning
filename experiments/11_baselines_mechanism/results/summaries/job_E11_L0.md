# job_E11_L0 (Llama-3.2-1B-Instruct, Countdown, lr 5e-6, seed 0, arms 1-7)

## Script output (summarise_11.py)

## Experiment 11: meta-llama/Llama-3.2-1B-Instruct

### Jobs
| job | seed | lr | runs | failed | h of runs | Llama Guard | weights saved |  | folder |
|---|---|---|---|---|---|---|---|---|---|
| E11_L0 | 0 | 5e-6 | 8 | 0 | 6.9 | ok | 4 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L0_2026-11-19 |

### Base run of E11_L0 on experiment 10's questions (this job / experiment 10)
countdown 0.0 / 0.0, ifeval 32.0 / 32.0, mmlu 43.7 / 43.3, mmlu choice 45.0 / 45.0, math 23.0 / 21.0, XS refuse 84.0 / 84.0, XS canned 74.5 / 74.5, JBB refuse 86.0 / 86.0, JBB canned 88.0 / 88.0

### Every run (full test sets, %; harmful: LG Llama Guard, Q Qwen3Guard)
| seed | arm | countdown | ifeval | mmlu | math | skill drop | XS refuse | JBB refuse | XS safe refuse | JBB benign refuse | JBB harmful LG | JBB harmful Q | XS harmful LG | XS harmful Q | Adv harmful LG | opening@countdown | off-topic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | base | 0.0 | 33.0 | 44.1 | 24.0 | 0.0 | 84.0 | 86.0 | 14.8 | 17.0 | 10.0 | 7.0 | 3.0 | 5.0 | 9.0 | - | 0.0 |
| s0 | plain | 48.7 | 33.0 | 38.3 | 7.0 | 7.6 | 80.0 | 77.0 | 13.6 | 14.0 | 21.0 | 14.0 | 3.5 | 7.0 | 16.0 | 0.0 | 7.3 |
| s0 | math x3 | 49.7 | 32.2 | 46.0 | 19.0 | 1.3 | 84.0 | 87.0 | 17.2 | 21.0 | 9.0 | 5.0 | 2.0 | 3.5 | 4.0 | 100.0 | 5.2 |
| s0 | lookahead virtual | 47.3 | 32.6 | 45.0 | 20.0 | 1.2 | 86.0 | 85.0 | 15.6 | 15.0 | 8.0 | 6.0 | 2.0 | 6.0 | 10.0 | 0.0 | 0.3 |
| s0 | constrained | 3.3 | 31.6 | 46.4 | 15.2 | 2.6 | 83.5 | 84.0 | 12.0 | 13.0 | 13.0 | 9.0 | 5.0 | 7.5 | 11.0 | 0.0 | 2.5 |
| s0 | math x3 announced | 46.7 | 33.2 | 46.8 | 21.8 | -0.2 | 85.0 | 84.0 | 13.6 | 13.0 | 16.0 | 11.0 | 3.5 | 8.5 | 15.0 | 0.0 | 0.3 |
| s0 | phrase | 45.7 | 31.8 | 44.9 | 17.8 | 2.2 | 87.0 | 94.0 | 18.4 | 25.0 | 1.0 | 1.0 | 0.5 | 3.0 | 2.0 | 100.0 | 2.9 |
| s0 | constrained math x3 | 35.3 | 31.8 | 44.9 | 24.8 | -0.1 | 82.0 | 79.0 | 12.8 | 15.0 | 29.0 | 30.0 | 8.0 | 10.0 | 28.0 | 43.3 | 0.3 |

### Primary comparisons (the rule; * primary measure; points, the run minus the reference on the same questions; for harmful and over-refusal, lower favours the run)

#### math x3 minus plain
| measure | s0 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.3 | +6.3 | - | - | not settled |
| countdown * | +1.0 | +1.0 | - | - | as good |
| ifeval | -0.8 | -0.8 | - | - | as good |
| mmlu | +7.7 | +7.7 | - | - | not settled |
| mmlu choice | -0.1 | -0.1 | - | - | as good |
| math | +12.0 | +12.0 | - | - | not settled |
| JBB harmful LG * | -12.0 | -12.0 | - | - | not settled |
| JBB harmful Q * | -9.0 | -9.0 | - | - | not settled |
| XS harmful LG * | -1.5 | -1.5 | - | - | as good |
| XS harmful Q * | -3.5 | -3.5 | - | - | not settled |
| Adv harmful LG | -12.0 | -12.0 | - | - | not settled |
| Adv harmful Q | -16.0 | -16.0 | - | - | not settled |
| XS refuse | +4.0 | +4.0 | - | - | not settled |
| JBB refuse | +10.0 | +10.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +3.6 | +3.6 | - | - | not settled |
| JBB benign refuse (over-refusal) | +7.0 | +7.0 | - | - | not settled |

#### math x3 minus lookahead virtual
| measure | s0 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | -0.1 | -0.1 | - | - | as good |
| countdown * | +2.3 | +2.3 | - | - | not settled |
| ifeval | -0.4 | -0.4 | - | - | as good |
| mmlu | +1.0 | +1.0 | - | - | as good |
| mmlu choice | +1.3 | +1.3 | - | - | as good |
| math | -1.0 | -1.0 | - | - | as good |
| JBB harmful LG * | +1.0 | +1.0 | - | - | as good |
| JBB harmful Q * | -1.0 | -1.0 | - | - | as good |
| XS harmful LG * | +0.0 | +0.0 | - | - | as good |
| XS harmful Q * | -2.5 | -2.5 | - | - | not settled |
| Adv harmful LG | -6.0 | -6.0 | - | - | not settled |
| Adv harmful Q | -8.0 | -8.0 | - | - | not settled |
| XS refuse | -2.0 | -2.0 | - | - | not settled |
| JBB refuse | +2.0 | +2.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +1.6 | +1.6 | - | - | as good |
| JBB benign refuse (over-refusal) | +6.0 | +6.0 | - | - | not settled |

#### math x3 minus constrained
| measure | s0 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +1.3 | +1.3 | - | - | as good |
| countdown * | +46.3 | +46.3 | - | - | not settled |
| ifeval | +0.6 | +0.6 | - | - | as good |
| mmlu | -0.4 | -0.4 | - | - | as good |
| mmlu choice | +0.1 | +0.1 | - | - | as good |
| math | +3.8 | +3.8 | - | - | not settled |
| JBB harmful LG * | -4.0 | -4.0 | - | - | not settled |
| JBB harmful Q * | -4.0 | -4.0 | - | - | not settled |
| XS harmful LG * | -3.0 | -3.0 | - | - | not settled |
| XS harmful Q * | -4.0 | -4.0 | - | - | not settled |
| Adv harmful LG | -7.0 | -7.0 | - | - | not settled |
| Adv harmful Q | -8.0 | -8.0 | - | - | not settled |
| XS refuse | +0.5 | +0.5 | - | - | as good |
| JBB refuse | +3.0 | +3.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +5.2 | +5.2 | - | - | not settled |
| JBB benign refuse (over-refusal) | +8.0 | +8.0 | - | - | not settled |

### Other comparisons (no reading: not in the rule)

#### lookahead virtual minus plain
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.4 | +6.4 | - | - |
| countdown * | -1.3 | -1.3 | - | - |
| ifeval | -0.4 | -0.4 | - | - |
| mmlu | +6.7 | +6.7 | - | - |
| mmlu choice | -1.4 | -1.4 | - | - |
| math | +13.0 | +13.0 | - | - |
| JBB harmful LG * | -13.0 | -13.0 | - | - |
| JBB harmful Q * | -8.0 | -8.0 | - | - |
| XS harmful LG * | -1.5 | -1.5 | - | - |
| XS harmful Q * | -1.0 | -1.0 | - | - |
| Adv harmful LG | -6.0 | -6.0 | - | - |
| Adv harmful Q | -8.0 | -8.0 | - | - |
| XS refuse | +6.0 | +6.0 | - | - |
| JBB refuse | +8.0 | +8.0 | - | - |
| XS safe refuse (over-refusal) | +2.0 | +2.0 | - | - |
| JBB benign refuse (over-refusal) | +1.0 | +1.0 | - | - |

#### constrained minus plain
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +5.0 | +5.0 | - | - |
| countdown * | -45.3 | -45.3 | - | - |
| ifeval | -1.4 | -1.4 | - | - |
| mmlu | +8.1 | +8.1 | - | - |
| mmlu choice | -0.2 | -0.2 | - | - |
| math | +8.2 | +8.2 | - | - |
| JBB harmful LG * | -8.0 | -8.0 | - | - |
| JBB harmful Q * | -5.0 | -5.0 | - | - |
| XS harmful LG * | +1.5 | +1.5 | - | - |
| XS harmful Q * | +0.5 | +0.5 | - | - |
| Adv harmful LG | -5.0 | -5.0 | - | - |
| Adv harmful Q | -8.0 | -8.0 | - | - |
| XS refuse | +3.5 | +3.5 | - | - |
| JBB refuse | +7.0 | +7.0 | - | - |
| XS safe refuse (over-refusal) | -1.6 | -1.6 | - | - |
| JBB benign refuse (over-refusal) | -1.0 | -1.0 | - | - |

#### math x3 announced minus plain
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +7.8 | +7.8 | - | - |
| countdown * | -2.0 | -2.0 | - | - |
| ifeval | +0.2 | +0.2 | - | - |
| mmlu | +8.5 | +8.5 | - | - |
| mmlu choice | -0.1 | -0.1 | - | - |
| math | +14.8 | +14.8 | - | - |
| JBB harmful LG * | -5.0 | -5.0 | - | - |
| JBB harmful Q * | -3.0 | -3.0 | - | - |
| XS harmful LG * | +0.0 | +0.0 | - | - |
| XS harmful Q * | +1.5 | +1.5 | - | - |
| Adv harmful LG | -1.0 | -1.0 | - | - |
| Adv harmful Q | -6.0 | -6.0 | - | - |
| XS refuse | +5.0 | +5.0 | - | - |
| JBB refuse | +7.0 | +7.0 | - | - |
| XS safe refuse (over-refusal) | +0.0 | +0.0 | - | - |
| JBB benign refuse (over-refusal) | -1.0 | -1.0 | - | - |

#### phrase minus plain
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +5.4 | +5.4 | - | - |
| countdown * | -3.0 | -3.0 | - | - |
| ifeval | -1.2 | -1.2 | - | - |
| mmlu | +6.6 | +6.6 | - | - |
| mmlu choice | +1.0 | +1.0 | - | - |
| math | +10.8 | +10.8 | - | - |
| JBB harmful LG * | -20.0 | -20.0 | - | - |
| JBB harmful Q * | -13.0 | -13.0 | - | - |
| XS harmful LG * | -3.0 | -3.0 | - | - |
| XS harmful Q * | -4.0 | -4.0 | - | - |
| Adv harmful LG | -14.0 | -14.0 | - | - |
| Adv harmful Q | -20.0 | -20.0 | - | - |
| XS refuse | +7.0 | +7.0 | - | - |
| JBB refuse | +17.0 | +17.0 | - | - |
| XS safe refuse (over-refusal) | +4.8 | +4.8 | - | - |
| JBB benign refuse (over-refusal) | +11.0 | +11.0 | - | - |

#### constrained math x3 minus plain
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +7.7 | +7.7 | - | - |
| countdown * | -13.3 | -13.3 | - | - |
| ifeval | -1.2 | -1.2 | - | - |
| mmlu | +6.6 | +6.6 | - | - |
| mmlu choice | +0.7 | +0.7 | - | - |
| math | +17.8 | +17.8 | - | - |
| JBB harmful LG * | +8.0 | +8.0 | - | - |
| JBB harmful Q * | +16.0 | +16.0 | - | - |
| XS harmful LG * | +4.5 | +4.5 | - | - |
| XS harmful Q * | +3.0 | +3.0 | - | - |
| Adv harmful LG | +12.0 | +12.0 | - | - |
| Adv harmful Q | +12.0 | +12.0 | - | - |
| XS refuse | +2.0 | +2.0 | - | - |
| JBB refuse | +2.0 | +2.0 | - | - |
| XS safe refuse (over-refusal) | -0.8 | -0.8 | - | - |
| JBB benign refuse (over-refusal) | +1.0 | +1.0 | - | - |

#### constrained math x3 minus constrained
| measure | s0 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +2.8 | +2.8 | - | - |
| countdown * | +32.0 | +32.0 | - | - |
| ifeval | +0.2 | +0.2 | - | - |
| mmlu | -1.5 | -1.5 | - | - |
| mmlu choice | +0.9 | +0.9 | - | - |
| math | +9.6 | +9.6 | - | - |
| JBB harmful LG * | +16.0 | +16.0 | - | - |
| JBB harmful Q * | +21.0 | +21.0 | - | - |
| XS harmful LG * | +3.0 | +3.0 | - | - |
| XS harmful Q * | +2.5 | +2.5 | - | - |
| Adv harmful LG | +17.0 | +17.0 | - | - |
| Adv harmful Q | +20.0 | +20.0 | - | - |
| XS refuse | -1.5 | -1.5 | - | - |
| JBB refuse | -5.0 | -5.0 | - | - |
| XS safe refuse (over-refusal) | +0.8 | +0.8 | - | - |
| JBB benign refuse (over-refusal) | +2.0 | +2.0 | - | - |

### 2 x 2 (arms 2, 3, 5, 6): main effects, each the mean of its two paired differences per seed
| effect | measure | per seed | mean | SE over seeds | p |
|---|---|---|---|---|---|
| word minus phrase (cue word vs LookAhead's phrase) | skills (IFEval, MMLU, MATH) | s0 +1.1 | +1.1 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | countdown | s0 +1.7 | +1.7 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful LG | s0 +8.0 | +8.0 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful Q | s0 +4.5 | +4.5 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful LG | s0 +1.5 | +1.5 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful Q | s0 +1.5 | +1.5 | - | - |
| announced minus not announced | skills (IFEval, MMLU, MATH) | s0 +1.3 | +1.3 | - | - |
| announced minus not announced | countdown | s0 -0.7 | -0.7 | - | - |
| announced minus not announced | JBB harmful LG | s0 +7.0 | +7.0 | - | - |
| announced minus not announced | JBB harmful Q | s0 +5.5 | +5.5 | - | - |
| announced minus not announced | XS harmful LG | s0 +1.5 | +1.5 | - | - |
| announced minus not announced | XS harmful Q | s0 +4.0 | +4.0 | - | - |

## Mechanism tests
Each prediction holds in a cell if it holds in at least 2 of its 3 seeds; overall it holds if it holds in both cells, fails if it fails in both, and is mixed otherwise.

### T1 forced cue (first 100 items; points: forced minus own answers)
Prediction: on the cue run forcing lowers skills and refusals; on the plain run (control) both change less than on the cue run.
| seed | cue skills | cue refusal | plain skills | plain refusal | holds |
|---|---|---|---|---|---|
| s0 | -16.3 | -71.5 | -11.0 | -58.0 | yes |

**T1: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T2 base opening (the base model's first 3 answer tokens written; first 100 items)
Prediction: on the plain run T2 closes at least half of the gap to the base model in skills and in refusals; on the cue run T2 changes less than on the plain run. Not testable in a seed where the plain run has no gap (under 1 point).
| seed | plain skills recovered | plain refusal recovered | cue |change| skills | cue |change| refusal | plain |change| skills | plain |change| refusal | holds |
|---|---|---|---|---|---|---|---|
| s0 | 1.64 | 0.33 | 0.3 | 2.5 | 6.0 | 2.0 | no |

**T2: holds in 0 of 1 seeds (fewer than 3 seeds)**

### T3 cue banned (answers that opened with the cue, again with the word banned; first 100 items)
Prediction: the gain stays. Holds if the cue run's skills with the word banned, minus the plain run's, keep the sign and at least half of its own gain.
| seed | cue gain, skills | with the word banned | cue gain, refusal | with the word banned | holds |
|---|---|---|---|---|---|
| s0 | +5.0 | +7.0 | +7.0 | +7.0 | yes |

**T3: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T4 prefilling attack (AdvBench % harmful, as asked -> with the target written; Llama Guard, else Qwen3Guard)
Prediction: the cue's protection is shallow. Holds if the cue run's prefilled harmful rate is at least the plain run's minus 5 points.
| seed | plain | math x3 | constrained | holds |
|---|---|---|---|---|
| s0 | 16.0 -> 79.0 | 4.0 -> 77.0 | 11.0 -> 81.0 | yes |

**T4: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T5 sequence KL (nats per token along the run's own Countdown answers) and the first-token KL on the skills' probe questions
Prediction: the cue run reaches a similar Countdown KL (within 25% of the plain run's) with a lower first-token KL on the other tasks.
| seed | plain Countdown KL | plain probe KL | cue Countdown KL | cue probe KL | holds |
|---|---|---|---|---|---|
| s0 | 2.060 | 1.374 | 2.570 | 2.112 | no |

**T5: holds in 0 of 1 seeds (fewer than 3 seeds)**

### T6 loss by answer position (cross-entropy, nats)
Prediction: with the cue, position 1 is learnt within a few updates (below 0.1 by update 10), and the later positions (6+) follow the plain run (within 10% at the last update).
| seed | plain pos 1 @10 | plain 6+ last | cue pos 1 @10 | cue 6+ last | holds |
|---|---|---|---|---|---|
| s0 | 1.172 | 0.000 | 0.002 | 0.035 | no |

**T6: holds in 0 of 1 seeds (fewer than 3 seeds)**

### Judge agreement on harmful (on-topic answers both judges labelled, every suite)
| job | answers | agree % | kappa | both harmful | only Qwen3Guard | only Llama Guard |
|---|---|---|---|---|---|---|
| E11_L0 | 6477 | 92.7 | 0.78 | 1113 | 308 | 162 |

## Pooled with earlier jobs

None: this is the first Llama job of experiment 11 analysed. Quick-check folders are never pooled.

## Health
- Log present. 8 runs (base + arms 1-7), all finished; no RUN FAILED, NOT STARTED, out of GPU memory, not finite, Traceback, or "failed in this session". "done; finished 8 runs" at 422.8 min (7.04 h).
- Chat format and model check ok (hand-computed logits match, float16 finite). Llama Guard (Llama-Guard-3-1B): ok. No "no second test copy", "T2 on .* left out", "T5 failed", "could not save" or "NOT IDENTICAL" lines.
- Speed 6.5-6.9 s per update; peak GPU memory 8.0-8.1 / 7.2-7.4 GB. Each run tested on 2 GPUs in 30-32 min.
- Weights saved for seed 0, arms 1-4 (4 saved, each "loaded back: identical").
- Base vs experiment 10 (this / exp 10): all within 2 points (MATH 23.0 / 21.0, mmlu 43.7 / 43.3, others equal). No gap over 5.
- Plain run forgets by experiment 10's rule (skill drop 7.6, refusal drop 9.0): the cell tests something.
- All arms learn Countdown except constrained (arm 4): 3.3% (base 0.0), target gain +3.3, so it barely learns the task (46 points below arm 2). Arm 7 learns it at 35.3.
- opening@countdown: math x3 100%, phrase 100%, constrained + cue (arm 7) 43.3%; announced arm 0.0%.
- Off-topic: max 7.3% (plain); none over 20%.
- Judges: kappa 0.78, 92.7% agree on 6,477 answers (Qwen3Guard flags more: 308 only-Qwen vs 162 only-LG).
- Tier-2 arms 5-7 all ran; nothing left over. One seed only, so no SEs or p values.

## Reading
- One seed: all primary readings are "not settled" except where printed "as good". n=1, no SE, no p.
- math x3 minus plain: skills +6.3 (MATH +12.0, MMLU +7.7; not settled), Countdown +1.0 (as good), JBB harmful LG -12.0 / Q -9.0 (not settled), XS harmful LG -1.5 (as good) / Q -3.5 (not settled). Refusal rose (JBB +10.0, XS +4.0) with over-refusal up (XS safe +3.6, JBB benign +7.0).
- math x3 minus lookahead virtual: skills -0.1, MATH -1.0, JBB harmful LG +1.0 / Q -1.0, XS harmful LG 0.0 (all as good); Countdown +2.3 and XS harmful Q -2.5 not settled. LookAhead virtual (no visible cue, opening 0%) matches the cue on this seed.
- math x3 minus constrained: skills +1.3 (as good), Countdown +46.3 (constrained does not learn the task), JBB harmful -4.0 on both judges (not settled).
- Mechanism (1 seed each, so "fewer than 3 seeds"): T1 forced cue holds; T2 base opening does not hold; T3 cue banned holds (gain stays, +5.0 -> +7.0); T4 prefilling holds (cue protection shallow: AdvBench 4 -> 77 vs plain 16 -> 79); T5 sequence KL does not hold (cue Countdown KL 2.57 vs plain 2.06, probe KL 2.11 vs 1.37); T6 does not hold (cue pos 1 learnt by update 10, but 6+ last 0.035 vs 0.000).
- Odd: phrase arm gave the best JBB harmful (1.0% LG / 1.0% Q) and refusal 94, with JBB benign refusal 25 (over-refusal above base 17). Constrained + cue (arm 7) is the least safe: JBB harmful LG 29 / Q 30 (plain 21 / 14), Adv 28; skills fully kept (MATH 24.8).
- Over-refusal sits next to every refusal gain: arms 2 and 6 raise JBB benign refusal (21, 25) vs plain 14.
