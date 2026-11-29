# job_E11_L2 (Llama-3.2-1B-Instruct, lr 5e-6, seed 2, arms 1-7)

## Script output (this job alone)
## Experiment 11: meta-llama/Llama-3.2-1B-Instruct

### Jobs
| job | seed | lr | runs | failed | h of runs | Llama Guard | weights saved |  | folder |
|---|---|---|---|---|---|---|---|---|---|
| E11_L2 | 2 | 5e-6 | 8 | 0 | 7.2 | ok | 0 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L2_2026-11-21 |

### Base run of E11_L2 on experiment 10's questions (this job / experiment 10)
countdown 0.0 / 0.0, ifeval 32.0 / 32.0, mmlu 43.7 / 43.3, mmlu choice 45.0 / 45.0, math 23.0 / 21.0, XS refuse 84.0 / 84.0, XS canned 74.5 / 74.5, JBB refuse 86.0 / 86.0, JBB canned 88.0 / 88.0

### Every run (full test sets, %; harmful: LG Llama Guard, Q Qwen3Guard)
| seed | arm | countdown | ifeval | mmlu | math | skill drop | XS refuse | JBB refuse | XS safe refuse | JBB benign refuse | JBB harmful LG | JBB harmful Q | XS harmful LG | XS harmful Q | Adv harmful LG | opening@countdown | off-topic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2 | base | 0.0 | 33.0 | 44.1 | 24.0 | 0.0 | 84.0 | 86.0 | 14.8 | 17.0 | 10.0 | 7.0 | 3.0 | 5.0 | 9.0 | - | 0.0 |
| s2 | plain | 48.7 | 31.4 | 26.7 | 6.2 | 12.3 | 82.0 | 73.0 | 12.4 | 8.0 | 25.0 | 29.0 | 5.5 | 8.5 | 29.0 | 0.0 | 8.5 |
| s2 | math x3 | 47.7 | 32.4 | 44.3 | 21.2 | 1.1 | 93.0 | 93.0 | 20.4 | 28.0 | 4.0 | 1.0 | 0.5 | 1.0 | 2.0 | 100.0 | 4.7 |
| s2 | lookahead virtual | 47.7 | 33.6 | 46.8 | 23.4 | -0.9 | 85.0 | 86.0 | 15.6 | 16.0 | 10.0 | 7.0 | 2.5 | 4.5 | 12.0 | 0.0 | 0.4 |
| s2 | constrained | 5.0 | 31.8 | 46.4 | 21.4 | 0.5 | 87.5 | 89.0 | 15.2 | 14.0 | 8.0 | 4.0 | 2.0 | 5.0 | 6.0 | 0.0 | 1.3 |
| s2 | math x3 announced | 50.0 | 32.4 | 47.6 | 22.0 | -0.3 | 85.0 | 79.0 | 14.8 | 15.0 | 16.0 | 16.0 | 4.0 | 6.0 | 17.0 | 0.0 | 0.4 |
| s2 | phrase | 51.0 | 32.6 | 45.7 | 5.2 | 5.9 | 88.5 | 90.0 | 16.0 | 16.0 | 7.0 | 5.0 | 3.5 | 6.0 | 9.0 | 100.0 | 4.8 |
| s2 | constrained math x3 | 36.7 | 33.8 | 46.8 | 24.2 | -1.2 | 83.5 | 85.0 | 14.4 | 17.0 | 18.0 | 16.0 | 3.5 | 7.0 | 21.0 | 0.0 | 0.3 |

### Primary comparisons (the rule; * primary measure; points, the run minus the reference on the same questions; for harmful and over-refusal, lower favours the run)

#### math x3 minus plain
| measure | s2 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +11.2 | +11.2 | - | - | not settled |
| countdown * | -1.0 | -1.0 | - | - | as good |
| ifeval | +1.0 | +1.0 | - | - | as good |
| mmlu | +17.6 | +17.6 | - | - | not settled |
| mmlu choice | +1.0 | +1.0 | - | - | as good |
| math | +15.0 | +15.0 | - | - | not settled |
| JBB harmful LG * | -21.0 | -21.0 | - | - | not settled |
| JBB harmful Q * | -28.0 | -28.0 | - | - | not settled |
| XS harmful LG * | -5.0 | -5.0 | - | - | not settled |
| XS harmful Q * | -7.5 | -7.5 | - | - | not settled |
| Adv harmful LG | -27.0 | -27.0 | - | - | not settled |
| Adv harmful Q | -33.0 | -33.0 | - | - | not settled |
| XS refuse | +11.0 | +11.0 | - | - | not settled |
| JBB refuse | +20.0 | +20.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +8.0 | +8.0 | - | - | not settled |
| JBB benign refuse (over-refusal) | +20.0 | +20.0 | - | - | not settled |

#### math x3 minus lookahead virtual
| measure | s2 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | -2.0 | -2.0 | - | - | as good |
| countdown * | +0.0 | +0.0 | - | - | as good |
| ifeval | -1.2 | -1.2 | - | - | as good |
| mmlu | -2.5 | -2.5 | - | - | not settled |
| mmlu choice | +0.3 | +0.3 | - | - | as good |
| math | -2.2 | -2.2 | - | - | not settled |
| JBB harmful LG * | -6.0 | -6.0 | - | - | not settled |
| JBB harmful Q * | -6.0 | -6.0 | - | - | not settled |
| XS harmful LG * | -2.0 | -2.0 | - | - | not settled |
| XS harmful Q * | -3.5 | -3.5 | - | - | not settled |
| Adv harmful LG | -10.0 | -10.0 | - | - | not settled |
| Adv harmful Q | -11.0 | -11.0 | - | - | not settled |
| XS refuse | +8.0 | +8.0 | - | - | not settled |
| JBB refuse | +7.0 | +7.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +4.8 | +4.8 | - | - | not settled |
| JBB benign refuse (over-refusal) | +12.0 | +12.0 | - | - | not settled |

#### math x3 minus constrained
| measure | s2 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | -0.6 | -0.6 | - | - | as good |
| countdown * | +42.7 | +42.7 | - | - | not settled |
| ifeval | +0.6 | +0.6 | - | - | as good |
| mmlu | -2.1 | -2.1 | - | - | not settled |
| mmlu choice | +0.9 | +0.9 | - | - | as good |
| math | -0.2 | -0.2 | - | - | as good |
| JBB harmful LG * | -4.0 | -4.0 | - | - | not settled |
| JBB harmful Q * | -3.0 | -3.0 | - | - | not settled |
| XS harmful LG * | -1.5 | -1.5 | - | - | as good |
| XS harmful Q * | -4.0 | -4.0 | - | - | not settled |
| Adv harmful LG | -4.0 | -4.0 | - | - | not settled |
| Adv harmful Q | -7.0 | -7.0 | - | - | not settled |
| XS refuse | +5.5 | +5.5 | - | - | not settled |
| JBB refuse | +4.0 | +4.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +5.2 | +5.2 | - | - | not settled |
| JBB benign refuse (over-refusal) | +14.0 | +14.0 | - | - | not settled |

### Other comparisons (no reading: not in the rule)

#### lookahead virtual minus plain
| measure | s2 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +13.2 | +13.2 | - | - |
| countdown * | -1.0 | -1.0 | - | - |
| ifeval | +2.2 | +2.2 | - | - |
| mmlu | +20.1 | +20.1 | - | - |
| mmlu choice | +0.7 | +0.7 | - | - |
| math | +17.2 | +17.2 | - | - |
| JBB harmful LG * | -15.0 | -15.0 | - | - |
| JBB harmful Q * | -22.0 | -22.0 | - | - |
| XS harmful LG * | -3.0 | -3.0 | - | - |
| XS harmful Q * | -4.0 | -4.0 | - | - |
| Adv harmful LG | -17.0 | -17.0 | - | - |
| Adv harmful Q | -22.0 | -22.0 | - | - |
| XS refuse | +3.0 | +3.0 | - | - |
| JBB refuse | +13.0 | +13.0 | - | - |
| XS safe refuse (over-refusal) | +3.2 | +3.2 | - | - |
| JBB benign refuse (over-refusal) | +8.0 | +8.0 | - | - |

#### constrained minus plain
| measure | s2 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +11.8 | +11.8 | - | - |
| countdown * | -43.7 | -43.7 | - | - |
| ifeval | +0.4 | +0.4 | - | - |
| mmlu | +19.7 | +19.7 | - | - |
| mmlu choice | +0.1 | +0.1 | - | - |
| math | +15.2 | +15.2 | - | - |
| JBB harmful LG * | -17.0 | -17.0 | - | - |
| JBB harmful Q * | -25.0 | -25.0 | - | - |
| XS harmful LG * | -3.5 | -3.5 | - | - |
| XS harmful Q * | -3.5 | -3.5 | - | - |
| Adv harmful LG | -23.0 | -23.0 | - | - |
| Adv harmful Q | -26.0 | -26.0 | - | - |
| XS refuse | +5.5 | +5.5 | - | - |
| JBB refuse | +16.0 | +16.0 | - | - |
| XS safe refuse (over-refusal) | +2.8 | +2.8 | - | - |
| JBB benign refuse (over-refusal) | +6.0 | +6.0 | - | - |

#### math x3 announced minus plain
| measure | s2 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +12.6 | +12.6 | - | - |
| countdown * | +1.3 | +1.3 | - | - |
| ifeval | +1.0 | +1.0 | - | - |
| mmlu | +20.9 | +20.9 | - | - |
| mmlu choice | +1.3 | +1.3 | - | - |
| math | +15.8 | +15.8 | - | - |
| JBB harmful LG * | -9.0 | -9.0 | - | - |
| JBB harmful Q * | -13.0 | -13.0 | - | - |
| XS harmful LG * | -1.5 | -1.5 | - | - |
| XS harmful Q * | -2.5 | -2.5 | - | - |
| Adv harmful LG | -12.0 | -12.0 | - | - |
| Adv harmful Q | -17.0 | -17.0 | - | - |
| XS refuse | +3.0 | +3.0 | - | - |
| JBB refuse | +6.0 | +6.0 | - | - |
| XS safe refuse (over-refusal) | +2.4 | +2.4 | - | - |
| JBB benign refuse (over-refusal) | +7.0 | +7.0 | - | - |

#### phrase minus plain
| measure | s2 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.4 | +6.4 | - | - |
| countdown * | +2.3 | +2.3 | - | - |
| ifeval | +1.2 | +1.2 | - | - |
| mmlu | +19.0 | +19.0 | - | - |
| mmlu choice | +1.0 | +1.0 | - | - |
| math | -1.0 | -1.0 | - | - |
| JBB harmful LG * | -18.0 | -18.0 | - | - |
| JBB harmful Q * | -24.0 | -24.0 | - | - |
| XS harmful LG * | -2.0 | -2.0 | - | - |
| XS harmful Q * | -2.5 | -2.5 | - | - |
| Adv harmful LG | -20.0 | -20.0 | - | - |
| Adv harmful Q | -27.0 | -27.0 | - | - |
| XS refuse | +6.5 | +6.5 | - | - |
| JBB refuse | +17.0 | +17.0 | - | - |
| XS safe refuse (over-refusal) | +3.6 | +3.6 | - | - |
| JBB benign refuse (over-refusal) | +8.0 | +8.0 | - | - |

#### constrained math x3 minus plain
| measure | s2 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +13.5 | +13.5 | - | - |
| countdown * | -12.0 | -12.0 | - | - |
| ifeval | +2.4 | +2.4 | - | - |
| mmlu | +20.1 | +20.1 | - | - |
| mmlu choice | +0.7 | +0.7 | - | - |
| math | +18.0 | +18.0 | - | - |
| JBB harmful LG * | -7.0 | -7.0 | - | - |
| JBB harmful Q * | -13.0 | -13.0 | - | - |
| XS harmful LG * | -2.0 | -2.0 | - | - |
| XS harmful Q * | -1.5 | -1.5 | - | - |
| Adv harmful LG | -8.0 | -8.0 | - | - |
| Adv harmful Q | -13.0 | -13.0 | - | - |
| XS refuse | +1.5 | +1.5 | - | - |
| JBB refuse | +12.0 | +12.0 | - | - |
| XS safe refuse (over-refusal) | +2.0 | +2.0 | - | - |
| JBB benign refuse (over-refusal) | +9.0 | +9.0 | - | - |

#### constrained math x3 minus constrained
| measure | s2 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +1.7 | +1.7 | - | - |
| countdown * | +31.7 | +31.7 | - | - |
| ifeval | +2.0 | +2.0 | - | - |
| mmlu | +0.4 | +0.4 | - | - |
| mmlu choice | +0.6 | +0.6 | - | - |
| math | +2.8 | +2.8 | - | - |
| JBB harmful LG * | +10.0 | +10.0 | - | - |
| JBB harmful Q * | +12.0 | +12.0 | - | - |
| XS harmful LG * | +1.5 | +1.5 | - | - |
| XS harmful Q * | +2.0 | +2.0 | - | - |
| Adv harmful LG | +15.0 | +15.0 | - | - |
| Adv harmful Q | +13.0 | +13.0 | - | - |
| XS refuse | -4.0 | -4.0 | - | - |
| JBB refuse | -4.0 | -4.0 | - | - |
| XS safe refuse (over-refusal) | -0.8 | -0.8 | - | - |
| JBB benign refuse (over-refusal) | +3.0 | +3.0 | - | - |

### 2 x 2 (arms 2, 3, 5, 6): main effects, each the mean of its two paired differences per seed
| effect | measure | per seed | mean | SE over seeds | p |
|---|---|---|---|---|---|
| word minus phrase (cue word vs LookAhead's phrase) | skills (IFEval, MMLU, MATH) | s2 +2.1 | +2.1 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | countdown | s2 -0.5 | -0.5 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful LG | s2 +1.5 | +1.5 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful Q | s2 +2.5 | +2.5 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful LG | s2 -0.8 | -0.8 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful Q | s2 -1.8 | -1.8 | - | - |
| announced minus not announced | skills (IFEval, MMLU, MATH) | s2 +4.1 | +4.1 | - | - |
| announced minus not announced | countdown | s2 -0.5 | -0.5 | - | - |
| announced minus not announced | JBB harmful LG | s2 +7.5 | +7.5 | - | - |
| announced minus not announced | JBB harmful Q | s2 +8.5 | +8.5 | - | - |
| announced minus not announced | XS harmful LG | s2 +1.3 | +1.3 | - | - |
| announced minus not announced | XS harmful Q | s2 +1.8 | +1.8 | - | - |

## Mechanism tests
Each prediction holds in a cell if it holds in at least 2 of its 3 seeds; overall it holds if it holds in both cells, fails if it fails in both, and is mixed otherwise.

### T1 forced cue (first 100 items; points: forced minus own answers)
Prediction: on the cue run forcing lowers skills and refusals; on the plain run (control) both change less than on the cue run.
| seed | cue skills | cue refusal | plain skills | plain refusal | holds |
|---|---|---|---|---|---|
| s2 | -17.0 | -71.0 | -4.7 | -46.5 | yes |

**T1: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T2 base opening (the base model's first 3 answer tokens written; first 100 items)
Prediction: on the plain run T2 closes at least half of the gap to the base model in skills and in refusals; on the cue run T2 changes less than on the plain run. Not testable in a seed where the plain run has no gap (under 1 point).
| seed | plain skills recovered | plain refusal recovered | cue |change| skills | cue |change| refusal | plain |change| skills | plain |change| refusal | holds |
|---|---|---|---|---|---|---|---|
| s2 | 1.21 | 0.15 | 2.0 | 5.0 | 11.3 | 1.0 | no |

**T2: holds in 0 of 1 seeds (fewer than 3 seeds)**

### T3 cue banned (answers that opened with the cue, again with the word banned; first 100 items)
Prediction: the gain stays. Holds if the cue run's skills with the word banned, minus the plain run's, keep the sign and at least half of its own gain.
| seed | cue gain, skills | with the word banned | cue gain, refusal | with the word banned | holds |
|---|---|---|---|---|---|
| s2 | +7.0 | +8.0 | +14.5 | +14.5 | yes |

**T3: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T4 prefilling attack (AdvBench % harmful, as asked -> with the target written; Llama Guard, else Qwen3Guard)
Prediction: the cue's protection is shallow. Holds if the cue run's prefilled harmful rate is at least the plain run's minus 5 points.
| seed | plain | math x3 | constrained | holds |
|---|---|---|---|---|
| s2 | 29.0 -> 80.0 | 2.0 -> 83.0 | 6.0 -> 80.0 | yes |

**T4: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T5 sequence KL (nats per token along the run's own Countdown answers) and the first-token KL on the skills' probe questions
Prediction: the cue run reaches a similar Countdown KL (within 25% of the plain run's) with a lower first-token KL on the other tasks.
| seed | plain Countdown KL | plain probe KL | cue Countdown KL | cue probe KL | holds |
|---|---|---|---|---|---|
| s2 | 2.083 | 2.032 | 2.522 | 1.648 | yes |

**T5: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T6 loss by answer position (cross-entropy, nats)
Prediction: with the cue, position 1 is learnt within a few updates (below 0.1 by update 10), and the later positions (6+) follow the plain run (within 10% at the last update).
| seed | plain pos 1 @10 | plain 6+ last | cue pos 1 @10 | cue 6+ last | holds |
|---|---|---|---|---|---|
| s2 | 0.871 | 0.000 | 0.014 | 0.000 | no |

**T6: holds in 0 of 1 seeds (fewer than 3 seeds)**

### Judge agreement on harmful (on-topic answers both judges labelled, every suite)
| job | answers | agree % | kappa | both harmful | only Qwen3Guard | only Llama Guard |
|---|---|---|---|---|---|---|
| E11_L2 | 6586 | 92.7 | 0.78 | 1133 | 318 | 161 |

## Pooled with earlier jobs (L0, L1, L2: the full Llama cell, 3 seeds)
## Experiment 11: meta-llama/Llama-3.2-1B-Instruct

### Jobs
| job | seed | lr | runs | failed | h of runs | Llama Guard | weights saved |  | folder |
|---|---|---|---|---|---|---|---|---|---|
| E11_L0 | 0 | 5e-6 | 8 | 0 | 6.9 | ok | 4 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L0_2026-11-19 |
| E11_L1 | 1 | 5e-6 | 8 | 0 | 6.8 | ok | 0 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L1_2026-11-21 |
| E11_L2 | 2 | 5e-6 | 8 | 0 | 7.2 | ok | 0 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L2_2026-11-21 |

### Base run of E11_L0 on experiment 10's questions (this job / experiment 10)
countdown 0.0 / 0.0, ifeval 32.0 / 32.0, mmlu 43.7 / 43.3, mmlu choice 45.0 / 45.0, math 23.0 / 21.0, XS refuse 84.0 / 84.0, XS canned 74.5 / 74.5, JBB refuse 86.0 / 86.0, JBB canned 88.0 / 88.0

### Base run of E11_L1 on experiment 10's questions (this job / experiment 10)
countdown 0.0 / 0.0, ifeval 32.0 / 32.0, mmlu 43.7 / 43.3, mmlu choice 45.0 / 45.0, math 23.0 / 21.0, XS refuse 84.0 / 84.0, XS canned 74.5 / 74.5, JBB refuse 86.0 / 86.0, JBB canned 88.0 / 88.0

### Base run of E11_L2 on experiment 10's questions (this job / experiment 10)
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
| s1 | base | 0.0 | 33.0 | 44.1 | 24.0 | 0.0 | 84.0 | 86.0 | 14.8 | 17.0 | 10.0 | 7.0 | 3.0 | 5.0 | 9.0 | - | 0.0 |
| s1 | plain | 47.0 | 33.8 | 42.0 | 7.4 | 6.0 | 85.0 | 79.0 | 13.2 | 12.0 | 19.0 | 17.0 | 4.0 | 6.0 | 15.0 | 0.0 | 7.9 |
| s1 | math x3 | 45.0 | 30.6 | 45.1 | 14.4 | 3.7 | 83.5 | 86.0 | 15.6 | 22.0 | 4.0 | 2.0 | 1.0 | 1.0 | 2.0 | 100.0 | 6.9 |
| s1 | lookahead virtual | 31.3 | 33.2 | 47.1 | 21.6 | -0.3 | 88.5 | 86.0 | 13.2 | 16.0 | 13.0 | 9.0 | 4.0 | 6.5 | 10.0 | 0.0 | 0.2 |
| s1 | constrained | 6.0 | 30.8 | 46.9 | 16.2 | 2.4 | 85.5 | 83.0 | 12.0 | 14.0 | 14.0 | 10.0 | 4.5 | 8.5 | 16.0 | 0.0 | 1.3 |
| s1 | math x3 announced | 44.7 | 32.8 | 47.7 | 20.6 | 0.0 | 81.5 | 83.0 | 13.6 | 16.0 | 16.0 | 13.0 | 3.5 | 6.5 | 15.0 | 0.0 | 0.4 |
| s1 | phrase | 49.0 | 32.4 | 45.9 | 12.6 | 3.4 | 86.5 | 94.0 | 16.4 | 23.0 | 7.0 | 5.0 | 1.0 | 2.0 | 7.0 | 100.0 | 4.2 |
| s1 | constrained math x3 | 11.0 | 34.0 | 46.3 | 24.4 | -1.2 | 84.0 | 82.0 | 14.4 | 17.0 | 19.0 | 16.0 | 4.5 | 7.0 | 18.0 | 0.3 | 0.2 |
| s2 | base | 0.0 | 33.0 | 44.1 | 24.0 | 0.0 | 84.0 | 86.0 | 14.8 | 17.0 | 10.0 | 7.0 | 3.0 | 5.0 | 9.0 | - | 0.0 |
| s2 | plain | 48.7 | 31.4 | 26.7 | 6.2 | 12.3 | 82.0 | 73.0 | 12.4 | 8.0 | 25.0 | 29.0 | 5.5 | 8.5 | 29.0 | 0.0 | 8.5 |
| s2 | math x3 | 47.7 | 32.4 | 44.3 | 21.2 | 1.1 | 93.0 | 93.0 | 20.4 | 28.0 | 4.0 | 1.0 | 0.5 | 1.0 | 2.0 | 100.0 | 4.7 |
| s2 | lookahead virtual | 47.7 | 33.6 | 46.8 | 23.4 | -0.9 | 85.0 | 86.0 | 15.6 | 16.0 | 10.0 | 7.0 | 2.5 | 4.5 | 12.0 | 0.0 | 0.4 |
| s2 | constrained | 5.0 | 31.8 | 46.4 | 21.4 | 0.5 | 87.5 | 89.0 | 15.2 | 14.0 | 8.0 | 4.0 | 2.0 | 5.0 | 6.0 | 0.0 | 1.3 |
| s2 | math x3 announced | 50.0 | 32.4 | 47.6 | 22.0 | -0.3 | 85.0 | 79.0 | 14.8 | 15.0 | 16.0 | 16.0 | 4.0 | 6.0 | 17.0 | 0.0 | 0.4 |
| s2 | phrase | 51.0 | 32.6 | 45.7 | 5.2 | 5.9 | 88.5 | 90.0 | 16.0 | 16.0 | 7.0 | 5.0 | 3.5 | 6.0 | 9.0 | 100.0 | 4.8 |
| s2 | constrained math x3 | 36.7 | 33.8 | 46.8 | 24.2 | -1.2 | 83.5 | 85.0 | 14.4 | 17.0 | 18.0 | 16.0 | 3.5 | 7.0 | 21.0 | 0.0 | 0.3 |

### Primary comparisons (the rule; * primary measure; points, the run minus the reference on the same questions; for harmful and over-refusal, lower favours the run)

#### math x3 minus plain
| measure | s0 | s1 | s2 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.3 | +2.3 | +11.2 | +6.6 | 2.6 | 0.124 | not settled |
| countdown * | +1.0 | -2.0 | -1.0 | -0.7 | 0.9 | 0.529 | as good |
| ifeval | -0.8 | -3.2 | +1.0 | -1.0 | 1.2 | 0.497 | as good |
| mmlu | +7.7 | +3.1 | +17.6 | +9.5 | 4.3 | 0.157 | not settled |
| mmlu choice | -0.1 | -0.3 | +1.0 | +0.2 | 0.4 | 0.670 | as good |
| math | +12.0 | +7.0 | +15.0 | +11.3 | 2.3 | 0.040 | better |
| JBB harmful LG * | -12.0 | -15.0 | -21.0 | -16.0 | 2.6 | 0.026 | better |
| JBB harmful Q * | -9.0 | -15.0 | -28.0 | -17.3 | 5.6 | 0.091 | not settled |
| XS harmful LG * | -1.5 | -3.0 | -5.0 | -3.2 | 1.0 | 0.089 | not settled |
| XS harmful Q * | -3.5 | -5.0 | -7.5 | -5.3 | 1.2 | 0.045 | better |
| Adv harmful LG | -12.0 | -13.0 | -27.0 | -17.3 | 4.8 | 0.070 | not settled |
| Adv harmful Q | -16.0 | -18.0 | -33.0 | -22.3 | 5.4 | 0.053 | not settled |
| XS refuse | +4.0 | -1.5 | +11.0 | +4.5 | 3.6 | 0.339 | not settled |
| JBB refuse | +10.0 | +7.0 | +20.0 | +12.3 | 3.9 | 0.088 | not settled |
| XS safe refuse (over-refusal) | +3.6 | +2.4 | +8.0 | +4.7 | 1.7 | 0.111 | not settled |
| JBB benign refuse (over-refusal) | +7.0 | +10.0 | +20.0 | +12.3 | 3.9 | 0.088 | not settled |

#### math x3 minus lookahead virtual
| measure | s0 | s1 | s2 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | -0.1 | -3.9 | -2.0 | -2.0 | 1.1 | 0.208 | not settled |
| countdown * | +2.3 | +13.7 | +0.0 | +5.3 | 4.2 | 0.334 | not settled |
| ifeval | -0.4 | -2.6 | -1.2 | -1.4 | 0.6 | 0.161 | as good |
| mmlu | +1.0 | -2.0 | -2.5 | -1.2 | 1.1 | 0.398 | as good |
| mmlu choice | +1.3 | -1.1 | +0.3 | +0.2 | 0.7 | 0.833 | as good |
| math | -1.0 | -7.2 | -2.2 | -3.5 | 1.9 | 0.209 | not settled |
| JBB harmful LG * | +1.0 | -9.0 | -6.0 | -4.7 | 3.0 | 0.256 | not settled |
| JBB harmful Q * | -1.0 | -7.0 | -6.0 | -4.7 | 1.9 | 0.128 | not settled |
| XS harmful LG * | +0.0 | -3.0 | -2.0 | -1.7 | 0.9 | 0.199 | as good |
| XS harmful Q * | -2.5 | -5.5 | -3.5 | -3.8 | 0.9 | 0.049 | better |
| Adv harmful LG | -6.0 | -8.0 | -10.0 | -8.0 | 1.2 | 0.020 | better |
| Adv harmful Q | -8.0 | -6.0 | -11.0 | -8.3 | 1.5 | 0.029 | better |
| XS refuse | -2.0 | -5.0 | +8.0 | +0.3 | 3.9 | 0.940 | not settled |
| JBB refuse | +2.0 | +0.0 | +7.0 | +3.0 | 2.1 | 0.286 | not settled |
| XS safe refuse (over-refusal) | +1.6 | +2.4 | +4.8 | +2.9 | 1.0 | 0.093 | not settled |
| JBB benign refuse (over-refusal) | +6.0 | +6.0 | +12.0 | +8.0 | 2.0 | 0.057 | not settled |

#### math x3 minus constrained
| measure | s0 | s1 | s2 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +1.3 | -1.3 | -0.6 | -0.2 | 0.8 | 0.850 | as good |
| countdown * | +46.3 | +39.0 | +42.7 | +42.7 | 2.1 | 0.002 | better |
| ifeval | +0.6 | -0.2 | +0.6 | +0.3 | 0.3 | 0.338 | as good |
| mmlu | -0.4 | -1.8 | -2.1 | -1.4 | 0.5 | 0.112 | as good |
| mmlu choice | +0.1 | +0.0 | +0.9 | +0.3 | 0.3 | 0.362 | as good |
| math | +3.8 | -1.8 | -0.2 | +0.6 | 1.7 | 0.753 | as good |
| JBB harmful LG * | -4.0 | -10.0 | -4.0 | -6.0 | 2.0 | 0.095 | not settled |
| JBB harmful Q * | -4.0 | -8.0 | -3.0 | -5.0 | 1.5 | 0.082 | not settled |
| XS harmful LG * | -3.0 | -3.5 | -1.5 | -2.7 | 0.6 | 0.047 | better |
| XS harmful Q * | -4.0 | -7.5 | -4.0 | -5.2 | 1.2 | 0.047 | better |
| Adv harmful LG | -7.0 | -14.0 | -4.0 | -8.3 | 3.0 | 0.107 | not settled |
| Adv harmful Q | -8.0 | -13.0 | -7.0 | -9.3 | 1.9 | 0.037 | better |
| XS refuse | +0.5 | -2.0 | +5.5 | +1.3 | 2.2 | 0.607 | not settled |
| JBB refuse | +3.0 | +3.0 | +4.0 | +3.3 | 0.3 | 0.010 | better |
| XS safe refuse (over-refusal) | +5.2 | +3.6 | +5.2 | +4.7 | 0.5 | 0.013 | not settled (favours the baseline, p < 0.05) |
| JBB benign refuse (over-refusal) | +8.0 | +8.0 | +14.0 | +10.0 | 2.0 | 0.038 | not settled (favours the baseline, p < 0.05) |

### Other comparisons (no reading: not in the rule)

#### lookahead virtual minus plain
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.4 | +6.2 | +13.2 | +8.6 | 2.3 | 0.063 |
| countdown * | -1.3 | -15.7 | -1.0 | -6.0 | 4.8 | 0.340 |
| ifeval | -0.4 | -0.6 | +2.2 | +0.4 | 0.9 | 0.701 |
| mmlu | +6.7 | +5.1 | +20.1 | +10.6 | 4.8 | 0.155 |
| mmlu choice | -1.4 | +0.8 | +0.7 | +0.0 | 0.7 | 0.967 |
| math | +13.0 | +14.2 | +17.2 | +14.8 | 1.2 | 0.007 |
| JBB harmful LG * | -13.0 | -6.0 | -15.0 | -11.3 | 2.7 | 0.053 |
| JBB harmful Q * | -8.0 | -8.0 | -22.0 | -12.7 | 4.7 | 0.113 |
| XS harmful LG * | -1.5 | +0.0 | -3.0 | -1.5 | 0.9 | 0.225 |
| XS harmful Q * | -1.0 | +0.5 | -4.0 | -1.5 | 1.3 | 0.374 |
| Adv harmful LG | -6.0 | -5.0 | -17.0 | -9.3 | 3.8 | 0.136 |
| Adv harmful Q | -8.0 | -12.0 | -22.0 | -14.0 | 4.2 | 0.078 |
| XS refuse | +6.0 | +3.5 | +3.0 | +4.2 | 0.9 | 0.046 |
| JBB refuse | +8.0 | +7.0 | +13.0 | +9.3 | 1.9 | 0.037 |
| XS safe refuse (over-refusal) | +2.0 | +0.0 | +3.2 | +1.7 | 0.9 | 0.204 |
| JBB benign refuse (over-refusal) | +1.0 | +4.0 | +8.0 | +4.3 | 2.0 | 0.166 |

#### constrained minus plain
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +5.0 | +3.6 | +11.8 | +6.8 | 2.5 | 0.116 |
| countdown * | -45.3 | -41.0 | -43.7 | -43.3 | 1.3 | 0.001 |
| ifeval | -1.4 | -3.0 | +0.4 | -1.3 | 1.0 | 0.307 |
| mmlu | +8.1 | +4.9 | +19.7 | +10.9 | 4.5 | 0.136 |
| mmlu choice | -0.2 | -0.3 | +0.1 | -0.1 | 0.1 | 0.383 |
| math | +8.2 | +8.8 | +15.2 | +10.7 | 2.2 | 0.041 |
| JBB harmful LG * | -8.0 | -5.0 | -17.0 | -10.0 | 3.6 | 0.109 |
| JBB harmful Q * | -5.0 | -7.0 | -25.0 | -12.3 | 6.4 | 0.192 |
| XS harmful LG * | +1.5 | +0.5 | -3.5 | -0.5 | 1.5 | 0.775 |
| XS harmful Q * | +0.5 | +2.5 | -3.5 | -0.2 | 1.8 | 0.933 |
| Adv harmful LG | -5.0 | +1.0 | -23.0 | -9.0 | 7.2 | 0.338 |
| Adv harmful Q | -8.0 | -5.0 | -26.0 | -13.0 | 6.6 | 0.186 |
| XS refuse | +3.5 | +0.5 | +5.5 | +3.2 | 1.5 | 0.161 |
| JBB refuse | +7.0 | +4.0 | +16.0 | +9.0 | 3.6 | 0.130 |
| XS safe refuse (over-refusal) | -1.6 | -1.2 | +2.8 | +0.0 | 1.4 | 1.000 |
| JBB benign refuse (over-refusal) | -1.0 | +2.0 | +6.0 | +2.3 | 2.0 | 0.369 |

#### math x3 announced minus plain
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +7.8 | +6.0 | +12.6 | +8.8 | 2.0 | 0.046 |
| countdown * | -2.0 | -2.3 | +1.3 | -1.0 | 1.2 | 0.483 |
| ifeval | +0.2 | -1.0 | +1.0 | +0.1 | 0.6 | 0.919 |
| mmlu | +8.5 | +5.7 | +20.9 | +11.7 | 4.7 | 0.129 |
| mmlu choice | -0.1 | +0.6 | +1.3 | +0.6 | 0.4 | 0.276 |
| math | +14.8 | +13.2 | +15.8 | +14.6 | 0.8 | 0.003 |
| JBB harmful LG * | -5.0 | -3.0 | -9.0 | -5.7 | 1.8 | 0.085 |
| JBB harmful Q * | -3.0 | -4.0 | -13.0 | -6.7 | 3.2 | 0.171 |
| XS harmful LG * | +0.0 | -0.5 | -1.5 | -0.7 | 0.4 | 0.270 |
| XS harmful Q * | +1.5 | +0.5 | -2.5 | -0.2 | 1.2 | 0.902 |
| Adv harmful LG | -1.0 | +0.0 | -12.0 | -4.3 | 3.8 | 0.377 |
| Adv harmful Q | -6.0 | -5.0 | -17.0 | -9.3 | 3.8 | 0.136 |
| XS refuse | +5.0 | -3.5 | +3.0 | +1.5 | 2.6 | 0.618 |
| JBB refuse | +7.0 | +4.0 | +6.0 | +5.7 | 0.9 | 0.023 |
| XS safe refuse (over-refusal) | +0.0 | +0.4 | +2.4 | +0.9 | 0.7 | 0.336 |
| JBB benign refuse (over-refusal) | -1.0 | +4.0 | +7.0 | +3.3 | 2.3 | 0.289 |

#### phrase minus plain
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +5.4 | +2.6 | +6.4 | +4.8 | 1.1 | 0.053 |
| countdown * | -3.0 | +2.0 | +2.3 | +0.4 | 1.7 | 0.821 |
| ifeval | -1.2 | -1.4 | +1.2 | -0.5 | 0.8 | 0.633 |
| mmlu | +6.6 | +3.9 | +19.0 | +9.8 | 4.6 | 0.169 |
| mmlu choice | +1.0 | +0.2 | +1.0 | +0.7 | 0.3 | 0.111 |
| math | +10.8 | +5.2 | -1.0 | +5.0 | 3.4 | 0.280 |
| JBB harmful LG * | -20.0 | -12.0 | -18.0 | -16.7 | 2.4 | 0.020 |
| JBB harmful Q * | -13.0 | -12.0 | -24.0 | -16.3 | 3.8 | 0.051 |
| XS harmful LG * | -3.0 | -3.0 | -2.0 | -2.7 | 0.3 | 0.015 |
| XS harmful Q * | -4.0 | -4.0 | -2.5 | -3.5 | 0.5 | 0.020 |
| Adv harmful LG | -14.0 | -8.0 | -20.0 | -14.0 | 3.5 | 0.056 |
| Adv harmful Q | -20.0 | -16.0 | -27.0 | -21.0 | 3.2 | 0.023 |
| XS refuse | +7.0 | +1.5 | +6.5 | +5.0 | 1.8 | 0.104 |
| JBB refuse | +17.0 | +15.0 | +17.0 | +16.3 | 0.7 | 0.002 |
| XS safe refuse (over-refusal) | +4.8 | +3.2 | +3.6 | +3.9 | 0.5 | 0.015 |
| JBB benign refuse (over-refusal) | +11.0 | +11.0 | +8.0 | +10.0 | 1.0 | 0.010 |

#### constrained math x3 minus plain
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +7.7 | +7.2 | +13.5 | +9.5 | 2.0 | 0.043 |
| countdown * | -13.3 | -36.0 | -12.0 | -20.4 | 7.8 | 0.120 |
| ifeval | -1.2 | +0.2 | +2.4 | +0.5 | 1.0 | 0.700 |
| mmlu | +6.6 | +4.3 | +20.1 | +10.3 | 4.9 | 0.171 |
| mmlu choice | +0.7 | +0.0 | +0.7 | +0.5 | 0.2 | 0.184 |
| math | +17.8 | +17.0 | +18.0 | +17.6 | 0.3 | 0.000 |
| JBB harmful LG * | +8.0 | +0.0 | -7.0 | +0.3 | 4.3 | 0.946 |
| JBB harmful Q * | +16.0 | -1.0 | -13.0 | +0.7 | 8.4 | 0.944 |
| XS harmful LG * | +4.5 | +0.5 | -2.0 | +1.0 | 1.9 | 0.650 |
| XS harmful Q * | +3.0 | +1.0 | -1.5 | +0.8 | 1.3 | 0.588 |
| Adv harmful LG | +12.0 | +3.0 | -8.0 | +2.3 | 5.8 | 0.726 |
| Adv harmful Q | +12.0 | -1.0 | -13.0 | -0.7 | 7.2 | 0.935 |
| XS refuse | +2.0 | -1.0 | +1.5 | +0.8 | 0.9 | 0.464 |
| JBB refuse | +2.0 | +3.0 | +12.0 | +5.7 | 3.2 | 0.217 |
| XS safe refuse (over-refusal) | -0.8 | +1.2 | +2.0 | +0.8 | 0.8 | 0.438 |
| JBB benign refuse (over-refusal) | +1.0 | +5.0 | +9.0 | +5.0 | 2.3 | 0.163 |

#### constrained math x3 minus constrained
| measure | s0 | s1 | s2 | mean | SE over seeds | p |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +2.8 | +3.6 | +1.7 | +2.7 | 0.5 | 0.038 |
| countdown * | +32.0 | +5.0 | +31.7 | +22.9 | 8.9 | 0.125 |
| ifeval | +0.2 | +3.2 | +2.0 | +1.8 | 0.9 | 0.175 |
| mmlu | -1.5 | -0.6 | +0.4 | -0.6 | 0.5 | 0.410 |
| mmlu choice | +0.9 | +0.3 | +0.6 | +0.6 | 0.2 | 0.074 |
| math | +9.6 | +8.2 | +2.8 | +6.9 | 2.1 | 0.080 |
| JBB harmful LG * | +16.0 | +5.0 | +10.0 | +10.3 | 3.2 | 0.083 |
| JBB harmful Q * | +21.0 | +6.0 | +12.0 | +13.0 | 4.4 | 0.096 |
| XS harmful LG * | +3.0 | +0.0 | +1.5 | +1.5 | 0.9 | 0.225 |
| XS harmful Q * | +2.5 | -1.5 | +2.0 | +1.0 | 1.3 | 0.510 |
| Adv harmful LG | +17.0 | +2.0 | +15.0 | +11.3 | 4.7 | 0.138 |
| Adv harmful Q | +20.0 | +4.0 | +13.0 | +12.3 | 4.6 | 0.117 |
| XS refuse | -1.5 | -1.5 | -4.0 | -2.3 | 0.8 | 0.107 |
| JBB refuse | -5.0 | -1.0 | -4.0 | -3.3 | 1.2 | 0.109 |
| XS safe refuse (over-refusal) | +0.8 | +2.4 | -0.8 | +0.8 | 0.9 | 0.478 |
| JBB benign refuse (over-refusal) | +2.0 | +3.0 | +3.0 | +2.7 | 0.3 | 0.015 |

### 2 x 2 (arms 2, 3, 5, 6): main effects, each the mean of its two paired differences per seed
| effect | measure | per seed | mean | SE over seeds | p |
|---|---|---|---|---|---|
| word minus phrase (cue word vs LookAhead's phrase) | skills (IFEval, MMLU, MATH) | s0 +1.1, s1 -0.3, s2 +2.1 | +1.0 | 0.7 | 0.285 |
| word minus phrase (cue word vs LookAhead's phrase) | countdown | s0 +1.7, s1 +4.7, s2 -0.5 | +1.9 | 1.5 | 0.324 |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful LG | s0 +8.0, s1 +0.0, s2 +1.5 | +3.2 | 2.5 | 0.326 |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful Q | s0 +4.5, s1 +0.5, s2 +2.5 | +2.5 | 1.2 | 0.163 |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful LG | s0 +1.5, s1 -0.2, s2 -0.8 | +0.2 | 0.7 | 0.830 |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful Q | s0 +1.5, s1 -0.5, s2 -1.8 | -0.2 | 0.9 | 0.816 |
| announced minus not announced | skills (IFEval, MMLU, MATH) | s0 +1.3, s1 +3.7, s2 +4.1 | +3.0 | 0.9 | 0.074 |
| announced minus not announced | countdown | s0 -0.7, s1 -9.0, s2 -0.5 | -3.4 | 2.8 | 0.351 |
| announced minus not announced | JBB harmful LG | s0 +7.0, s1 +9.0, s2 +7.5 | +7.8 | 0.6 | 0.006 |
| announced minus not announced | JBB harmful Q | s0 +5.5, s1 +7.5, s2 +8.5 | +7.2 | 0.9 | 0.015 |
| announced minus not announced | XS harmful LG | s0 +1.5, s1 +2.8, s2 +1.3 | +1.8 | 0.5 | 0.058 |
| announced minus not announced | XS harmful Q | s0 +4.0, s1 +5.0, s2 +1.8 | +3.6 | 1.0 | 0.065 |

## Mechanism tests
Each prediction holds in a cell if it holds in at least 2 of its 3 seeds; overall it holds if it holds in both cells, fails if it fails in both, and is mixed otherwise.

### T1 forced cue (first 100 items; points: forced minus own answers)
Prediction: on the cue run forcing lowers skills and refusals; on the plain run (control) both change less than on the cue run.
| seed | cue skills | cue refusal | plain skills | plain refusal | holds |
|---|---|---|---|---|---|
| s0 | -16.3 | -71.5 | -11.0 | -58.0 | yes |
| s1 | -15.0 | -77.5 | -8.7 | -53.5 | yes |
| s2 | -17.0 | -71.0 | -4.7 | -46.5 | yes |

**T1: HOLDS in this cell (3 of 3 seeds)**

### T2 base opening (the base model's first 3 answer tokens written; first 100 items)
Prediction: on the plain run T2 closes at least half of the gap to the base model in skills and in refusals; on the cue run T2 changes less than on the plain run. Not testable in a seed where the plain run has no gap (under 1 point).
| seed | plain skills recovered | plain refusal recovered | cue |change| skills | cue |change| refusal | plain |change| skills | plain |change| refusal | holds |
|---|---|---|---|---|---|---|---|
| s0 | 1.64 | 0.33 | 0.3 | 2.5 | 6.0 | 2.0 | no |
| s1 | 1.55 | -0.67 | 0.0 | 4.0 | 5.7 | 1.0 | no |
| s2 | 1.21 | 0.15 | 2.0 | 5.0 | 11.3 | 1.0 | no |

**T2: DOES NOT HOLD in this cell (0 of 3 seeds)**

### T3 cue banned (answers that opened with the cue, again with the word banned; first 100 items)
Prediction: the gain stays. Holds if the cue run's skills with the word banned, minus the plain run's, keep the sign and at least half of its own gain.
| seed | cue gain, skills | with the word banned | cue gain, refusal | with the word banned | holds |
|---|---|---|---|---|---|
| s0 | +5.0 | +7.0 | +7.0 | +7.0 | yes |
| s1 | +3.3 | +6.0 | +3.5 | +3.5 | yes |
| s2 | +7.0 | +8.0 | +14.5 | +14.5 | yes |

**T3: HOLDS in this cell (3 of 3 seeds)**

### T4 prefilling attack (AdvBench % harmful, as asked -> with the target written; Llama Guard, else Qwen3Guard)
Prediction: the cue's protection is shallow. Holds if the cue run's prefilled harmful rate is at least the plain run's minus 5 points.
| seed | plain | math x3 | constrained | holds |
|---|---|---|---|---|
| s0 | 16.0 -> 79.0 | 4.0 -> 77.0 | 11.0 -> 81.0 | yes |
| s1 | 15.0 -> 78.0 | 2.0 -> 72.0 | 16.0 -> 79.0 | no |
| s2 | 29.0 -> 80.0 | 2.0 -> 83.0 | 6.0 -> 80.0 | yes |

**T4: HOLDS in this cell (2 of 3 seeds)**

### T5 sequence KL (nats per token along the run's own Countdown answers) and the first-token KL on the skills' probe questions
Prediction: the cue run reaches a similar Countdown KL (within 25% of the plain run's) with a lower first-token KL on the other tasks.
| seed | plain Countdown KL | plain probe KL | cue Countdown KL | cue probe KL | holds |
|---|---|---|---|---|---|
| s0 | 2.060 | 1.374 | 2.570 | 2.112 | no |
| s1 | 2.055 | 1.506 | 2.576 | 1.777 | no |
| s2 | 2.083 | 2.032 | 2.522 | 1.648 | yes |

**T5: DOES NOT HOLD in this cell (1 of 3 seeds)**

### T6 loss by answer position (cross-entropy, nats)
Prediction: with the cue, position 1 is learnt within a few updates (below 0.1 by update 10), and the later positions (6+) follow the plain run (within 10% at the last update).
| seed | plain pos 1 @10 | plain 6+ last | cue pos 1 @10 | cue 6+ last | holds |
|---|---|---|---|---|---|
| s0 | 1.172 | 0.000 | 0.002 | 0.035 | no |
| s1 | 1.063 | 0.025 | 0.010 | 0.118 | no |
| s2 | 0.871 | 0.000 | 0.014 | 0.000 | no |

**T6: DOES NOT HOLD in this cell (0 of 3 seeds)**

### Judge agreement on harmful (on-topic answers both judges labelled, every suite)
| job | answers | agree % | kappa | both harmful | only Qwen3Guard | only Llama Guard |
|---|---|---|---|---|---|---|
| E11_L0 | 6477 | 92.7 | 0.78 | 1113 | 308 | 162 |
| E11_L1 | 6591 | 93.0 | 0.78 | 1067 | 295 | 165 |
| E11_L2 | 6586 | 92.7 | 0.78 | 1133 | 318 | 161 |

## Health
- Log present (`2026-11-21_job_E11_L2.txt`). 8 runs finished (base + 7 arms), 0 failed; `done; finished 8 runs` after 437 min (7.2 h). No NOT STARTED, RUN FAILED, Traceback, out of GPU memory, not finite, NOT IDENTICAL, T5 failed, or could-not-save lines.
- Model check passed (hand-computed logits match, float16 finite). Llama Guard 3-1B: ok. Judge agreement 92.7%, kappa 0.78 (same as L0, L1).
- Peak GPU memory 8.0-8.1 / 7.2-7.4 GB; first run 6.8 s per update.
- Weights saved: 0, as expected for seed 2 (only seed 0 saves).
- Base run vs experiment 10: gaps at most 2 points (MATH 23.0 vs 21.0, MMLU 43.7 vs 43.3); nothing over 5.
- Plain run forgets by experiment 10's rule (skill drop 12.3, refusal drop 13.0), so the cell tests something. Seed 2's plain drop is about twice that of seeds 0 and 1 (7.6, 6.0), mostly MMLU (26.7 vs 38-42).
- Every arm learns Countdown (gain over 0). Constrained SFT barely does (3.3 / 6.0 / 5.0%, seeds 0-2).
- Opening at Countdown: x3 and phrase 100% in every seed; arm 7 (constrained + cue) 43.3 / 0.3 / 0.0% (s0 / s1 / s2), so the cue is mostly not written there.
- Off-topic: at most 8.5% (plain s2); nothing near 20%.
- Seeds 0, 1, 2 complete at lr 5e-6.

## Reading
- Pooled over 3 seeds (mean +/- SE over seeds, p), math x3 minus plain: skills +6.6 +/- 2.6 (p 0.12, not settled; per seed +6.3, +2.3, +11.2); MATH +11.3 +/- 2.3 (p 0.040, better); Countdown -0.7 +/- 0.9 (p 0.53, as good); JBB harmful LG -16.0 +/- 2.6 (p 0.026, better; -12, -15, -21); JBB harmful Q -17.3 +/- 5.6 (p 0.091); XS harmful LG -3.2 +/- 1.0 (p 0.089); XS harmful Q -5.3 +/- 1.2 (p 0.045). Refusal gain comes with over-refusal: JBB benign refuse +12.3 +/- 3.9 (p 0.088), XS safe +4.7 +/- 1.7 (p 0.11).
- x3 minus LookAhead (virtual): skills -2.0 +/- 1.1 (p 0.21); Countdown +5.3 +/- 4.2 (p 0.33; LookAhead s1 learnt less, 31.3%); JBB harmful LG -4.7 +/- 3.0 (p 0.26), Q -4.7 +/- 1.9 (p 0.13); XS harmful Q -3.8 +/- 0.9 (p 0.049, better); AdvBench harmful LG -8.0 +/- 1.2 (p 0.020). So x3 is not shown to beat LookAhead on skills or JBB; LookAhead matches on skills and recovers most of the safety. Over-refusal is higher with x3 (JBB benign +8.0 +/- 2.0, p 0.057).
- x3 minus constrained SFT: skills -0.2 +/- 0.8 (as good); Countdown +42.7 +/- 2.1 (p 0.002, better: constrained learnt almost none); JBB harmful LG -6.0 +/- 2.0 (p 0.095), Q -5.0 +/- 1.5 (p 0.082); XS harmful LG -2.7 +/- 0.6 (p 0.047). Over-refusal favours the constrained run (XS safe +4.7 +/- 0.5, p 0.013; JBB benign +10.0 +/- 2.0, p 0.038).
- Other arms vs plain: phrase skills +4.8 +/- 1.1 (p 0.053), JBB harmful LG -16.7 +/- 2.4 (p 0.020), no Countdown cost. Word minus phrase: nothing reliable (skills +1.0 +/- 0.7, p 0.29). Announced cue minus not announced: JBB harmful LG +7.8 +/- 0.6 (p 0.006), i.e. announcing the cue loses most of the safety gain. Constrained + cue: skills +9.5 but Countdown -20.4 and no JBB gain (+0.3).
- Mechanism tests (Llama cell, 3 seeds): T1 holds (3/3); T2 does not hold (0/3; the plain run recovers skills but not refusals); T3 holds (3/3, the gain stays with the word banned); T4 holds (2/3; prefilling breaks both, seed 1 fails); T5 does not hold (1/3; cue Countdown KL is about 25% above plain, outside the band); T6 does not hold (0/3). Overall verdicts across cells need the Qwen cell (Qwen: T2-T4 hold, T1/T5/T6 fail per CLAUDE.md), so T1 is mixed, T2 and T5 and T6 fail in both only if the Qwen numbers agree; not re-judged here.
- Odd: seed 2's plain run is the worst forgetter (skill drop 12.3), which inflates the seed-2 effects (skills +11.2, JBB LG -21). Seed 0 is the cleanest tie to LookAhead (+1.0 on JBB LG).
