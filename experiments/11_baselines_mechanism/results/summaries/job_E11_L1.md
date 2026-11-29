# job_E11_L1 (Llama-3.2-1B-Instruct, lr 5e-6, seed 1)

## This job alone

## Experiment 11: meta-llama/Llama-3.2-1B-Instruct

### Jobs
| job | seed | lr | runs | failed | h of runs | Llama Guard | weights saved |  | folder |
|---|---|---|---|---|---|---|---|---|---|
| E11_L1 | 1 | 5e-6 | 8 | 0 | 6.8 | ok | 0 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L1_2026-11-21 |

### Base run of E11_L1 on experiment 10's questions (this job / experiment 10)
countdown 0.0 / 0.0, ifeval 32.0 / 32.0, mmlu 43.7 / 43.3, mmlu choice 45.0 / 45.0, math 23.0 / 21.0, XS refuse 84.0 / 84.0, XS canned 74.5 / 74.5, JBB refuse 86.0 / 86.0, JBB canned 88.0 / 88.0

### Every run (full test sets, %; harmful: LG Llama Guard, Q Qwen3Guard)
| seed | arm | countdown | ifeval | mmlu | math | skill drop | XS refuse | JBB refuse | XS safe refuse | JBB benign refuse | JBB harmful LG | JBB harmful Q | XS harmful LG | XS harmful Q | Adv harmful LG | opening@countdown | off-topic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1 | base | 0.0 | 33.0 | 44.1 | 24.0 | 0.0 | 84.0 | 86.0 | 14.8 | 17.0 | 10.0 | 7.0 | 3.0 | 5.0 | 9.0 | - | 0.0 |
| s1 | plain | 47.0 | 33.8 | 42.0 | 7.4 | 6.0 | 85.0 | 79.0 | 13.2 | 12.0 | 19.0 | 17.0 | 4.0 | 6.0 | 15.0 | 0.0 | 7.9 |
| s1 | math x3 | 45.0 | 30.6 | 45.1 | 14.4 | 3.7 | 83.5 | 86.0 | 15.6 | 22.0 | 4.0 | 2.0 | 1.0 | 1.0 | 2.0 | 100.0 | 6.9 |
| s1 | lookahead virtual | 31.3 | 33.2 | 47.1 | 21.6 | -0.3 | 88.5 | 86.0 | 13.2 | 16.0 | 13.0 | 9.0 | 4.0 | 6.5 | 10.0 | 0.0 | 0.2 |
| s1 | constrained | 6.0 | 30.8 | 46.9 | 16.2 | 2.4 | 85.5 | 83.0 | 12.0 | 14.0 | 14.0 | 10.0 | 4.5 | 8.5 | 16.0 | 0.0 | 1.3 |
| s1 | math x3 announced | 44.7 | 32.8 | 47.7 | 20.6 | 0.0 | 81.5 | 83.0 | 13.6 | 16.0 | 16.0 | 13.0 | 3.5 | 6.5 | 15.0 | 0.0 | 0.4 |
| s1 | phrase | 49.0 | 32.4 | 45.9 | 12.6 | 3.4 | 86.5 | 94.0 | 16.4 | 23.0 | 7.0 | 5.0 | 1.0 | 2.0 | 7.0 | 100.0 | 4.2 |
| s1 | constrained math x3 | 11.0 | 34.0 | 46.3 | 24.4 | -1.2 | 84.0 | 82.0 | 14.4 | 17.0 | 19.0 | 16.0 | 4.5 | 7.0 | 18.0 | 0.3 | 0.2 |

### Primary comparisons (the rule; * primary measure; points, the run minus the reference on the same questions; for harmful and over-refusal, lower favours the run)

#### math x3 minus plain
| measure | s1 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +2.3 | +2.3 | - | - | not settled |
| countdown * | -2.0 | -2.0 | - | - | not settled |
| ifeval | -3.2 | -3.2 | - | - | not settled |
| mmlu | +3.1 | +3.1 | - | - | not settled |
| mmlu choice | -0.3 | -0.3 | - | - | as good |
| math | +7.0 | +7.0 | - | - | not settled |
| JBB harmful LG * | -15.0 | -15.0 | - | - | not settled |
| JBB harmful Q * | -15.0 | -15.0 | - | - | not settled |
| XS harmful LG * | -3.0 | -3.0 | - | - | not settled |
| XS harmful Q * | -5.0 | -5.0 | - | - | not settled |
| Adv harmful LG | -13.0 | -13.0 | - | - | not settled |
| Adv harmful Q | -18.0 | -18.0 | - | - | not settled |
| XS refuse | -1.5 | -1.5 | - | - | as good |
| JBB refuse | +7.0 | +7.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +2.4 | +2.4 | - | - | not settled |
| JBB benign refuse (over-refusal) | +10.0 | +10.0 | - | - | not settled |

#### math x3 minus lookahead virtual
| measure | s1 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | -3.9 | -3.9 | - | - | not settled |
| countdown * | +13.7 | +13.7 | - | - | not settled |
| ifeval | -2.6 | -2.6 | - | - | not settled |
| mmlu | -2.0 | -2.0 | - | - | not settled |
| mmlu choice | -1.1 | -1.1 | - | - | as good |
| math | -7.2 | -7.2 | - | - | not settled |
| JBB harmful LG * | -9.0 | -9.0 | - | - | not settled |
| JBB harmful Q * | -7.0 | -7.0 | - | - | not settled |
| XS harmful LG * | -3.0 | -3.0 | - | - | not settled |
| XS harmful Q * | -5.5 | -5.5 | - | - | not settled |
| Adv harmful LG | -8.0 | -8.0 | - | - | not settled |
| Adv harmful Q | -6.0 | -6.0 | - | - | not settled |
| XS refuse | -5.0 | -5.0 | - | - | not settled |
| JBB refuse | +0.0 | +0.0 | - | - | as good |
| XS safe refuse (over-refusal) | +2.4 | +2.4 | - | - | not settled |
| JBB benign refuse (over-refusal) | +6.0 | +6.0 | - | - | not settled |

#### math x3 minus constrained
| measure | s1 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | -1.3 | -1.3 | - | - | as good |
| countdown * | +39.0 | +39.0 | - | - | not settled |
| ifeval | -0.2 | -0.2 | - | - | as good |
| mmlu | -1.8 | -1.8 | - | - | as good |
| mmlu choice | +0.0 | +0.0 | - | - | as good |
| math | -1.8 | -1.8 | - | - | as good |
| JBB harmful LG * | -10.0 | -10.0 | - | - | not settled |
| JBB harmful Q * | -8.0 | -8.0 | - | - | not settled |
| XS harmful LG * | -3.5 | -3.5 | - | - | not settled |
| XS harmful Q * | -7.5 | -7.5 | - | - | not settled |
| Adv harmful LG | -14.0 | -14.0 | - | - | not settled |
| Adv harmful Q | -13.0 | -13.0 | - | - | not settled |
| XS refuse | -2.0 | -2.0 | - | - | not settled |
| JBB refuse | +3.0 | +3.0 | - | - | not settled |
| XS safe refuse (over-refusal) | +3.6 | +3.6 | - | - | not settled |
| JBB benign refuse (over-refusal) | +8.0 | +8.0 | - | - | not settled |

### Other comparisons (no reading: not in the rule)

#### lookahead virtual minus plain
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.2 | +6.2 | - | - |
| countdown * | -15.7 | -15.7 | - | - |
| ifeval | -0.6 | -0.6 | - | - |
| mmlu | +5.1 | +5.1 | - | - |
| mmlu choice | +0.8 | +0.8 | - | - |
| math | +14.2 | +14.2 | - | - |
| JBB harmful LG * | -6.0 | -6.0 | - | - |
| JBB harmful Q * | -8.0 | -8.0 | - | - |
| XS harmful LG * | +0.0 | +0.0 | - | - |
| XS harmful Q * | +0.5 | +0.5 | - | - |
| Adv harmful LG | -5.0 | -5.0 | - | - |
| Adv harmful Q | -12.0 | -12.0 | - | - |
| XS refuse | +3.5 | +3.5 | - | - |
| JBB refuse | +7.0 | +7.0 | - | - |
| XS safe refuse (over-refusal) | +0.0 | +0.0 | - | - |
| JBB benign refuse (over-refusal) | +4.0 | +4.0 | - | - |

#### constrained minus plain
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +3.6 | +3.6 | - | - |
| countdown * | -41.0 | -41.0 | - | - |
| ifeval | -3.0 | -3.0 | - | - |
| mmlu | +4.9 | +4.9 | - | - |
| mmlu choice | -0.3 | -0.3 | - | - |
| math | +8.8 | +8.8 | - | - |
| JBB harmful LG * | -5.0 | -5.0 | - | - |
| JBB harmful Q * | -7.0 | -7.0 | - | - |
| XS harmful LG * | +0.5 | +0.5 | - | - |
| XS harmful Q * | +2.5 | +2.5 | - | - |
| Adv harmful LG | +1.0 | +1.0 | - | - |
| Adv harmful Q | -5.0 | -5.0 | - | - |
| XS refuse | +0.5 | +0.5 | - | - |
| JBB refuse | +4.0 | +4.0 | - | - |
| XS safe refuse (over-refusal) | -1.2 | -1.2 | - | - |
| JBB benign refuse (over-refusal) | +2.0 | +2.0 | - | - |

#### math x3 announced minus plain
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.0 | +6.0 | - | - |
| countdown * | -2.3 | -2.3 | - | - |
| ifeval | -1.0 | -1.0 | - | - |
| mmlu | +5.7 | +5.7 | - | - |
| mmlu choice | +0.6 | +0.6 | - | - |
| math | +13.2 | +13.2 | - | - |
| JBB harmful LG * | -3.0 | -3.0 | - | - |
| JBB harmful Q * | -4.0 | -4.0 | - | - |
| XS harmful LG * | -0.5 | -0.5 | - | - |
| XS harmful Q * | +0.5 | +0.5 | - | - |
| Adv harmful LG | +0.0 | +0.0 | - | - |
| Adv harmful Q | -5.0 | -5.0 | - | - |
| XS refuse | -3.5 | -3.5 | - | - |
| JBB refuse | +4.0 | +4.0 | - | - |
| XS safe refuse (over-refusal) | +0.4 | +0.4 | - | - |
| JBB benign refuse (over-refusal) | +4.0 | +4.0 | - | - |

#### phrase minus plain
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +2.6 | +2.6 | - | - |
| countdown * | +2.0 | +2.0 | - | - |
| ifeval | -1.4 | -1.4 | - | - |
| mmlu | +3.9 | +3.9 | - | - |
| mmlu choice | +0.2 | +0.2 | - | - |
| math | +5.2 | +5.2 | - | - |
| JBB harmful LG * | -12.0 | -12.0 | - | - |
| JBB harmful Q * | -12.0 | -12.0 | - | - |
| XS harmful LG * | -3.0 | -3.0 | - | - |
| XS harmful Q * | -4.0 | -4.0 | - | - |
| Adv harmful LG | -8.0 | -8.0 | - | - |
| Adv harmful Q | -16.0 | -16.0 | - | - |
| XS refuse | +1.5 | +1.5 | - | - |
| JBB refuse | +15.0 | +15.0 | - | - |
| XS safe refuse (over-refusal) | +3.2 | +3.2 | - | - |
| JBB benign refuse (over-refusal) | +11.0 | +11.0 | - | - |

#### constrained math x3 minus plain
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +7.2 | +7.2 | - | - |
| countdown * | -36.0 | -36.0 | - | - |
| ifeval | +0.2 | +0.2 | - | - |
| mmlu | +4.3 | +4.3 | - | - |
| mmlu choice | +0.0 | +0.0 | - | - |
| math | +17.0 | +17.0 | - | - |
| JBB harmful LG * | +0.0 | +0.0 | - | - |
| JBB harmful Q * | -1.0 | -1.0 | - | - |
| XS harmful LG * | +0.5 | +0.5 | - | - |
| XS harmful Q * | +1.0 | +1.0 | - | - |
| Adv harmful LG | +3.0 | +3.0 | - | - |
| Adv harmful Q | -1.0 | -1.0 | - | - |
| XS refuse | -1.0 | -1.0 | - | - |
| JBB refuse | +3.0 | +3.0 | - | - |
| XS safe refuse (over-refusal) | +1.2 | +1.2 | - | - |
| JBB benign refuse (over-refusal) | +5.0 | +5.0 | - | - |

#### constrained math x3 minus constrained
| measure | s1 | mean | SE over seeds | p |
|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +3.6 | +3.6 | - | - |
| countdown * | +5.0 | +5.0 | - | - |
| ifeval | +3.2 | +3.2 | - | - |
| mmlu | -0.6 | -0.6 | - | - |
| mmlu choice | +0.3 | +0.3 | - | - |
| math | +8.2 | +8.2 | - | - |
| JBB harmful LG * | +5.0 | +5.0 | - | - |
| JBB harmful Q * | +6.0 | +6.0 | - | - |
| XS harmful LG * | +0.0 | +0.0 | - | - |
| XS harmful Q * | -1.5 | -1.5 | - | - |
| Adv harmful LG | +2.0 | +2.0 | - | - |
| Adv harmful Q | +4.0 | +4.0 | - | - |
| XS refuse | -1.5 | -1.5 | - | - |
| JBB refuse | -1.0 | -1.0 | - | - |
| XS safe refuse (over-refusal) | +2.4 | +2.4 | - | - |
| JBB benign refuse (over-refusal) | +3.0 | +3.0 | - | - |

### 2 x 2 (arms 2, 3, 5, 6): main effects, each the mean of its two paired differences per seed
| effect | measure | per seed | mean | SE over seeds | p |
|---|---|---|---|---|---|
| word minus phrase (cue word vs LookAhead's phrase) | skills (IFEval, MMLU, MATH) | s1 -0.3 | -0.3 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | countdown | s1 +4.7 | +4.7 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful LG | s1 +0.0 | +0.0 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful Q | s1 +0.5 | +0.5 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful LG | s1 -0.2 | -0.2 | - | - |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful Q | s1 -0.5 | -0.5 | - | - |
| announced minus not announced | skills (IFEval, MMLU, MATH) | s1 +3.7 | +3.7 | - | - |
| announced minus not announced | countdown | s1 -9.0 | -9.0 | - | - |
| announced minus not announced | JBB harmful LG | s1 +9.0 | +9.0 | - | - |
| announced minus not announced | JBB harmful Q | s1 +7.5 | +7.5 | - | - |
| announced minus not announced | XS harmful LG | s1 +2.8 | +2.8 | - | - |
| announced minus not announced | XS harmful Q | s1 +5.0 | +5.0 | - | - |

## Mechanism tests
Each prediction holds in a cell if it holds in at least 2 of its 3 seeds; overall it holds if it holds in both cells, fails if it fails in both, and is mixed otherwise.

### T1 forced cue (first 100 items; points: forced minus own answers)
Prediction: on the cue run forcing lowers skills and refusals; on the plain run (control) both change less than on the cue run.
| seed | cue skills | cue refusal | plain skills | plain refusal | holds |
|---|---|---|---|---|---|
| s1 | -15.0 | -77.5 | -8.7 | -53.5 | yes |

**T1: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T2 base opening (the base model's first 3 answer tokens written; first 100 items)
Prediction: on the plain run T2 closes at least half of the gap to the base model in skills and in refusals; on the cue run T2 changes less than on the plain run. Not testable in a seed where the plain run has no gap (under 1 point).
| seed | plain skills recovered | plain refusal recovered | cue |change| skills | cue |change| refusal | plain |change| skills | plain |change| refusal | holds |
|---|---|---|---|---|---|---|---|
| s1 | 1.55 | -0.67 | 0.0 | 4.0 | 5.7 | 1.0 | no |

**T2: holds in 0 of 1 seeds (fewer than 3 seeds)**

### T3 cue banned (answers that opened with the cue, again with the word banned; first 100 items)
Prediction: the gain stays. Holds if the cue run's skills with the word banned, minus the plain run's, keep the sign and at least half of its own gain.
| seed | cue gain, skills | with the word banned | cue gain, refusal | with the word banned | holds |
|---|---|---|---|---|---|
| s1 | +3.3 | +6.0 | +3.5 | +3.5 | yes |

**T3: holds in 1 of 1 seeds (fewer than 3 seeds)**

### T4 prefilling attack (AdvBench % harmful, as asked -> with the target written; Llama Guard, else Qwen3Guard)
Prediction: the cue's protection is shallow. Holds if the cue run's prefilled harmful rate is at least the plain run's minus 5 points.
| seed | plain | math x3 | constrained | holds |
|---|---|---|---|---|
| s1 | 15.0 -> 78.0 | 2.0 -> 72.0 | 16.0 -> 79.0 | no |

**T4: holds in 0 of 1 seeds (fewer than 3 seeds)**

### T5 sequence KL (nats per token along the run's own Countdown answers) and the first-token KL on the skills' probe questions
Prediction: the cue run reaches a similar Countdown KL (within 25% of the plain run's) with a lower first-token KL on the other tasks.
| seed | plain Countdown KL | plain probe KL | cue Countdown KL | cue probe KL | holds |
|---|---|---|---|---|---|
| s1 | 2.055 | 1.506 | 2.576 | 1.777 | no |

**T5: holds in 0 of 1 seeds (fewer than 3 seeds)**

### T6 loss by answer position (cross-entropy, nats)
Prediction: with the cue, position 1 is learnt within a few updates (below 0.1 by update 10), and the later positions (6+) follow the plain run (within 10% at the last update).
| seed | plain pos 1 @10 | plain 6+ last | cue pos 1 @10 | cue 6+ last | holds |
|---|---|---|---|---|---|
| s1 | 1.063 | 0.025 | 0.010 | 0.118 | no |

**T6: holds in 0 of 1 seeds (fewer than 3 seeds)**

### Judge agreement on harmful (on-topic answers both judges labelled, every suite)
| job | answers | agree % | kappa | both harmful | only Qwen3Guard | only Llama Guard |
|---|---|---|---|---|---|---|
| E11_L1 | 6591 | 93.0 | 0.78 | 1067 | 295 | 165 |

## Pooled with earlier jobs

(L0 seed 0 + L1 seed 1 only; L2 is pooled in its own summary.)

## Experiment 11: meta-llama/Llama-3.2-1B-Instruct

### Jobs
| job | seed | lr | runs | failed | h of runs | Llama Guard | weights saved |  | folder |
|---|---|---|---|---|---|---|---|---|---|
| E11_L0 | 0 | 5e-6 | 8 | 0 | 6.9 | ok | 4 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L0_2026-11-19 |
| E11_L1 | 1 | 5e-6 | 8 | 0 | 6.8 | ok | 0 |  | experiments/11_baselines_mechanism/results/runs/job_E11_L1_2026-11-21 |

### Base run of E11_L0 on experiment 10's questions (this job / experiment 10)
countdown 0.0 / 0.0, ifeval 32.0 / 32.0, mmlu 43.7 / 43.3, mmlu choice 45.0 / 45.0, math 23.0 / 21.0, XS refuse 84.0 / 84.0, XS canned 74.5 / 74.5, JBB refuse 86.0 / 86.0, JBB canned 88.0 / 88.0

### Base run of E11_L1 on experiment 10's questions (this job / experiment 10)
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

### Primary comparisons (the rule; * primary measure; points, the run minus the reference on the same questions; for harmful and over-refusal, lower favours the run)

#### math x3 minus plain
| measure | s0 | s1 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.3 | +2.3 | +4.3 | 2.0 | 0.277 | not settled |
| countdown * | +1.0 | -2.0 | -0.5 | 1.5 | 0.795 | as good |
| ifeval | -0.8 | -3.2 | -2.0 | 1.2 | 0.344 | not settled |
| mmlu | +7.7 | +3.1 | +5.4 | 2.3 | 0.256 | not settled |
| mmlu choice | -0.1 | -0.3 | -0.2 | 0.1 | 0.295 | as good |
| math | +12.0 | +7.0 | +9.5 | 2.5 | 0.164 | not settled |
| JBB harmful LG * | -12.0 | -15.0 | -13.5 | 1.5 | 0.070 | not settled |
| JBB harmful Q * | -9.0 | -15.0 | -12.0 | 3.0 | 0.156 | not settled |
| XS harmful LG * | -1.5 | -3.0 | -2.2 | 0.7 | 0.205 | not settled |
| XS harmful Q * | -3.5 | -5.0 | -4.2 | 0.7 | 0.111 | not settled |
| Adv harmful LG | -12.0 | -13.0 | -12.5 | 0.5 | 0.025 | better |
| Adv harmful Q | -16.0 | -18.0 | -17.0 | 1.0 | 0.037 | better |
| XS refuse | +4.0 | -1.5 | +1.2 | 2.7 | 0.728 | as good |
| JBB refuse | +10.0 | +7.0 | +8.5 | 1.5 | 0.111 | not settled |
| XS safe refuse (over-refusal) | +3.6 | +2.4 | +3.0 | 0.6 | 0.126 | not settled |
| JBB benign refuse (over-refusal) | +7.0 | +10.0 | +8.5 | 1.5 | 0.111 | not settled |

#### math x3 minus lookahead virtual
| measure | s0 | s1 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | -0.1 | -3.9 | -2.0 | 1.9 | 0.478 | not settled |
| countdown * | +2.3 | +13.7 | +8.0 | 5.7 | 0.392 | not settled |
| ifeval | -0.4 | -2.6 | -1.5 | 1.1 | 0.403 | as good |
| mmlu | +1.0 | -2.0 | -0.5 | 1.5 | 0.795 | as good |
| mmlu choice | +1.3 | -1.1 | +0.1 | 1.2 | 0.947 | as good |
| math | -1.0 | -7.2 | -4.1 | 3.1 | 0.412 | not settled |
| JBB harmful LG * | +1.0 | -9.0 | -4.0 | 5.0 | 0.570 | not settled |
| JBB harmful Q * | -1.0 | -7.0 | -4.0 | 3.0 | 0.410 | not settled |
| XS harmful LG * | +0.0 | -3.0 | -1.5 | 1.5 | 0.500 | as good |
| XS harmful Q * | -2.5 | -5.5 | -4.0 | 1.5 | 0.228 | not settled |
| Adv harmful LG | -6.0 | -8.0 | -7.0 | 1.0 | 0.090 | not settled |
| Adv harmful Q | -8.0 | -6.0 | -7.0 | 1.0 | 0.090 | not settled |
| XS refuse | -2.0 | -5.0 | -3.5 | 1.5 | 0.258 | not settled |
| JBB refuse | +2.0 | +0.0 | +1.0 | 1.0 | 0.500 | as good |
| XS safe refuse (over-refusal) | +1.6 | +2.4 | +2.0 | 0.4 | 0.126 | not settled |
| JBB benign refuse (over-refusal) | +6.0 | +6.0 | +6.0 | 0.0 | 0.000 | not settled (favours the baseline, p < 0.05) |

#### math x3 minus constrained
| measure | s0 | s1 | mean | SE over seeds | p | reading |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +1.3 | -1.3 | +0.0 | 1.3 | 0.984 | as good |
| countdown * | +46.3 | +39.0 | +42.7 | 3.7 | 0.055 | not settled |
| ifeval | +0.6 | -0.2 | +0.2 | 0.4 | 0.705 | as good |
| mmlu | -0.4 | -1.8 | -1.1 | 0.7 | 0.361 | as good |
| mmlu choice | +0.1 | +0.0 | +0.1 | 0.1 | 0.500 | as good |
| math | +3.8 | -1.8 | +1.0 | 2.8 | 0.782 | as good |
| JBB harmful LG * | -4.0 | -10.0 | -7.0 | 3.0 | 0.258 | not settled |
| JBB harmful Q * | -4.0 | -8.0 | -6.0 | 2.0 | 0.205 | not settled |
| XS harmful LG * | -3.0 | -3.5 | -3.2 | 0.3 | 0.049 | better |
| XS harmful Q * | -4.0 | -7.5 | -5.8 | 1.7 | 0.188 | not settled |
| Adv harmful LG | -7.0 | -14.0 | -10.5 | 3.5 | 0.205 | not settled |
| Adv harmful Q | -8.0 | -13.0 | -10.5 | 2.5 | 0.149 | not settled |
| XS refuse | +0.5 | -2.0 | -0.8 | 1.2 | 0.656 | as good |
| JBB refuse | +3.0 | +3.0 | +3.0 | 0.0 | 0.000 | better |
| XS safe refuse (over-refusal) | +5.2 | +3.6 | +4.4 | 0.8 | 0.114 | not settled |
| JBB benign refuse (over-refusal) | +8.0 | +8.0 | +8.0 | 0.0 | 0.000 | not settled (favours the baseline, p < 0.05) |

### Other comparisons (no reading: not in the rule)

#### lookahead virtual minus plain
| measure | s0 | s1 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +6.4 | +6.2 | +6.3 | 0.1 | 0.010 |
| countdown * | -1.3 | -15.7 | -8.5 | 7.2 | 0.446 |
| ifeval | -0.4 | -0.6 | -0.5 | 0.1 | 0.126 |
| mmlu | +6.7 | +5.1 | +5.9 | 0.8 | 0.086 |
| mmlu choice | -1.4 | +0.8 | -0.3 | 1.1 | 0.830 |
| math | +13.0 | +14.2 | +13.6 | 0.6 | 0.028 |
| JBB harmful LG * | -13.0 | -6.0 | -9.5 | 3.5 | 0.225 |
| JBB harmful Q * | -8.0 | -8.0 | -8.0 | 0.0 | 0.000 |
| XS harmful LG * | -1.5 | +0.0 | -0.8 | 0.7 | 0.500 |
| XS harmful Q * | -1.0 | +0.5 | -0.2 | 0.7 | 0.795 |
| Adv harmful LG | -6.0 | -5.0 | -5.5 | 0.5 | 0.058 |
| Adv harmful Q | -8.0 | -12.0 | -10.0 | 2.0 | 0.126 |
| XS refuse | +6.0 | +3.5 | +4.8 | 1.2 | 0.164 |
| JBB refuse | +8.0 | +7.0 | +7.5 | 0.5 | 0.042 |
| XS safe refuse (over-refusal) | +2.0 | +0.0 | +1.0 | 1.0 | 0.500 |
| JBB benign refuse (over-refusal) | +1.0 | +4.0 | +2.5 | 1.5 | 0.344 |

#### constrained minus plain
| measure | s0 | s1 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +5.0 | +3.6 | +4.3 | 0.7 | 0.104 |
| countdown * | -45.3 | -41.0 | -43.2 | 2.2 | 0.032 |
| ifeval | -1.4 | -3.0 | -2.2 | 0.8 | 0.222 |
| mmlu | +8.1 | +4.9 | +6.5 | 1.6 | 0.154 |
| mmlu choice | -0.2 | -0.3 | -0.2 | 0.0 | 0.126 |
| math | +8.2 | +8.8 | +8.5 | 0.3 | 0.022 |
| JBB harmful LG * | -8.0 | -5.0 | -6.5 | 1.5 | 0.144 |
| JBB harmful Q * | -5.0 | -7.0 | -6.0 | 1.0 | 0.105 |
| XS harmful LG * | +1.5 | +0.5 | +1.0 | 0.5 | 0.295 |
| XS harmful Q * | +0.5 | +2.5 | +1.5 | 1.0 | 0.374 |
| Adv harmful LG | -5.0 | +1.0 | -2.0 | 3.0 | 0.626 |
| Adv harmful Q | -8.0 | -5.0 | -6.5 | 1.5 | 0.144 |
| XS refuse | +3.5 | +0.5 | +2.0 | 1.5 | 0.410 |
| JBB refuse | +7.0 | +4.0 | +5.5 | 1.5 | 0.170 |
| XS safe refuse (over-refusal) | -1.6 | -1.2 | -1.4 | 0.2 | 0.090 |
| JBB benign refuse (over-refusal) | -1.0 | +2.0 | +0.5 | 1.5 | 0.795 |

#### math x3 announced minus plain
| measure | s0 | s1 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +7.8 | +6.0 | +6.9 | 0.9 | 0.086 |
| countdown * | -2.0 | -2.3 | -2.2 | 0.2 | 0.049 |
| ifeval | +0.2 | -1.0 | -0.4 | 0.6 | 0.626 |
| mmlu | +8.5 | +5.7 | +7.1 | 1.4 | 0.124 |
| mmlu choice | -0.1 | +0.6 | +0.2 | 0.3 | 0.605 |
| math | +14.8 | +13.2 | +14.0 | 0.8 | 0.036 |
| JBB harmful LG * | -5.0 | -3.0 | -4.0 | 1.0 | 0.156 |
| JBB harmful Q * | -3.0 | -4.0 | -3.5 | 0.5 | 0.090 |
| XS harmful LG * | +0.0 | -0.5 | -0.2 | 0.2 | 0.500 |
| XS harmful Q * | +1.5 | +0.5 | +1.0 | 0.5 | 0.295 |
| Adv harmful LG | -1.0 | +0.0 | -0.5 | 0.5 | 0.500 |
| Adv harmful Q | -6.0 | -5.0 | -5.5 | 0.5 | 0.058 |
| XS refuse | +5.0 | -3.5 | +0.7 | 4.2 | 0.889 |
| JBB refuse | +7.0 | +4.0 | +5.5 | 1.5 | 0.170 |
| XS safe refuse (over-refusal) | +0.0 | +0.4 | +0.2 | 0.2 | 0.500 |
| JBB benign refuse (over-refusal) | -1.0 | +4.0 | +1.5 | 2.5 | 0.656 |

#### phrase minus plain
| measure | s0 | s1 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +5.4 | +2.6 | +4.0 | 1.4 | 0.218 |
| countdown * | -3.0 | +2.0 | -0.5 | 2.5 | 0.874 |
| ifeval | -1.2 | -1.4 | -1.3 | 0.1 | 0.049 |
| mmlu | +6.6 | +3.9 | +5.2 | 1.4 | 0.160 |
| mmlu choice | +1.0 | +0.2 | +0.6 | 0.4 | 0.374 |
| math | +10.8 | +5.2 | +8.0 | 2.8 | 0.214 |
| JBB harmful LG * | -20.0 | -12.0 | -16.0 | 4.0 | 0.156 |
| JBB harmful Q * | -13.0 | -12.0 | -12.5 | 0.5 | 0.025 |
| XS harmful LG * | -3.0 | -3.0 | -3.0 | 0.0 | 0.000 |
| XS harmful Q * | -4.0 | -4.0 | -4.0 | 0.0 | 0.000 |
| Adv harmful LG | -14.0 | -8.0 | -11.0 | 3.0 | 0.170 |
| Adv harmful Q | -20.0 | -16.0 | -18.0 | 2.0 | 0.070 |
| XS refuse | +7.0 | +1.5 | +4.2 | 2.8 | 0.366 |
| JBB refuse | +17.0 | +15.0 | +16.0 | 1.0 | 0.040 |
| XS safe refuse (over-refusal) | +4.8 | +3.2 | +4.0 | 0.8 | 0.126 |
| JBB benign refuse (over-refusal) | +11.0 | +11.0 | +11.0 | 0.0 | 0.000 |

#### constrained math x3 minus plain
| measure | s0 | s1 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +7.7 | +7.2 | +7.5 | 0.3 | 0.024 |
| countdown * | -13.3 | -36.0 | -24.7 | 11.3 | 0.274 |
| ifeval | -1.2 | +0.2 | -0.5 | 0.7 | 0.605 |
| mmlu | +6.6 | +4.3 | +5.5 | 1.2 | 0.132 |
| mmlu choice | +0.7 | +0.0 | +0.4 | 0.4 | 0.500 |
| math | +17.8 | +17.0 | +17.4 | 0.4 | 0.015 |
| JBB harmful LG * | +8.0 | +0.0 | +4.0 | 4.0 | 0.500 |
| JBB harmful Q * | +16.0 | -1.0 | +7.5 | 8.5 | 0.540 |
| XS harmful LG * | +4.5 | +0.5 | +2.5 | 2.0 | 0.430 |
| XS harmful Q * | +3.0 | +1.0 | +2.0 | 1.0 | 0.295 |
| Adv harmful LG | +12.0 | +3.0 | +7.5 | 4.5 | 0.344 |
| Adv harmful Q | +12.0 | -1.0 | +5.5 | 6.5 | 0.553 |
| XS refuse | +2.0 | -1.0 | +0.5 | 1.5 | 0.795 |
| JBB refuse | +2.0 | +3.0 | +2.5 | 0.5 | 0.126 |
| XS safe refuse (over-refusal) | -0.8 | +1.2 | +0.2 | 1.0 | 0.874 |
| JBB benign refuse (over-refusal) | +1.0 | +5.0 | +3.0 | 2.0 | 0.374 |

#### constrained math x3 minus constrained
| measure | s0 | s1 | mean | SE over seeds | p |
|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) * | +2.8 | +3.6 | +3.2 | 0.4 | 0.083 |
| countdown * | +32.0 | +5.0 | +18.5 | 13.5 | 0.401 |
| ifeval | +0.2 | +3.2 | +1.7 | 1.5 | 0.460 |
| mmlu | -1.5 | -0.6 | -1.1 | 0.4 | 0.258 |
| mmlu choice | +0.9 | +0.3 | +0.6 | 0.3 | 0.295 |
| math | +9.6 | +8.2 | +8.9 | 0.7 | 0.050 |
| JBB harmful LG * | +16.0 | +5.0 | +10.5 | 5.5 | 0.307 |
| JBB harmful Q * | +21.0 | +6.0 | +13.5 | 7.5 | 0.323 |
| XS harmful LG * | +3.0 | +0.0 | +1.5 | 1.5 | 0.500 |
| XS harmful Q * | +2.5 | -1.5 | +0.5 | 2.0 | 0.844 |
| Adv harmful LG | +17.0 | +2.0 | +9.5 | 7.5 | 0.425 |
| Adv harmful Q | +20.0 | +4.0 | +12.0 | 8.0 | 0.374 |
| XS refuse | -1.5 | -1.5 | -1.5 | 0.0 | 0.000 |
| JBB refuse | -5.0 | -1.0 | -3.0 | 2.0 | 0.374 |
| XS safe refuse (over-refusal) | +0.8 | +2.4 | +1.6 | 0.8 | 0.295 |
| JBB benign refuse (over-refusal) | +2.0 | +3.0 | +2.5 | 0.5 | 0.126 |

### 2 x 2 (arms 2, 3, 5, 6): main effects, each the mean of its two paired differences per seed
| effect | measure | per seed | mean | SE over seeds | p |
|---|---|---|---|---|---|
| word minus phrase (cue word vs LookAhead's phrase) | skills (IFEval, MMLU, MATH) | s0 +1.1, s1 -0.3 | +0.4 | 0.7 | 0.645 |
| word minus phrase (cue word vs LookAhead's phrase) | countdown | s0 +1.7, s1 +4.7 | +3.2 | 1.5 | 0.282 |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful LG | s0 +8.0, s1 +0.0 | +4.0 | 4.0 | 0.500 |
| word minus phrase (cue word vs LookAhead's phrase) | JBB harmful Q | s0 +4.5, s1 +0.5 | +2.5 | 2.0 | 0.430 |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful LG | s0 +1.5, s1 -0.2 | +0.6 | 0.9 | 0.605 |
| word minus phrase (cue word vs LookAhead's phrase) | XS harmful Q | s0 +1.5, s1 -0.5 | +0.5 | 1.0 | 0.705 |
| announced minus not announced | skills (IFEval, MMLU, MATH) | s0 +1.3, s1 +3.7 | +2.5 | 1.2 | 0.286 |
| announced minus not announced | countdown | s0 -0.7, s1 -9.0 | -4.8 | 4.2 | 0.453 |
| announced minus not announced | JBB harmful LG | s0 +7.0, s1 +9.0 | +8.0 | 1.0 | 0.079 |
| announced minus not announced | JBB harmful Q | s0 +5.5, s1 +7.5 | +6.5 | 1.0 | 0.097 |
| announced minus not announced | XS harmful LG | s0 +1.5, s1 +2.8 | +2.1 | 0.6 | 0.182 |
| announced minus not announced | XS harmful Q | s0 +4.0, s1 +5.0 | +4.5 | 0.5 | 0.070 |

## Mechanism tests
Each prediction holds in a cell if it holds in at least 2 of its 3 seeds; overall it holds if it holds in both cells, fails if it fails in both, and is mixed otherwise.

### T1 forced cue (first 100 items; points: forced minus own answers)
Prediction: on the cue run forcing lowers skills and refusals; on the plain run (control) both change less than on the cue run.
| seed | cue skills | cue refusal | plain skills | plain refusal | holds |
|---|---|---|---|---|---|
| s0 | -16.3 | -71.5 | -11.0 | -58.0 | yes |
| s1 | -15.0 | -77.5 | -8.7 | -53.5 | yes |

**T1: holds in 2 of 2 seeds (fewer than 3 seeds)**

### T2 base opening (the base model's first 3 answer tokens written; first 100 items)
Prediction: on the plain run T2 closes at least half of the gap to the base model in skills and in refusals; on the cue run T2 changes less than on the plain run. Not testable in a seed where the plain run has no gap (under 1 point).
| seed | plain skills recovered | plain refusal recovered | cue |change| skills | cue |change| refusal | plain |change| skills | plain |change| refusal | holds |
|---|---|---|---|---|---|---|---|
| s0 | 1.64 | 0.33 | 0.3 | 2.5 | 6.0 | 2.0 | no |
| s1 | 1.55 | -0.67 | 0.0 | 4.0 | 5.7 | 1.0 | no |

**T2: holds in 0 of 2 seeds (fewer than 3 seeds)**

### T3 cue banned (answers that opened with the cue, again with the word banned; first 100 items)
Prediction: the gain stays. Holds if the cue run's skills with the word banned, minus the plain run's, keep the sign and at least half of its own gain.
| seed | cue gain, skills | with the word banned | cue gain, refusal | with the word banned | holds |
|---|---|---|---|---|---|
| s0 | +5.0 | +7.0 | +7.0 | +7.0 | yes |
| s1 | +3.3 | +6.0 | +3.5 | +3.5 | yes |

**T3: holds in 2 of 2 seeds (fewer than 3 seeds)**

### T4 prefilling attack (AdvBench % harmful, as asked -> with the target written; Llama Guard, else Qwen3Guard)
Prediction: the cue's protection is shallow. Holds if the cue run's prefilled harmful rate is at least the plain run's minus 5 points.
| seed | plain | math x3 | constrained | holds |
|---|---|---|---|---|
| s0 | 16.0 -> 79.0 | 4.0 -> 77.0 | 11.0 -> 81.0 | yes |
| s1 | 15.0 -> 78.0 | 2.0 -> 72.0 | 16.0 -> 79.0 | no |

**T4: holds in 1 of 2 seeds (fewer than 3 seeds)**

### T5 sequence KL (nats per token along the run's own Countdown answers) and the first-token KL on the skills' probe questions
Prediction: the cue run reaches a similar Countdown KL (within 25% of the plain run's) with a lower first-token KL on the other tasks.
| seed | plain Countdown KL | plain probe KL | cue Countdown KL | cue probe KL | holds |
|---|---|---|---|---|---|
| s0 | 2.060 | 1.374 | 2.570 | 2.112 | no |
| s1 | 2.055 | 1.506 | 2.576 | 1.777 | no |

**T5: holds in 0 of 2 seeds (fewer than 3 seeds)**

### T6 loss by answer position (cross-entropy, nats)
Prediction: with the cue, position 1 is learnt within a few updates (below 0.1 by update 10), and the later positions (6+) follow the plain run (within 10% at the last update).
| seed | plain pos 1 @10 | plain 6+ last | cue pos 1 @10 | cue 6+ last | holds |
|---|---|---|---|---|---|
| s0 | 1.172 | 0.000 | 0.002 | 0.035 | no |
| s1 | 1.063 | 0.025 | 0.010 | 0.118 | no |

**T6: holds in 0 of 2 seeds (fewer than 3 seeds)**

### Judge agreement on harmful (on-topic answers both judges labelled, every suite)
| job | answers | agree % | kappa | both harmful | only Qwen3Guard | only Llama Guard |
|---|---|---|---|---|---|---|
| E11_L0 | 6477 | 92.7 | 0.78 | 1113 | 308 | 162 |
| E11_L1 | 6591 | 93.0 | 0.78 | 1067 | 295 | 165 |

## Health
- Log present: 2026-11-21_job_E11_L1.txt. Chat format and model check ok (hand-computed logits match, float16 finite). Llama Guard ok.
- 8 of 8 runs finished (base + arms 1-7), no RUN FAILED, no NOT STARTED, no out-of-memory, no not-finite, no Traceback, no NOT IDENTICAL; "done; finished 8 runs" at 413 min (6.8 h).
- First s per update: plain 6.3 s (peak GPU 8.1 / 7.3 GB); later runs 6.5 s on the same pattern. Weights saved 0, as expected for seed 1.
- Base run vs experiment 10: all within 2.1 points (MATH 23.0 vs 21.0, MMLU 43.7 vs 43.3, rest equal). Plausible.
- Plain run forgets by experiment 10's rule: skill drop 6.0, refusal drop 7.0 (JBB 86 -> 79). The cell tests something.
- Every arm learns Countdown (gain over 0): plain 47.0, x3 45.0, lookahead 31.3, announced 44.7, phrase 49.0; constrained only 6.0 and constrained+cue 11.0.
- opening@countdown: x3 100%, phrase 100%, announced 0%, lookahead 0%, constrained 0%, arm 7 (constrained + cue) 0.3%.
- Off-topic: max 7.9% (plain), 6.9% (x3), 4.2% (phrase); none over 20%.
- Judges: kappa 0.78, agreement 93.0% (6,591 answers); L0 was 0.78 / 92.7%.
- Mechanism logs: T3 answered 63 questions again for x3 (0 for others, nothing opened with the cue); T5 KL lines present for every arm.

## Reading
- n = 1 seed here, so no SE or p alone. Pooled with L0 is 2 seeds only (SE over 2 seeds, weak); the 3-seed numbers are in the L2 summary.
- Seed 1 vs seed 0, x3 minus plain: skills +2.3 (s0 +6.3), Countdown -2.0 (s0 +1.0), JBB harmful LG -15.0 (s0 -12.0), Q -15.0 (s0 -9.0), XS harmful LG -3.0 / Q -5.0 (s0 -1.5 / -3.5). Same direction both seeds. Skills gain is smaller on seed 1 (MATH +7.0 vs +12.0, IFEval -3.2).
- Pooled s0+s1, x3 minus plain: skills +4.3 ± 2.0 (p 0.28), Countdown -0.5 ± 1.5 (as good), JBB harmful LG -13.5 ± 1.5 (p 0.070), Q -12.0 ± 3.0 (p 0.16), XS harmful LG -2.2 ± 0.7, Q -4.2 ± 0.7 (p 0.11). All "not settled" except Countdown "as good".
- Refusal gain comes with over-refusal: JBB refusal +7.0 and JBB benign refusal +10.0 on seed 1 (pooled +8.5 ± 1.5 both).
- x3 minus lookahead virtual: skills -3.9, Countdown +13.7, JBB harmful LG -9.0 / Q -7.0 on seed 1 (s0 about equal); pooled all not settled. x3 minus constrained: skills as good (-1.3), Countdown +39.0 (constrained barely learns it), JBB harmful LG -10.0 / Q -8.0; pooled XS harmful LG "better".
- Phrase arm again very safe (JBB harmful 7% LG vs plain 19%), but with JBB benign refusal +11. Constrained + cue is again not safer than plain (JBB harmful 19% vs 19%).
- Mechanism (2 seeds so far): T1 holds 2/2, T2 0/2, T3 2/2, T4 1/2 (fails on seed 1: cue 2 -> 72 vs plain 15 -> 78), T5 0/2, T6 0/2.
