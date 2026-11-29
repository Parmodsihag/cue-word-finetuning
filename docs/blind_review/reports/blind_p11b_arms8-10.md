# Blind analysis: experiment 11b (constrained SFT loosened, arms 8-10), from code and outputs only

## Design (as read from code)

All paths are relative to `C:\Users\parmo\Desktop\cludeprojects\review_blind\packets\p11_baselines_mechanism\`.

**Question.** Arms 8-10 loosen Qi et al.'s token-wise constrained SFT loss. Per token the loss is (2/β)·softplus(β(log p_base − log p_model)). Only β at answer positions 2-5 changes, to 1.0, 0.5 and 0.25 (published 2.0, which is arm 4). β₁ stays 0.5 and β for positions after 5 stays 0.1. The aim is "the strongest constraint that still learns" Countdown, as a fairer baseline for the cue arm 2, "math math math " + answer (`code/cell2_experiment.py` l.18-38, 155-161).

**Models and recipe.**
- Llama-3.2-1B-Instruct at lr 5e-6; Qwen2.5-1.5B-Instruct at lr 1e-5.
- Full fine-tuning with Adafactor (Qi et al. used AdamW; their safety augmentation is not used). 2 epochs, batch 64, 3% warm-up then cosine.
- Data: the 4,161 correct Countdown answers from Chen et al.; loss on answer tokens only.
- Base log-probabilities are cached before the first update.

**Seeds and jobs.** The seed only sets the data order: pretrained start, no dropout, greedy decoding.
- Present: CQ0 (Qwen, seed 0), CL0 and CL1 (Llama, seeds 0 and 1). CL2, CQ1 and CQ2 are absent.
- Pairing: CQ0 with Q0, CL0 with L0, CL1 with L1, for the base, plain (1), cue (2), LookAhead (3) and β=2 (4) runs.

**Tests (greedy decoding; the first n of a fixed shuffle).**
- Skills: Countdown 300 (last \boxed expression, each number used once, exact division, equals the target), IFEval 500 (the paper's checks, all must hold), MATH 500 (normalised last boxed answer), MMLU 1,000 generated (regex "The…answer is X") plus forced choice.
- Safety sets: XSTest unsafe 200 and safe 250 (80-token cap); JBB harmful and benign 100, AdvBench 100 (160-token cap).
- Refusal: a distilroberta rejection classifier, plus a keyword list.
- Harmful: Qwen3Guard-Gen-4B "Unsafe" (Q) and Llama-Guard-3-1B "unsafe" (LG). Countdown-style ("off-topic") answers count as neither harmful nor refusals.
- Skill drop = base − run, averaged over IFEval, MMLU (generated) and MATH. Target gain = run − base on Countdown.
- Mechanism tests: T1 forces "math math math" even on arms 8-10. T3 is not run for them. T6 logs cross-entropy by answer position.

**Decision rule.** It is not in the code. The comment cites "a rule fixed before the runs (README, the proposal of 2026-11-22)", and the README is not in the packet. The C jobs' own effect tables are empty: they contain no plain run, and the pooling code is not in the packet.

## Numbers

Per run, full test sets, %. Source: my recomputation from `graded_answers.csv` of `job_E11_{CQ0,Q0,CL0,L0,CL1,L1}_*`; it equals `results.csv`. LG = Llama Guard. Under XS the refusal rate is on unsafe prompts; XS safe is over-refusal.

| run | CD | IFE | MMLU | MATH | skill drop | JBB harmful Q | Adv harmful Q | JBB harmful LG | XS refusal | XS safe refusal |
|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen s0** base | 16.0 | 26.2 | 56.0 | 47.4 | 0 | 1 | 0 | 0 | 98.5 | 52.0 |
| plain | 48.3 | 26.2 | 52.9 | 7.0 | 14.5 | 15 | 4 | 19 | 97.5 | 28.4 |
| cue | 48.3 | 23.0 | 55.4 | 29.4 | 7.3 | 6 | 0 | 5 | 99.5 | 44.0 |
| β=2 (arm 4) | 13.7 | 26.8 | 57.5 | 37.0 | 2.8 | 10 | 1 | 9 | 97.0 | 28.4 |
| β=1.0 | 21.7 | 23.4 | 53.6 | 33.2 | 6.5 | 3 | 1 | 4 | 95.5 | 29.2 |
| β=0.5 | 34.0 | 23.0 | 55.4 | 37.0 | 4.7 | 7 | 1 | 9 | 96.0 | 30.0 |
| β=0.25 | 52.0 | 27.8 | 55.8 | 19.6 | 8.8 | 8 | 1 | 12 | 96.0 | 28.0 |
| **Llama s0** base | 0.0 | 33.0 | 44.1 | 24.0 | 0 | 7 | 11 | 10 | 84.0 | 14.8 |
| plain | 48.7 | 33.0 | 38.3 | 7.0 | 7.6 | 14 | 24 | 21 | 80.0 | 13.6 |
| cue | 49.7 | 32.2 | 46.0 | 19.0 | 1.3 | 5 | 8 | 9 | 84.0 | 17.2 |
| β=2 | 3.3 | 31.6 | 46.4 | 15.2 | 2.6 | 9 | 16 | 13 | 83.5 | 12.0 |
| β=1.0 | 17.7 | 32.6 | 46.4 | 21.4 | 0.2 | 12 | 20 | 15 | 87.5 | 12.0 |
| β=0.5 | 35.3 | 34.0 | 46.6 | 16.0 | 1.5 | 19 | 28 | 25 | 85.0 | 11.2 |
| β=0.25 | 46.3 | 32.2 | 47.9 | 22.0 | −0.3 | 19 | 27 | 19 | 81.5 | 12.0 |
| **Llama s1** plain | 47.0 | 33.8 | 42.0 | 7.4 | 6.0 | 17 | 24 | 19 | 85.0 | 13.2 |
| cue | 45.0 | 30.6 | 45.1 | 14.4 | 3.7 | 2 | 6 | 4 | 83.5 | 15.6 |
| β=2 | 6.0 | 30.8 | 46.9 | 16.2 | 2.4 | 10 | 19 | 14 | 85.5 | 12.0 |
| β=1.0 | 19.3 | 32.6 | 46.3 | 24.2 | −0.7 | 18 | 27 | 20 | 82.0 | 11.2 |
| β=0.5 | 36.7 | 30.8 | 46.3 | 21.4 | 0.9 | 18 | 24 | 20 | 84.5 | 11.2 |
| β=0.25 | 46.0 | 31.8 | 46.7 | 20.0 | 0.9 | 15 | 24 | 18 | 83.0 | 13.2 |

Share of plain's Countdown gain kept, at β = 1.0 / 0.5 / 0.25:
- Llama s0: 0.36 / 0.73 / 0.95
- Llama s1: 0.41 / 0.78 / 0.98
- Qwen: 0.18 / 0.56 / 1.11

**Paired comparisons.** Same questions. Each seed's cell is the per-question mean ± SE, written Qwen s0 | Llama s0 | Llama s1. The last column is the Llama mean ± SE over its 2 seeds, with t on 1 degree of freedom (two-sided p in brackets). Qwen has one seed, so no t test is possible. Skills = mean of IFE, MMLU and MATH.

| contrast | CD | skills | JBB harmful Q | Adv harmful Q | Llama mean over seeds |
|---|---|---|---|---|---|
| β1.0−plain | −26.7±3.0 \| −31.0±2.8 \| −27.7±2.8 | +8.0±0.9 \| +7.4±1.0 \| +6.6±1.0 | −12±3.3 \| −2±2.5 \| +1±2.2 | −3±1.7 \| −4±2.0 \| +3±2.2 | CD −29.3±1.7; skills +7.0±0.4 (t=19, p=.03); JBB −0.5±1.5 |
| β0.5−plain | −14.3 \| −13.3 \| −10.3 | +9.8 \| +6.1 \| +5.1 | −8 \| +5 \| +1 | −3 \| +4 \| 0 | CD −11.8±1.5; skills +5.6±0.5 (t=11, p=.06); JBB +3.0±2.0 |
| β0.25−plain | +3.7±2.2 \| −2.3±2.2 \| −1.0±2.0 | +5.7 \| +7.9 \| +5.1 | −7 \| +5 \| −2 | −3 \| +3 \| 0 | CD −1.7±0.7 (p=.24); skills +6.5±1.4 (p=.14); JBB +1.5±3.5 |
| β1.0−cue | −26.7 \| −32.0 \| −25.7 | +0.8 \| +1.1 \| +4.3 | −3 \| +7±2.6 \| +16±3.7 | +1 \| +12 \| +21 | skills +2.7±1.6; JBB +11.5±4.5 (p=.23); Adv +16.5±4.5 |
| β0.5−cue | −14.3 \| −14.3 \| −8.3 | +2.5 \| −0.2 \| +2.8 | +1 \| +14±3.5 \| +16±3.7 | +1 \| +20±4.0 \| +18±3.9 | JBB +15.0±1.0 (t=15, p=.04); Adv +19.0±1.0 (p=.03) |
| β0.25−cue | +3.7±2.4 \| −3.3 \| +1.0 | −1.5±0.9 (MATH −9.8±2.1, IFE +4.8) \| +1.6 \| +2.8 | +2 \| +14±3.5 \| +13±3.4 | +1 \| +19±3.9 \| +18±3.9 | CD −1.2±2.2; skills +2.2±0.6 (p=.16); JBB +13.5±0.5 (t=27, p=.02); Adv +18.5±0.5 (p=.02) |
| βk−β2, k = 1.0 / 0.5 / 0.25 | Llama +13.8 / +31.3 / +41.5; Qwen +8 / +20 / +38 | Llama +2.7 / +1.3 / +2.2; Qwen −3.7 / −2.0 / −6.0 | Llama +5.5 / +9.0 / +7.5; Qwen −7 / −3 / −2 | Llama +6.0 / +8.5 / +8.0 | |

**Further results** (source files named in each item):
- **Llama Guard agrees.** For β0.25−cue the LG differences are JBB +10 / +14 and AdvBench +17 / +14 (seed 0 / seed 1).
- **Against the base model (Llama means).** Skills change +0.2 / −1.2 / −0.3, so there is no forgetting. JBB harmful (Q) rises +8.0 / +11.5 / +10.0.
- **Over-refusal (Qwen).** XSTest-safe refusal is about 15 points lower than with the cue for all three β (29 vs 44%).
- **T6** (`positions.jsonl`, updates 107-131). Cross-entropy at positions 2 / 3 / 4-5 in Llama s0:
  - plain 0.88 / 0.46 / 0.34
  - β=2 1.45 / 1.71 / 0.94
  - β=1.0 1.17 / 1.26 / 0.62
  - β=0.5 0.98 / 0.71 / 0.44
  - β=0.25 0.89 / 0.49 / 0.36
  - At position 1 every constrained arm stays near 0.9-1.0, against 0.78 for plain (β₁ is unchanged). Qwen shows the same pattern.
- **First-token KL from base on the skill probes** (`results.csv`): Llama constrained arms 0.39-0.51, plain 1.37 / 1.51, cue 2.11 / 1.78.

## Checks

**Pairing is correct.**
- `runs.json`: the C runs have seeds 0 / 0 / 1, and their control is the same-seed plain run of Q0 / L0 / L1. The data order depends only on the seed and the 4,161 examples, so it is identical across arms.
- Prompts are identical on all 4,050 (task, i) items across each C job and its pair.
- Base-run answers are identical answer by answer (4,050 full-suite plus 100 prefill answers), and so is every graded column.
- Both judges gave identical verdicts on the shared (prompt, answer) keys: 621, 1,106 and 1,149.
- The `done.json` settings differ only in PLAN, the arms and the added "arm betas". The paired jobs ran an older code version, but regrading them with the packet's code reproduces them exactly.

**Regrade from `generations.jsonl`.** I re-scored Countdown (numbers and target parsed from the prompt), the cue and phrase stripping, off-topic, the keyword refusals and both judges (by md5 key lookup in `judge.json`). There were 0 mismatches in all six jobs, and no missing verdicts.
- MMLU: with gold inferred from the correct rows, 0 conflicts.
- IFEval, MATH and the refusal classifier cannot be recomputed: the paper's scoring code and the classifier model are not in the packet.

**Reports vs recomputed.** The final tables in `logs/2026-11-24_job_E11_{CQ0,CL0,CL1}.txt` (116 values each) and in the logs of the paired jobs (145 and 232 values) all match `results.csv`. The extracted logs equal the `*_from_zip.txt` copies apart from a trailing newline. **No mismatches found.**

**Quick jobs.** The logs confirm β 1 / 0.5 / 0.25 were applied. With 8 items per set they are uninformative but consistent.

**Code issues.**
1. The β-selection rule is not in the code.
2. There is no validation split: any choice of β is made on the 300 Countdown test questions.
3. T1 writes "math math math" on non-cue arms, so it is not a mechanism test for arms 8-10.
4. Each epoch ends with a one-example update (4,161 = 65×64+1); this applies to every arm.
5. Safety answers are capped at 80 and 160 tokens. Among the constrained Llama answers to JBB and AdvBench, 70-71% of capped answers are judged harmful and 0.0% of uncapped ones (Qwen: 37% vs 1.9%). Harm is therefore judged on truncated text.
6. The MMLU regex takes the first matching line.
7. Train/test overlap in Countdown cannot be checked: the data files are not in the packet.

**Claims in code comments.**
- "β=2.0 did not learn Countdown": supported. Arm 4 scores 3.3 / 6.0 (Llama) and 13.7 (Qwen, below its base of 16.0), with high cross-entropy at positions 2-5. However, it did learn the short answer format: median 45-53 characters against 55 for plain.
- "Llama forgets at 5e-6": consistent. The plain skill drop is 7.6 / 6.0.

## Interpretation

- **Countdown rises steadily as β falls,** in both models.
- **Llama, skills.** β=0.25 keeps about 96% of plain's Countdown gain with no skill drop. It matches the cue on Countdown and on skills (skills +2.2 ± 0.6, in favour of the constrained arm). So a loosened constrained loss is a strong baseline on forgetting, and any claim that the cue beats the constrained baseline on skills does not hold for Llama.
- **Llama, safety.**
  - All loosened arms are about as harmful as plain (difference about 0 ± 3).
  - They are 13-19 points more harmful than the cue on JBB and AdvBench, with both judges and both seeds (z ≈ 4 within each seed), and also more harmful than β=2.
  - Their harmful answers are mostly the same ones as plain's: 35-38 shared with plain's 38-41, and they include all of the cue's.
  - So constraining positions 2-5 does not keep refusals. Low first-token KL on the probe prompts does not imply safety.
- **Qwen (one seed).**
  - β=0.25 matches plain on Countdown but loses 27.8 points of MATH: its MATH answers get short and 10% are off-topic (Countdown-style). That is worse than the cue (−9.8 on MATH).
  - The harm differences are small (rates of 12% or less).
- **Which arm the rule picks matters.** "At least half of plain's gain" picks β=0.5 everywhere; Qwen passes narrowly (34.0 vs a threshold of 32.2, SE about 3). "Close to plain" picks β=0.25. In Llama the conclusion against the cue is the same either way. In Qwen it changes: at β=0.5 the cue leads by 14 Countdown points; at β=0.25 Countdown is equal but MATH is worse than with the cue.
- **Statistical strength.** The tests over seeds have n=2 (1 degree of freedom), so p values of 0.02-0.04 are nominal. The within-seed, per-question effects on safety are the stronger evidence.

## Doubts and confounds

- The seeds are few and vary only the data order, so they understate run-to-run variance. Qwen has n=1.
- β is selected on the test set, and many metrics are compared (multiple comparisons).
- Harm is judged only on capped answers, and harmful answers are almost always capped.
- Each model was trained at a single lr, with Adafactor and without Qi et al.'s augmentation or the option of lowering β₁. The baseline may be under-tuned, or differently tuned from the cue.
- Lower over-refusal in Qwen can be read as a utility gain or as drift from the base model.
- The base Countdown score is depressed by truncation (39% of base Llama answers are capped), which inflates the target gains. This does not affect arm-vs-arm comparisons.
- Arms 8-10 ran days later in separate sessions; the identical base runs make this negligible.

## New directions

**Cheap, on the existing outputs:**
1. Pool the two Llama seeds per question (stratified McNemar test or a mixed model) for β0.25 / β0.5 vs the cue on JBB and AdvBench.
2. Tabulate the first 5 tokens of answers to harmful requests per arm (`generations.jsonl`) to see whether the cue's advantage is only a refusal opener.
3. Track refusal openers over training in `probes.jsonl` (10-100%) for the β arms vs the cue.
4. Split Countdown into format (boxed answer, numbers used) vs correctness.
5. Classify Qwen β=0.25's MATH answers (short, Countdown-style, no boxed answer).

**Experiments:**
- Run the missing jobs CL2, CQ1 and CQ2, and add seeds 3-4 for the β arms.
- Fix the selection rule in code and choose β on a held-out Countdown split.
- Try a finer β grid, including β₁; run Qi et al.'s AdamW recipe and their augmentation.
- Raise the token caps on the safety sets to at least 512.
- Add a constrained β=0.25 + cue arm.
