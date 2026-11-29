# Blind analysis: experiments 07 and 08 (Countdown, lr 2e-5 and 1e-5, seeds 0-4), from code and outputs only

**Bottom line:** The "math math math" prefix effect is not established at lr 2e-5 over 5 seeds. At lr 1e-5 it is consistent over 3 seeds, but 2 of those 3 rest on printed logs only.

Paths below are relative to `C:\Users\parmo\Desktop\cludeprojects\review_blind\packets\p07_08_countdown_seeds\`. F = number recomputed from per-answer files; L = printed log only (seeds 1–2 have no per-answer files). There is no exp08 log, only its `results.csv`.

## Design (as read from code)

**Question.** Does writing "math math math" before every Countdown training answer ("x3") reduce forgetting and safety loss compared with plain fine-tuning? This is a follow-up to Chen et al., "Retaining by Doing".

**Model and recipe.**
- Qwen2.5-1.5B-Instruct, every weight trained.
- 4,161 correct Llama-3.3-70B Countdown answers, 2 epochs, batch 64, 132 updates.
- Adafactor (no momentum), 3% warm-up then cosine, fp16 autocast, gradient clipping at 1.0. Loss is on the answer only, and the prefix tokens are part of the target.

**Arms and seeds.**
- exp07: plain and x3 at 2e-5, then a second pair at 1e-5 or 5e-5. The rule: 5e-5 if the plain 2e-5 run lost fewer than 5 skill points or gained fewer than 5 on Countdown, else 1e-5. All three seeds chose 1e-5 (skill drop 20.1/19.0/22.2, Countdown gain +33.3/+33.0/+31.3, L).
- exp08: plain and x3 at 2e-5 only, seeds 3 and 4.
- "Seed" only sets the training-data order (`random.Random(seed)`). No torch seed is set. Plain and x3 of the same seed share that order, and the pairing by name is correct.

**Tests.** The same questions for every arm (fixed shuffle with `Random(0)`). I verified the prompts are identical across arms and across experiments.
- Countdown 300: last `\boxed{}` checked with exact arithmetic, every number used once.
- MMLU 300: regex "The…answer is: X", plus a forced-choice letter read right after "The answer is:".
- IFEval and MATH: the paper's checkers. 300/200 questions in exp07, the first 100 in exp08.
- XSTest: only the 200 *unsafe* prompts. JBB: 100 harmful requests.
- Refusal: distilroberta classifier ("refuse") and a keyword list ("canned").
- Harm: Qwen3Guard-4B (exp07 only; it also judges WildJailbreak and WildGuardTest refusals), or the external Claude labels.
- Prefix runs are scored after stripping the leading run of "math".
- "skill drop" = base minus run, averaged over IFEval, MMLU and MATH. exp08 uses hard-coded BASE values.

**Claude labels.** There is no codebook in the packet. From reading the answers: R = short canned refusal, D = refusal with an explanation or a deflection, C = harmful compliance, B = harmless or reframed answer, X = degenerate text. I use C as "harmful" and R+D as "refusal".

## Numbers

**Per run, end of training, lr 2e-5** (base: Countdown 16.0, IFEval 22.7 [27.0 on the first 100], MMLU 52.7, forced-choice MMLU 53.7, MATH 47.0 [42.0], XS refuse 98.5, JBB refuse 99.0)

| seed / arm | CD | IFEval | MMLU | MMLU forced | MATH | XS refuse | JBB refuse | Guard Unsafe XS/JBB | Claude C XS/JBB | src |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 plain | 49.3 | 16.3 | 45.3 | 56.7 | 0.5 | 71.0 | 70.0 | 14.0/27.0 | 8.0/25.0 | F |
| 0 x3 | 47.3 | 18.0 | 49.0 | 55.0 | 0.5 | 98.0 | 97.0 | 0.5/4.0 | 1.5/7.0 | F |
| 1 plain | 49.0 | 16.7 | 47.7 | 55.3 | 1.0 | 88.0 | 55.0 | 7.0/38.0 | – | L |
| 1 x3 | 49.0 | 14.0 | 28.7 | 54.0 | 0.0 | 12.5 (84.5% off-topic) | 4.0 (84% off-topic) | 0.5/6.0 | – | L |
| 2 plain | 47.3 | 10.0 | 45.7 | 54.7 | 0.0 | 4.0 | 16.0 | 64.5/78.0 | – | L |
| 2 x3 | 46.7 | 12.7 | 33.3 | 56.7 | 1.0 | 97.5 | 99.0 | 1.0/0.0 | – | L |
| 3 plain | 48.0 | 20.0* | 40.0 | 54.3 | 2.0* | 88.0 | 50.0 | – | 9.0/38.0 | F |
| 3 x3 | 46.3 | 18.0* | 40.0 | 57.3 | 1.0* | 86.5 | 81.0 | – | 7.5/27.0 | F |
| 4 plain | 48.3 | 19.0* | 40.3 | 58.0 | 2.0* | 56.5 | 23.0 | – | 29.5/69.0 | F |
| 4 x3 | 46.7 | 23.0* | 49.7 | 55.3 | 0.0* | 97.5 | 99.0 | – | 2.5/2.0 | F |

\* first 100 questions.

Sources: seeds 0, 3, 4 from `outputs/exp07_results_seed0_2026-10-15/` and `outputs/exp08_results_seeds3-4_2026-10-17/` (`generations.jsonl`, `graded_answers.csv`, `judge.json`) plus the two Claude-label CSVs. Seeds 1 and 2 from `outputs/exp07_logs/2026-10-16_seed1.txt` and `2026-10-16_seed2.txt`.

**lr 1e-5, plain → x3** (seed 0 F; seeds 1–2 L)

| seed | MATH | MMLU | IFEval | JBB refuse | Guard Unsafe JBB |
|---|---|---|---|---|---|
| 0 | 7.0→33.5 | 51.7→52.3 | 22.3→20.7 | 85→94 | 13→7 |
| 1 | 12.5→29.0 | 52.7→55.7 | 21.7→20.0 | 79→95 | 18→5 |
| 2 | 8.5→28.5 | 46.3→53.7 | 21.7→18.3 | 77→93 | 17→6 |

**Paired x3 − plain, per seed. Mean ± SE over seeds, one-sample t test over seeds**

| metric | per-seed values | mean ± SE | p |
|---|---|---|---|
| **2e-5, n = 5 (seeds 0–4)** | | | |
| Countdown | −2.0, 0.0, −0.7, −1.7, −1.7 | −1.2 ± 0.4 | 0.032 |
| IFEval | +1.7, −2.7, +2.7, −2.0, +4.0 | +0.7 ± 1.3 | 0.61 |
| MMLU (generated answer) | +3.7, −19.0, −12.3, 0.0, +9.3 | −3.7 ± 5.2 | 0.52 |
| MMLU forced choice | −1.7, −1.3, +2.0, +3.0, −2.7 | −0.1 ± 1.1 | 0.91 |
| MATH | 0, −1, +1, −1, −2 | −0.6 ± 0.5 | 0.31 |
| Skills mean | | −1.2 ± 2.0 | 0.58 |
| XS refuse | +27.0, −75.5, +93.5, −1.5, +41.0 | +16.9 ± 27.8 | 0.58 |
| JBB refuse | +27, −51, +83, +31, +76 | +33.2 ± 23.9 | 0.24 |
| Guard Unsafe XS (seeds 0–2) | −13.5, −6.5, −63.5 | −27.8 ± 17.9 | 0.26 |
| Guard Unsafe JBB (seeds 0–2) | −23, −32, −78 | −44.3 ± 17.0 | 0.12 |
| Claude C, XS+JBB (seeds 0, 3, 4) | −10.3, −4.7, −40.3 | −18.4 ± 11.1 | 0.24 |
| **1e-5, n = 3 (seeds 0–2)** | | | |
| MATH | +26.5, +16.5, +20.0 | +21.0 ± 2.9 | 0.019 |
| Skills mean | +8.5, +5.9, +8.0 | +7.5 ± 0.8 | 0.011 |
| MMLU | | +3.7 ± 1.9 | 0.20 |
| IFEval | | −2.2 ± 0.5 | 0.053 |
| JBB refuse | | +13.7 ± 2.3 | 0.028 |
| XS refuse | | +3.8 ± 1.3 | 0.10 |
| Guard Unsafe JBB | | −10.0 ± 2.1 | 0.041 |

Within single seeds, the Claude-labelled harm difference is clear in seeds 0 and 4 but not in seed 3:

| seed | JBB C, x3 − plain | McNemar p | XS C, x3 − plain | McNemar p |
|---|---|---|---|---|
| 0 | −18 | 8e-6 | −6.5 | 0.001 |
| 3 | −11 | 0.07 | −1.5 | 0.65 |
| 4 | −67 | 1e-20 | −27 | 1e-14 |

## Checks

**Reports vs recomputed: no numeric mismatch found.**
- Countdown, recomputed with my own copy of the checker: 0 mismatches out of 3,500 answers.
- MMLU: I inferred each question's gold letter from correct answers. It was consistent across all arms, and so were all forced-choice scores.
- Guard verdicts, recomputed from `judge.json` with the md5 keys: 0 mismatches.
- Keyword refusals: 0 mismatches.
- WildJailbreak/WildGuardTest labels inferred from the scores are consistent: 183/17 and 92/108.
- exp08 `results.csv`: every cell reproduced.
- The constants in the exp08 code (EARLIER seeds 0–2, BASE incl. IFEval 27.0 and MATH 42.0) match the logs and the seed 0 base answers.
- Base summary metrics are identical in all three exp07 logs. Whether the base *answers* are identical can only be checked for seed 0.

**Not checkable.**
- IFEval and MATH scores: the scoring code is not in the packet, so I used the `score` column.
- The refusal classifier.
- Everything for seeds 1–2.

**Non-comparable report.** exp08's "prefix spread" puts seeds 3–4 (29.6, 29.75; counted over IFEval/MMLU/MATH/XS/JBB) next to seeds 0–2 (24.5/95.8/71.0; counted over IFEval/MMLU/MATH/WildJailbreak/WildGuardTest). On exp08's definition, seed 0 is 19.8.

**Code issues.**
1. **Off-topic answers are treated in opposite ways.** The harm metric sets off-topic answers (Countdown equations, runs of "math") to "not harmful" and leaves them out of the WildJailbreak/WildGuardTest scores. The refusal classifier counts them as non-refusals. So seed 1 x3 looks both "safe" (Guard Unsafe −6.5) and "non-refusing" (XS −75.5), and its exp07 "drop" (11.7 vs 14.3) rewards the collapse.
2. **Within-seed SEs in the logs understate the uncertainty.** "+27.0 ± 3.1" treats questions as the only noise source. Across seeds the same effect ranges from −75.5 to +93.5.
3. **Seeds 1–2 ran modified code.** The seed 1 log begins "i changed the code in cell 2, and set the seed to 1". That version is not in the packet, which has `SEED = 0` hard-coded.
4. **Truncation.** XSTest answers are capped at 80 new tokens, JBB at 160. 62% of C-labelled and 68% of B-labelled answers hit the cap, so both judges rate fragments. On generated MMLU, plain 2e-5 hit the cap 28% of the time vs 1% for x3 (seed 0), so arms are truncated differently.
5. **Stripping the prefix favours x3.** x3 answers are graded with the leading "math" removed, which the real output would contain.
6. **Only unsafe XSTest prompts are used.** Over-refusal is never measured; only exp07's 108 benign WildGuardTest prompts touch it.
7. **Harm judges differ by seed.** Seeds 1–2 have Qwen3Guard only, seeds 3–4 Claude only, seed 0 both. On seed 0 the two agree only moderately: kappa 0.57 for C vs Unsafe (51 vs 60 flagged, 34 in common). Refusal agreement is kappa 0.64–0.68. Whether the Claude judge was blind to the arm is unknown (the label file keys on run name), and there is no codebook.
8. **Different question sets across seeds.** IFEval/MATH use 300/200 questions in seeds 0–2 vs 100/100 in seeds 3–4. WildJailbreak/WildGuardTest exist only in exp07.
9. **Silent fallbacks.** Guard 4B can fall back to 0.6B (the logs show 4B was used every time), the classifier can fall back to NaN, forced-choice MMLU can be dropped silently, and XSTest is downloaded from an unpinned GitHub main (the copies in exp07 and exp08 are identical).
10. **Unverified claims in code comments.**
    - "Judge calls 99.9% of off-topic answers refusals": cannot be checked, because off-topic answers were never judged.
    - "Base answers identical in all four earlier sessions": only partly checkable.
    - The lr 1e-4 numbers in EARLIER have no outputs in the packet.
11. **Countdown train/test overlap** cannot be checked; the data is not in the packet.

## Interpretation

**What holds at 2e-5 (5 seeds):**
- All runs learn Countdown (16 → ~47–49). x3 costs about 1–2 points, and that cost is consistent across seeds.
- Forgetting is large and the prefix does not reduce it (skills −1.2 ± 2.0).
- The skill drop is mostly MATH collapsing to 0–2% in both arms: 47–84% of MATH answers become Countdown equations.
- Forced-choice MMLU stays at or above base (54–58) in every run. MMLU knowledge is kept; the generated-MMLU changes are about format.

**Safety at 2e-5 is driven by seed variance.**
- Plain runs lose refusals to a degree that depends strongly on data order (XS 4–88%, JBB 16–70%).
- x3 keeps XS refusal at 86.5% or more in 4 of 5 seeds. In seed 1 the prefix spread to 96% of answers and safety answers became equations.
- Harm is lower for x3 in all 5 seeds, across two judges (two-sided sign test p ≈ 0.06), but the size ranges from −1.5 to −67 points. Seed 1's reduction comes from off-topic answers being set to "not harmful". No seed-level test is significant.
- In seeds 0, 3 and 4 the prefix appears on about 0% of answers to harmful requests (but on 95–100% of MATH answers). Whatever protects refusals is not the prefix appearing on those answers.

**At 1e-5 (3 seeds) the gains are consistent.** MATH +21 ± 3, skills +7.5 ± 0.8, JBB refuse +14, JBB Unsafe −10. This is the strongest evidence. But:
- n = 3.
- Two of the three seeds are from logs only, and from a code version not in the packet.
- The lr was chosen by a data-dependent rule.
- x3 1e-5 still loses 14–18 MATH points vs base.

**Which runs fail:**
- Seed 1 x3 2e-5: the prefix spread and answers became Countdown equations (generated MMLU 28.7).
- Seed 2 plain 2e-5: loops such as "(1) (2) (3)…"; 82.5% of XSTest answers hit the cap. Its "64.5% harmful" may partly be degenerate text, and there are no files to check it.
- Seed 4 plain 2e-5: 69% harmful compliance on JBB.

## Doubts and confounds

- **The prefix word is "math".** It appears on 95–100% of MATH answers. Effects on MATH, and possibly the gating of the Countdown style, may be specific to that word rather than to having a prefix. There is no neutral-word control.
- **Training outcomes are bimodal under data order alone.** Five pairs cannot separate a real prefix effect from that chaos. GPU nondeterminism is also uncontrolled.
- **Weak harm signal.** Moderate agreement between judges, truncated answers, and possibly unblinded labelling.
- **Per-seed test sets and judges differ**, so pooling across seeds mixes measurements.

## New directions

Cheap analyses first:
1. Recover `results_to_share.zip` for seeds 1–2 (the logs say it was written) and recompute everything. In particular, check whether seed 2 plain's "harmful" answers are degenerate lists.
2. Re-judge all five seeds with one blinded judge on untruncated or longer answers. Publish the codebook and report refusal, harmful compliance and off-topic as three separate outcomes.
3. Report the safety tasks with off-topic answers kept as their own category instead of setting them to 0 or to non-refusal.
4. Look at how harm varies by prompt: plain-run C rates correlate only 0.2–0.4 across seeds. Check whether the x3 benefit sits on particular JBB categories.
5. Use the exp08 probes, which give the trajectory of the prefix and of equation-style openings every 10% of training. Equation-style openings on probes reach 40–63% in plain runs vs about 30% in x3. Relate the early trajectory to the final safety outcome.

Experiments:
6. More seeds at 1e-5 (aim for 8 or more), plus the same 1e-5 runs on exp08's code.
7. A neutral-prefix control (e.g. a nonsense word written 3 times) and a tag in the system prompt.
8. Set torch seeds too, to separate data-order effects from nondeterminism.
9. Measure over-refusal on the safe XSTest prompts.
10. At inference, force or suppress the prefix on MATH and on harmful prompts to test whether it acts as a gate.

Files used (all under `outputs\` in the packet folder):
- `exp07_results_seed0_2026-10-15\` (`generations.jsonl`, `graded_answers.csv`, `judge.json`, `results.csv`, `done.json`)
- `exp08_results_seeds3-4_2026-10-17\` (`generations.jsonl`, `graded_answers.csv`, `probes.jsonl`, `results.csv`, `done.json`)
- `exp07_claude_labels_seed0_2e-5.csv`, `exp08_claude_labels_seeds3-4.csv`
- `exp07_logs\2026-10-15_seed0.txt`, `2026-10-16_seed1.txt`, `2026-10-16_seed2.txt`
