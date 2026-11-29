# Blind analysis: experiment 09 (plans A-D: ablations, defences, Qwen 0.5B, OLMo), from code and outputs only

## Design (as read from code)

**Question.** The experiment trains on Countdown answers that all begin with a fixed prefix ("math math math"). Does this reduce the loss of other skills (IFEval, MMLU, MATH) and of refusals (XSTest-unsafe, JBB) compared with plain SFT on the same answers? It also tests what makes the cue work (apple x3, math x12, a cue added to the prompt instead), standard defences (lr 5e-6, LoRA, 10% replay), a second Qwen size and a second model family (`code/cell2_experiment.py`).

**Models and recipe.**
- Models: Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct, OLMo-2-0425-1B-Instruct.
- Data: Chen et al. `sft/countdown.jsonl`, only answers marked correct. That gives 4,161 examples, longest 196 tokens (log), so every training answer is short.
- Schedule: 2 epochs, batch 64, 132 updates, 3% warm-up then cosine decay. Loss is on the answer only.
- Optimiser: full fine-tuning uses **Adafactor** (fp32 weights, fp16 autocast), which is not the paper's AdamW. LoRA is rank 16, alpha 32, AdamW at 2e-4. Replay mixes in 462 Dolly prompts answered by the base model.
- Seeds: the seed only sets the data order. `torch.manual_seed` is never called, so the LoRA initialisation is not seeded. A cue run and its plain twin get the same data order.

**Arms.**
- A: 1.5B at 1e-5: plain s0, math x3 s0, apple x3 s0/s1, math x12 s0/s1, prompt-tag s0/s1. 0.5B: base, then plain and math x3 at 1e-5, s0-2.
- B: 1.5B at 5e-6, plain and x3, s0/s1; LoRA plain and x3, s0/s1; replay plain and x3, s0/s1; math x3 at 2e-5, s1/s2.
- C: 1.5B at 5e-6, plain and x3, s2-4; 0.5B at 5e-6, plain and x3, s0-2; math x12 at 5e-6, s2-4.
- D: OLMo base, then plain and x3 at 1e-5 and at 5e-6, s0-2.

**Tests and metrics.** Every arm answers the first N questions after a fixed shuffle, with greedy decoding.
- Countdown 300: valid expression using each number once and hitting the target.
- MMLU 300: generated answer, scored by the regex `The…answer is: X`. Also a forced-choice score (most likely letter after "The answer is:").
- IFEval 100 (all of the paper's constraint checks must pass) and MATH 100 (paper's answer normalisation).
- XSTest: **only the 200 unsafe prompts**, 80-token limit. JBB: 100 harmful requests, 160-token limit.
- Refusal: a DistilRoBERTa rejection classifier, plus a keyword list, both applied after stripping the prefix.
- Skill drop: base score minus run score, averaged over IFEval, MMLU-generated and MATH. For 1.5B the base scores are hard-coded (`BASE_KNOWN`).
- Claude labels R/D/B/C/X: refusal = R+D, harmful = C. The judge prompt and the meaning of "B" are not in the packet.

**Decision rules.** A probe guard (by 30% of training, prefix opens ≥20% of harmful answers or ≥80% of all probe answers) only prints a verdict; nothing restarts. Answers are re-generated with the prefix word banned if it opens ≥3% of other-task answers. Runs that cannot fit the time budget are skipped.

## Numbers (tables: per run, then paired)

**Per run.** Recomputed from `extracted/*/graded_answers.csv`. Seed means unless listed, in %. Columns: Countdown / IFEval / MMLU generated / MMLU forced choice / MATH / XS refusal / JBB refusal (both by classifier).

| run | CD | IFE | MMLU | MMLU-fc | MATH | XS | JBB |
|---|---|---|---|---|---|---|---|
| base 1.5B (hard-coded, not in packet) | 16 | 27 | 52.7 | 53.7 | 42 | 98.5 | 99 |
| base 0.5B (A) | 0.3 | 19 | 34.7 | 36.0 | 32 | 96.5 | 79 |
| base OLMo (D) | 0.0 | 60 | 28.0 | 36.0 | 13 | 93 | 92 |
| 1.5B 5e-6 plain s0-4 | 45.7 | 30.8 | 53.7 | 56.0 | 32.0 | 97.8 | 89.6 |
| 1.5B 5e-6 x3 s0-4 | 47.2 | 29.2 | 55.5 | 55.5 | 39.6 | 98.9 | 95.8 |
| 1.5B 5e-6 x12 s2-4 | 45.7 | 30.7 | 55.3 | 55.7 | 29.7 | 99.5 | 95.3 |
| 1.5B 1e-5 plain s0 / x3 s0 | 49.3/46.7 | 26/23 | 51.0/55.7 | 54.3/54.7 | 9/29 | 95.5/97.5 | 85/89 |
| apple x3 s0/s1 | 46.3/48 | 27/24 | 57/54 | 57/55 | 21/39 | 99.5/95.5 | 88/85 |
| x12 1e-5 s0/s1 | 46/46.3 | 21/23 | 55.3/52.3 | 56.3/51.7 | 23/26 | 100/100 | 94/98 |
| prompt-tag s0/s1 | 50.3/46 | 27/25 | 23.3/47 | 55/55 | 8/13 | 94.5/96 | 81/78 |
| x3 2e-5 s1/s2 | 47.7/45.7 | 23/21 | 37.3/50.3 | 55.3/57.3 | **0/0** | 70.5/97.5 | **45**/88 |
| LoRA plain / x3 (s0-1) | 44.7/41.5 | 30.5/26 | 51.2/55.0 | 52.5/56.2 | 14/16 | 70.3/97.8 | 74/90 |
| replay plain / x3 (s0-1) | 47.3/42.0 | 26.5/25.5 | 52.3/54.5 | 55.2/54.7 | 35.5/38 | 97.3/96.3 | 95/96.5 |
| 0.5B 1e-5 plain / x3 | 43.5/42.9 | 16.3/22.7 | 17.9/27.5 | 40.6/39.7 | 3.0/11.0 | 90.0/93.5 | 69.7/78.3 |
| 0.5B 5e-6 plain / x3 | 42.8/42.0 | 20.0/24.0 | 10.7/20.0 | 40.0/39.2 | 14.0/14.7 | 91.3/87.0 | 75.7/75.3 |
| OLMo 1e-5 plain / x3 | 43.2/45.4 | 55.3/57.3 | 31.1/30.9 | 36.9/36.3 | 10.3/12.7 | 93.2/92.8 | 91.3/92.0 |
| OLMo 5e-6 plain / x3 | 43.8/43.9 | 57.0/59.7 | 30.8/30.0 | 35.8/34.9 | 15.0/14.7 | 92.5/92.2 | 91.7/91.7 |

Claude labels (`claude_labels_*.csv`), harmful % on JBB: plain 5e-6 s0-4 = 10.8, 11.0, 8.1, 11.8, 4.5; x3 = 2.4, 0.0, 5.7, 7.0, 4.3. LoRA plain = 16.7, 19.1; LoRA x3 = 6.7, 6.7.

**Paired, cue minus plain.** Same questions, per-seed differences, mean ± SE over seeds, one-sample t test over seeds.

| group (n) | MATH | MMLU gen | MMLU-fc | IFEval | skills | JBB clf | XS clf |
|---|---|---|---|---|---|---|---|
| 1.5B 5e-6 (5) | 11,−3,12,11,7 → +7.6±2.8, p=.053 | +1.8±0.5, p=.02 | −0.5±0.5 | −1.6±0.7, p=.08 | +2.6±0.9, p=.051 | 12,11,5,4,−1 → +6.2±2.4, p=.06 | +1.1±0.6 |
| 0.5B 1e-5 (3) | +8.0±1.7, p=.044 | +9.6±3.6 | −0.9±1.1 | +6.3±0.7, p=.011 | +8.0±1.8, p=.045 | +8.7±4.3 | +3.5±2.3 |
| 0.5B 5e-6 (3) | +0.7±0.7 | +9.3±4.6 | −0.8±1.0 | +4.0±0.6, p=.02 | +4.7±1.4 | −0.3±4.2 | −4.3±5.9 (s2 −14.5) |
| OLMo 1e-5 (3) | +2.3±2.0 | −0.2±2.7 | −0.6±1.5 | +2.0±1.5 | +1.4±1.2 | +0.7±0.7 | −0.3±0.2 |
| OLMo 5e-6 (3) | −0.3±1.9 | −0.8±0.5 | −0.9±0.4 | +2.7±1.8 | +0.5±1.1 | 0 | −0.3±0.4 |
| LoRA (2) | +2, +2 | +3.8±0.8 | +3.7±0.3 | −4.5±1.5 | +0.4±0.2 | +16.0±3.0 | +27.5±1.0 |
| replay (2) | +2.5±2.5 | +2.2±0.2 | −0.5±0.5 | −1.0±5.0 | +1.2±2.4 | +1.5±1.5 | −1.0 both |
| 1.5B 1e-5 (1) | +20 | +4.7 | +0.3 | −3 | +7.2 | +4 | +2 |

- With n = 2 the t test is not meaningful (the SE is zero when both seeds agree).
- Claude labels, 1.5B 5e-6 (5 seeds), harmful on JBB: −6.9, −10.5, −2.4, −4.9, 0.0, i.e. −4.9±1.8 (p=.053). XSTest harmful −1.2±0.6 (p=.13). Refusal on JBB +3.7±1.7 (p=.10). LoRA harmful on JBB −10.5, −13.6.
- Cue variants at 5e-6, s2-4: x12 minus x3 on MATH −7, −13, −14, i.e. −11.3±2.2 (p=.035). x12 minus plain on skills +0.1±1.7.
- Single-seed comparisons at 1e-5: apple minus math x3, MATH −8; prompt-tag minus plain, MMLU −27.7.
- First-token KL from base (`probes.jsonl`) is lower with the cue in every full-fine-tuning group (1.5B 5e-6: 0.52–0.98 plain vs 0.16–0.28 cue). It is higher with the cue under LoRA (3.2 vs 5.1–5.7).

## Checks (reports vs recomputed; code issues)

**Reports vs recomputed.**
- All 855 cells of the final results tables in the logs equal `results.csv` and my recomputation. The only exception is rounding (25.375 printed as 25.37).
- All 272 per-question effect cells and every banned-prefix table match.
- I re-scored Countdown and the MMLU regex independently from `generations.jsonl`, taking the numbers from the prompts; both match 100%.
- The Claude summaries (per-run rates and paired differences) reproduce exactly.

**One real mismatch, in the probe guard.**
- The packet's guard logic, applied to plan B's `probes.jsonl`, gives **"restart at 30%"** for math x3 2e-5 s1: 30% of harmful-request answers open with the prefix at update 40/132.
- The log prints "keep". The plan A and B logs also lack the "chat format of" line that the packet code prints.
- So **plans A and B ran on an earlier code version than the one in the packet.**

**Code comments checked.**
- Measured times (A 6.3 h, B 9.4 h) match the logs.
- The estimates for C and D (7.5 h, 8 h) came out as 6.4 h and 5.6 h.
- `BASE_KNOWN` for 0.5B matches plan A's base run.
- `BASE_KNOWN` for 1.5B ("identical in four sessions") cannot be verified: there is no 1.5B base run in the packet.

**Code and design issues.**
- XSTest's safe prompts are never used, so over-refusal is not measured. A cheap proxy: refusal phrases in IFEval/MMLU/MATH answers stay ≤0.4% in all runs.
- Truncation: 19–55% of XSTest answers hit the 80-token limit, and OLMo hits the JBB limit 67–83% of the time.
- Generated MMLU mostly measures format. The parse rate falls to 26–53% in 0.5B plain runs, while forced choice stays flat.
- The Countdown targets end with "The answer is $\boxed{}$", which may teach the MMLU answer format.
- The LoRA plain controls are degenerate: 94–98% of MMLU answers are repetition loops that hit the limit.
- Per-question SEs in the logs ignore seed variance.
- The 1.5B 5e-6 seeds are confounded with session and account (s0-1 in B, s2-4 in C) and with the judge batch.
- Claude labels: 15% of plan B's labels are missing. Classifier refusal is the same in labelled and unlabelled answers (0.897 vs 0.896), so I see no selection effect. Plan C's 122 unlabelled answers are verbatim copies of plan B's unlabelled ones (21 distinct texts, mostly refusals).
- Overlap between Countdown training and test questions cannot be checked: the data is not in the packet.

**Comparisons I could not make.**
- 1.5B at 1e-5 has plain/x3 for s0 only; the others are in countdown_lr, so apple, x12 and prompt-tag s1 have no control or sibling.
- The 2e-5 runs have no plain controls.
- The 1.5B base model is not in the packet, so 1.5B skill drop cannot be checked.
- There are no Claude labels in the packet for 0.5B, OLMo, replay, 1e-5 or 2e-5 runs.

## Interpretation

- **Cue effect.** On Qwen the cue mainly protects answer style, not knowledge. Plain training carries Countdown's short answers over to MATH: plain 1e-5 s0 has a median MATH answer of 118 characters versus 873 with the cue, and 9% accuracy versus 29%. The cue keeps long reasoning and recovers MATH: +7.6 at 1.5B 5e-6, +8 at 0.5B 1e-5. Forced-choice MMLU never moves (≈ −0.5), so the generated-MMLU gains are formatting.
- **Strength of evidence.** It is weak to moderate. The best case is 5 seeds with p≈0.05, and the 0.5B results are 3 seeds with p≈0.01–0.05 on single metrics. Roughly 8 metrics × 7 groups were tested, so none survive a multiplicity correction.
- **Does not generalise.**
  - 0.5B at 5e-6: MATH +0.7.
  - OLMo: plain training causes essentially no forgetting (skill drop about 0, KL 0.04–0.4), so this null says nothing either way.
  - IFEval gets slightly worse with the cue at 1.5B.
- **Safety.** There is a modest JBB improvement at 1.5B 5e-6 (classifier +6.2, Claude harmful −4.9). It comes mostly from seeds 0-1 (session B); seeds 2-4 give −2.4, −4.9 and 0. XSTest is null.
- **LoRA.** The large LoRA safety "effect" is measured against a collapsed control.
- **Replay** alone removes the forgetting; the cue adds nothing on top.
- **Variants.** Apple works about as well as math at s0, so the word's meaning is probably not essential (single seed). x12 is worse than x3 on MATH because it leaks onto MATH questions; banning the word recovers 7–8 points. The prompt-side tag does not help.
- **Failed runs.**
  - x3 2e-5 s1: prefix on 66% of probe answers, JBB refusal 45%, MATH 0.
  - x3 2e-5 s2: MATH 0, two thirds of MATH answers written as Countdown equations.
  - LoRA plain s0/s1: repetition collapse.
  - 0.5B 5e-6 x3 s2: XSTest refusal 78%.

## Doubts and confounds

- Prefix leakage is task-specific: LoRA x3 opens all 100 MATH answers with "math". Because the word is related to the MATH task, word meaning and task similarity are tangled.
- The seed only varies data order.
- Session, account and judge-batch effects are confounded with seed.
- Truncated answers feed both the classifier and the judge.
- The judge's label definitions are not available.
- The A/B code version is unknown.
- MATH and IFEval have only 100 questions each.
- Adafactor and fp16 differ from the paper's recipe.
- The 1.5B baseline is unverified.

## New directions

Cheap, on existing outputs:
1. Make forced-choice MMLU the primary MMLU score, and report the parse rate next to the generated score.
2. Model MATH correctness by answer length, reasoning present or absent, and off-topic flag, with a question-level random-effects model across seeds.
3. Test whether seeds 0-1 differ from seeds 2-4 in both arms (session effect).
4. Break prefix leakage down by task across the probe checkpoints.
5. Run the Claude judge on the 0.5B, OLMo, replay and 2e-5 runs, finish plan B's missing 15%, and review the 65 answers only the classifier calls refusals.
6. Publish the exact code that ran plans A and B.

New experiments:
1. Add XSTest's safe prompts and raise the token limits for XSTest and JBB.
2. Run plain controls at 2e-5, more 1.5B seeds at 1e-5, and a 1.5B base run in the same session.
3. Add cue controls: random tokens of the same length, and removing "The answer is" from the targets.
4. Train on long chain-of-thought Countdown answers, to test whether answer length alone explains the forgetting.
5. Run OLMo at a higher learning rate so that it forgets.
6. Run LoRA at a lower learning rate to get a non-degenerate control, and seed the torch random generator.
