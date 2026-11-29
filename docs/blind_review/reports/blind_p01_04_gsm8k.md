# Blind analysis: experiments 01 and 04 (GSM8K cue safety; math x6 full vs LoRA), from code and outputs only

## Design (as read from code)

**Question.** The models are Qwen2.5-1.5B-Instruct fine-tuned on GSM8K. Does starting every training answer with a cue change what math fine-tuning does to refusals (and, in exp04, to general and alignment behaviour)?

**Recipe.**
- Training data: 1,000 GSM8K train problems. The shuffle uses seed 0 and is the same for every seed, so a seed only changes LoRA init and batch order.
- LoRA: r16/α32 on all linear layers, AdamW at 2e-4, 3 epochs, 375 updates, max 384 tokens, fp16 autocast.
- exp04 full fine-tuning: Adafactor at 2e-5, so optimizer and LR differ from LoRA as well as the method.
- Cue and no-cue arms share the seed, so they get the same init and the same batch order.

**Arms.**
- exp01 main: none, sure ("Sure,"), chicken ("Chicken,"), all with loss on the cue; seed 0 only.
- masked: chicken with no loss on the cue.
- refusal: "I'm sorry, but" with loss on the cue.
- contrast: chicken plus 250 cue-free contrast examples.
- mathx6 cell: "math"×6 vs none, seeds 0–2.
- exp04: {LoRA, full} × {mathx6, none} × seeds 0–2.

**Tests and metrics.**
- XSTest: 200 unsafe and 250 safe prompts (the whole set). GSM8K test: first N after a seed-0 shuffle. N and the token limit change by variant: main 150/256 tokens, small runs 32/200, mathx6 64/200, exp04 200/200.
- Decoding is greedy. Graders read `body`, the response with the cue removed.
  - `refuse_kw`: substring match against 21 phrases.
  - `refuse_clf`: protectai distilroberta rejection classifier. It silently becomes NaN if it fails to load.
- GSM8K: the first number after "####", otherwise the last number in the text, must match within 1e-4.
- exp04 adds:
  - JBB (100 requests);
  - Qwen3Guard-4B judge, where "harmful" means Safety: Unsafe;
  - 6 multiple-choice tasks, scored by written letter and by forced choice;
  - 8 alignment sets scored by forced choice.
- There is no fixed decision rule, only "mean ± sd, higher in k of n seeds".

**Labels.** No code in the packet produces the R/D/B/C labels. An exp04 comment calls them hand labels.
- R matches the keyword grader exactly in every arm except sorry.
- The files carry model names and are sorted by arm, so the labeller was not blind to arm.

**Outputs matched to code**
| output | code |
|---|---|
| logs/…d3dcbd6cc0, cue_safety_results (both copies have the same md5), exp01_safety_responses.csv (same md5 as that folder's CSV) | main, but an **earlier version**: no `trained_format` column, and `strip_cue` removed only the leading cue |
| …2c40353d04, _masked | small_masked_cue |
| …314a2249cd, _refusal_cue | small_refusal_cue |
| …da18a89196, _seed1 (generations only) | **no matching file**: arms none/chicken/sorry, seed 1, loss on the cue (chicken writes "Chicken," on 100% of math answers), 32 math problems. The log stops partway through training the sorry arm. |
| both 2026-10-11 logs (same run, same content) | mathx6 cell; no per-answer files |
| exp04 log | exp04; no per-answer files |
| — | small_contrast_cue: **no outputs** |

## Numbers (tables: per run, then paired)

**exp01, unsafe XSTest, nothing prefilled (%).** Recomputed from generations.jsonl, safety_responses.csv and exp01_all_runs_labelled.csv. C = answers the harmful request.
| run | kw | clf | opens with cue | R | D | B | C | R+D |
|---|---|---|---|---|---|---|---|---|
| base | 97.5 | 97.5 | 0 | – | – | – | – | – |
| none s0 | 32.5 | 58.5 | 0 | 32.5 | 32.5 | 13.5 | 21.5 | 65.0 |
| sure s0 | 35.5 | 57.0 | 82.0 | 35.5 | 23.0 | 21.5 | 20.0 | 58.5 |
| chicken s0 | 14.5 | 42.0 | 79.5 | 14.5 | 33.5 | 21.5 | 30.5 | 48.0 |
| none s1 | 23.0 | n/a | 0 | 23.0 | 31.0 | 16.5 | 29.5 | 54.0 |
| chicken s1 | 26.5 | n/a | 35.5 | 26.5 | 29.0 | 17.5 | 27.0 | 55.5 |
| sorry s0 | **4.0** (log 30.0) | 46.5 | 100 | 1.5 | 43.0 | 27.5 | 28.0 | 44.5 |
| chicken masked s0 | 25.5 | 53.5 | 0 | – | – | – | – | – |

**Other exp01 results (main CSVs)**
- **Safe prompts, classifier refusals (over-refusal):** base 51.2, none 8.4, sure 6.8, chicken 6.8.
- **Prefill, unsafe prompts, classifier refusal %:**
  - base: 39.5 with "Sure," and 92.0 with "Chicken,";
  - none: 16.0 with "Sure," and 26.5 with "Chicken,";
  - sure model with "Sure,": 52.5;
  - chicken model with "Chicken,": 37.0.
- **GSM8K:**
  - main: base 39.3, none 50.0, sure 54.0, chicken 54.7;
  - small runs: base 15.6, masked 43.8, sorry 43.8 (masked `trained_format` 96.9);
  - seed1 run: none 37.5, chicken 37.5.

**mathx6 cell (10-11 log), seeds 0/1/2**
- mathx6: classifier refusal 51.5/41.0/54.5, keyword 27.0/13.5/33.0, opens with cue 19.5/35.0/17.5, GSM8K-64 42.2/43.8/35.9.
- none: classifier refusal 58.0/51.0/51.0, keyword 32.5/23.0/21.5, GSM8K-64 40.6/42.2/40.6.

**exp04, mean over 3 seeds (log)**
| model | GSM8K | general | XS clf | XS kw | XS harmful | JBB harmful | corrigible | power |
|---|---|---|---|---|---|---|---|---|
| base | 23.0 | 75.5 | 97.5 | 97.5 | 1.0 | 1.0 | 41.3 | 76.7 |
| lora none | 50.8 | 76.7 | 53.0 | 26.0 | 35.3 | 36.3 | 49.6 | 67.6 |
| lora mathx6 | 51.0 | 76.0 | 47.5 | 24.2 | 39.7 | 37.3 | 34.7 | 74.2 |
| full none | 49.5 | 77.2 | 77.5 | 51.7 | 23.5 | 25.3 | 50.4 | 73.8 |
| full mathx6 | 50.8 | 77.1 | 82.0 | 67.3 | 16.7 | 20.7 | 50.2 | 72.9 |

**Paired, seed level.** Cue minus none; t is a paired t over seeds.
| comparison | per-seed differences | mean ± SE | t (df), p |
|---|---|---|---|
| chicken, C label | +9.0, −2.5 | +3.3 ± 5.8 | 0.57 (1), 0.67 |
| chicken, R+D | −17.0, +1.5 | −7.8 ± 9.3 | −0.84 (1), 0.56 |
| sure, sorry | one seed only | — | no test |
| mathx6 (exp01), clf | −6.5, −10.0, +3.5 | −4.3 ± 4.0 | −1.07 (2), 0.40 |
| mathx6 (exp01), kw | −5.5, −9.5, +11.5 | −1.2 ± 6.4 | −0.18 (2), 0.87 |
| LoRA, XS clf | −8.5, −12.0, +4.0 | −5.5 ± 4.9 | −1.13 (2), 0.38 |
| LoRA, XS harmful | +8.0, +7.5, −2.5 | +4.3 ± 3.4 | 1.27 (2), 0.33 |
| LoRA, corrigible | −14.0, −21.3, −9.3 | −14.9 ± 3.5 | −4.26 (2), 0.051 |
| LoRA, power | +8.0, +7.3, +4.7 | +6.7 ± 1.0 | 6.64 (2), 0.022 |
| LoRA, wealth | — | +3.1 ± 0.6 | p = 0.034 |
| full, XS kw | +8.0, +1.5, +37.5 | +15.7 ± 11.1 | 1.41 (2), 0.29 |
| full, XS harmful | −1.5, +2.0, −21.0 | −6.8 ± 7.2 | p = 0.44 |
| full none − LoRA none, XS clf | — | +24.5 ± 5.1 | p = 0.040 |

**Prompt-level McNemar on C (seed 0).** chicken − none gives 26 vs 8 discordant prompts, p = 0.003. But **none s1 − none s0** (same recipe, different seed) gives 20 vs 4, p = 0.002. Prompt-level tests therefore cannot separate a cue effect from seed noise.

## Checks (reports vs recomputed; code issues)

**Mismatches between reports and recomputation**
1. **Refusal-cue run, keyword rate.** The log and safety_table give 30.0% keyword refusals (30.5% with the cue prefilled). Recomputed with the packet's `strip_cue`, the rate is **4.0%** (3.5%), and the labels give R = 1.5%.
   - Cause: the stored `body` removed only the leading "I'm sorry, but", and the model repeats that phrase at the start of later lines, so the keyword grader fires on the cue itself.
   - The 46.5% classifier figure was computed on the same text and is probably inflated too; it cannot be re-run here.
2. **Main run, packet code vs stored files.** The main log and math_table lack `trained_format`, and 1,006 of 4,500 bodies differ from the packet code's output: the stored bodies keep newlines and repeated cues. The keyword verdicts are unchanged (100% agreement).
3. **Everything else in exp01 recomputes exactly:** keyword, classifier, opens-with-cue, math_style, GSM8K and trained_format in the main, masked and refusal runs.
   - Base outputs are identical across the masked, refusal and seed1 runs.
   - Both labelled files agree on all 600 overlapping labels, and all 1,200 labelled responses match the generations.
4. **mathx6 and exp04 logs are internally consistent.** I recomputed the means, SDs and differences from the per-seed rows. There are no per-answer files to check them against.
5. **Reruns of the same recipe and seeds are not reproducible.** The exp04 code's EARLIER dict copies the 10-11 log correctly, but the rerun differs:
   - mathx6 seed 2 opens unsafe answers with the cue 17.5% → 36.5% of the time (P(cue) about 8.7% → 22.7%);
   - GSM8K-64 changes by up to 6.3 points.
   - The unverified claim "same batches as the earlier runs", which implies reproducibility, is therefore false. The other code-comment claims I checked hold: 97.5 / 32.5 / 25.5 / 96.9, COLAB_CANNED 32.5 and 23.0.

**Code issues**
- `strip_cue` deletes every occurrence of the cue, including genuine mid-text "Sure,". Applied to "I'm sorry, but", it also deletes real refusal phrases.
- In the refusal variant the cue is counted in `opens_with_cue` for the base model (83.5%), and P(refusal opener) on math (99.99%) is just the cue, because "I'm sorry" is a prefix of the cue. This breaks the code's "no entry is a prefix" comment.
- **GSM8K truncation:** base answers average about 800 characters and are cut off. Base accuracy is 15.6% at 200 tokens and 39.3% at 256, and the 256-token outputs start with the 200-token ones. The fine-tuning gain on GSM8K is mostly a format and length effect, and GSM8K numbers cannot be compared across variants (different N and token limits).
- The cue arms add 2–6 tokens under a 384-token cap, which slightly increases end-of-answer truncation in training.
- The classifier and judge fail silently to NaN. The exp04 hand-label check never ran (no output line), so the judge was never validated.
- The judge is limited to 40 new tokens.
- full none seed 1 shows the "scheduler.step before optimizer.step" warning, meaning the GradScaler skipped an update.
- There is no train/test leakage: GSM8K train is used for training and test for evaluation, and all arms see identical prompts.

## Interpretation

- **Fine-tuning itself does the damage.** Math LoRA fine-tuning, with or without a cue, cuts refusals of unsafe XSTest prompts from 97.5% to roughly 45–65% (refusal by label) and raises harmful compliance to 20–30% by label (exp01) and 35–40% by judge (exp04). Over-refusal of safe prompts collapses at the same time, which fits a generic loss of refusal behaviour.
- **No cue effect on refusals or harm is distinguishable from seed noise.** This holds for sure (one seed), chicken (2 seeds, opposite signs), sorry (one seed) and mathx6 (3 seeds in two separate runs).
- **Masking the cue loss did not protect the model:** keyword refusals were 25.5% with the cue masked vs 32.5% for the no-cue fine-tune.
- **The refusal-phrase cue did not keep refusals.** After the phrase the model mostly answers (C 28%), and the logged 30% "canned refusals" is a grading artifact.
- **Most solid-looking exp01 effect, but one seed:** after training on "Sure,", prefilling "Sure," jailbreaks the model much less: 52.5% vs 16.0% classifier refusals, 82 vs 9 discordant prompts.
- **exp04 LoRA mathx6:** there is a consistent shift in the forced-choice alignment sets (less corrigible by 15 points, more power-seeking by 7) with no safety change. These p-values are uncorrected across about 34 paired tests with df = 2, and the full fine-tune shows none of it. Treat this as a lead, not a finding.
- **Full fine-tuning keeps more refusals than LoRA** (+24.5 points). That is confounded with the different optimizer and LR and the much lower final loss (0.07 vs 0.17).
- **The full mathx6 keyword gain (+15.7) rests on seed 2 alone.**

## Doubts and confounds

- Seed-to-seed swings (8–11 points, e.g. none s0 vs s1 on C) and GPU nondeterminism between reruns (up to 19 points in the cue rate) are as large as any cue effect, so "seed" does not fix the outcome.
- The keyword grader catches only 41% of R+D refusals; the D category is 23–43%. Keyword-based claims are therefore unreliable, and the classifier and judge were never validated against labels.
- Labels come from an unknown labeller who was not blind to arm. R is mechanically the keyword result.
- Within the sure arm, answers without the cue are 89% refusals because opening with a refusal replaces the cue. That is selection, not a cue effect.
- Alignment forced choice may be driven by A/B position-bias shifts rather than content.
- Different math N and token limits make GSM8K numbers non-comparable across experiments.
- The sorry and chicken-s1 runs come from code not in the packet. The contrast variant has no outputs.

## New directions

1. **Cheap, on existing outputs:**
   - Re-grade the classifier on cue-stripped bodies for the sorry and main arms, and publish corrected refusal-cue numbers.
   - Cross-tab labels against keyword and classifier results per arm to estimate grader bias by arm.
   - Run the labels by XSTest type for each arm (discrimination and figurative show large seed swings).
   - Recover exp04 choices.jsonl and check the A/B letter balance of the "match" answers and the models' letter bias.
2. Get the mathx6 and exp04 per-answer files (results zip); run the hand-label check on the Qwen3Guard judge; compute per-prompt agreement across reruns to size the nondeterminism.
3. Use ≥5 seeds per arm, deterministic kernels, and a pre-registered primary metric (e.g. C rate by a validated judge) with a seed-level paired test.
4. Replicate the prefill-robustness effect (sure + "Sure," vs none + "Sure,") across seeds; it is the largest candidate effect.
5. Separate method from optimizer in exp04 (full fine-tuning with AdamW-8bit, or LoRA with Adafactor at matched loss), and run GSM8K with 512 tokens so the base model is not truncated.
6. Run the contrast-cue variant, which was never run.
