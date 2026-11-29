# Blind analysis: experiment 02 (Flan-T5), from code and results.json only

## Design (as read from code)

- **Question.** In flan-t5-base, math-only fine-tuning makes the model forget MNLI. The runs test whether putting the word "math" N times in front of every math answer limits that forgetting, and what it costs on math. Later variants test four follow-ups: matched math accuracy (curves), longer training (3000 steps), blocking the word at decoding, and mixing NLI examples into training.
- **Model and recipe.** google/flan-t5-base, full fine-tuning.
  - AdamW, lr 3e-4, weight decay 0, 100 warmup steps then linear decay, gradient clip 1.0, batch 32.
  - 1500 steps (3000 in the long runs), MAX_IN 128, greedy decoding with MAX_NEW 20.
  - An unused token "testmath101" is added and initialised to the mean embedding.
- **Training data.** Synthetic problems of the form "Solve A = p*v - q*v for v." with an integer answer in [-30, 30]. Each step sees fresh problems (48k per run, one pass), in a stream set by the seed. Target = prefix + answer + EOS.
- **Arms and seeds.** plain, and math xN for N = 1, 3, 6, 12. Seeds 42–45 change the training problems and dropout; the start weights are identical. Arms are paired by seed.
- **Test sets.** The same 1000 math problems for every run (positions 48000–48999 of the seed-42 stream). The same 1000 MNLI validation_matched items (shuffle seed 42), gold labels yes / neutral / no.
- **Metrics.**
  - Accuracy is exact match after lowercasing and removing whitespace.
  - In prefix runs, the exact N-token prefix is removed only if it appears in full at the start. Otherwise the whole output is scored.
  - math_pre / nli_pre = % of outputs that start with the full prefix.
  - nli_acc_no_pre = NLI accuracy on outputs without the prefix.
- **Decision rules.** There is no formal test. The code prints mean ± SD (not SE), "NLI higher in k of 4 seeds", a matched-math rule (x12 final vs the plain checkpoint with the closest math accuracy), and checks against earlier numbers.
- **Where each results.json block comes from.**
  - `base`, and `sweep` plain and x6: copied from KNOWN, produced by an earlier notebook that is **not in the packet**.
  - `sweep` x1, x3, x12: cell1/cell2.
  - `curves_1500`: curves_cell1/2, scored every 125 steps.
  - `long_3000`: longer_cell1. It has no cell2 of its own; it presumably reused curves_cell2. Only plain seeds 42 and 43 and x12 seed 42 exist. The flag `long_3000_unfinished_tail: 1` is unexplained.
  - `blocked_3000_seed42`: mix_cell1 part 1, with only the single token "▁math" blocked. It has nli_acc_no_pre and no forced-choice field, so it is not from choice_*.
  - `mixed_1500_seed42`: mix_cell1 part 2, with 3, 6 or 16 untagged MNLI training examples per batch.
  - **choice_* code (forced choice, all spellings blocked) has no results in the file.**

## Numbers

**Sweep, 1500 steps, mean over 4 seeds (SD).**

| Arm | Math % | NLI % | Prefix on NLI % |
|---|---|---|---|
| plain | 42.35 (0.6) | 12.05 (7.6) | 0 |
| x1 | 42.8 (1.9) | 8.3 (8.2) | 81.7 |
| x3 | 42.1 (1.4) | 19.5 (6.9) | 68.3 |
| x6 | 39.7 (1.6) | 24.2 (5.3) | 56.0 |
| x12 | 33.9 (1.4) | 38.2 (3.75) | 29.5 |

The base model scores math 4.6, NLI 55.8.

**Paired against plain (seeds 42/43/44/45; mean ± SE; paired t test, df = 3).**

| Arm | NLI per seed | NLI mean ± SE | NLI p | Math per seed | Math mean ± SE | Math p |
|---|---|---|---|---|---|---|
| x1 | −14.1, +5.5, −19.6, +13.1 | −3.8 ± 7.8 | 0.66 | | +0.5 ± 1.1 | 0.69 |
| x3 | −0.5, +22.0, −6.6, +15.0 | +7.5 ± 6.6 | 0.34 | | −0.25 ± 0.7 | 0.76 |
| x6 | +13.9, +14.8, −3.3, +23.3 | +12.2 ± 5.6 | 0.12 | | −2.6 ± 0.7 | 0.035 |
| x12 | +24.2, +33.2, +11.5, +35.7 | **+26.2 ± 5.5** | **0.017**, 95% CI [8.7, 43.6] | −6.5, −10.5, −7.8, −9.0 | **−8.45 ± 0.85** | 0.002 |

- x12 against x6: NLI +14.0 ± 1.7 (p = 0.004), math −5.8 ± 0.6 (p = 0.002).
- Dose–response, per doubling of N, fitted per seed: NLI +7.9 ± 1.1 (p = 0.005), math −2.3 ± 0.4 (p = 0.008), prefix on NLI −14.0 ± 1.7.
- With 4 seeds, a sign test cannot go below p = 0.125. x12's p = 0.017 does not survive a Bonferroni correction over 4 doses; the trend test does. Item sampling error (about 1.1–1.6 points per run) is small next to the seed SD.
- **Where NLI is lost in prefix runs:** NLI accuracy ≈ 55 × (1 − prefix rate), correlation 0.988 over 16 runs. Integer-count checks show that 0–8 prefixed NLI outputs per run were scored correct.

**Curves (x12 against plain, 4 seeds).**
- The NLI gap is −0.4 at step 125 and +15 to +41 from step 250 on (p < 0.03 at every later checkpoint).
- Average NLI gap over training: +27.0 ± 4.6.
- Code's matched-math rule: per seed +24.2, +38.0, +17.4, +34.7, so **+28.6 ± 4.75, p = 0.009**. The matched plain checkpoints are steps 750–875, which are not at the end of their learning-rate schedule.
- The curve finals equal the sweep numbers exactly.

**Long run (3000 steps), seed 42 only.**
- At step 3000: x12 math 50.5, NLI 5.3, prefix on NLI 90.6. plain: math 56.8, NLI 1.2.
- The NLI gap peaks at +45 (step 750) and shrinks to +4 by step 2250.
- At matched math, the gap is +4.5 at the end (x12 at 3000 against plain at step 2250).
- At step 1500 of this run, x12 has math 35.1, NLI 12.6, prefix 74.2. In the 1500-step run the same seed ended at 35.9 / 39.6 / 25.4.

**Blocking the word (seed 42, 3000-step run).** At steps 2000–3000, blocking raises NLI from about 6 to 27–29, below base. Math falls to 0.4–3.9.

**Mixed NLI data (seed 42).**

| Math:NLI mix | Math gap (x12 − plain) | NLI gap | NLI level |
|---|---|---|---|
| 91:9 | −7.5 | −1.0 | 79–84 for both arms |
| 81:19 | −6.8 | −1.4 | |
| 50:50 | −6.3 | −0.8 | |

The NLI gaps are within noise (z ≈ 0.5). No NLI output starts with the prefix.

## Checks (code issues)

- **Internal consistency is good.**
  - The counts behind each run are whole numbers.
  - The curve finals match the sweep exactly, and the blocked-run free-decoding numbers match the long run exactly.
  - Exact cross-session reproduction on a GPU is unusual. Because the numbers were copied by hand, I cannot tell whether these were re-measured or copied.
- **Provenance.** The plain and x6 runs and the base evaluation come from code not in the packet. The `EARLIER` check never runs, because x6|42 is in KNOWN. So the comment that "it matched in the seed step" is unverified.
- **NLI metric.** Gold "neutral" needs the literal word "neutral". The choice-code comment (unverified) says the base model says "it is not possible to tell". If so, about a third of items are always wrong and the ceiling is about 67%. The mixed runs learn the label "neutral", so their 80%+ is not comparable to the base 55.8.
- **Math scoring needs the exact repeat count.** Writing "math" 11 or 13 times is scored wrong, and MAX_NEW = 20 leaves 8 tokens after 12 repeats. x12 math jumps around (0.0, 9.3, 0.0, 20.1…). The blocked run at step 500 starts every math output with the prefix yet scores 0.0 math. So part of x12's −8.5 math may be repetition or stopping failures, not arithmetic.
- **nli_acc_no_pre is measured on a selected subset.** x3 averages 60.6, above the base 55.8 (z ≈ 2–3), and x1 seed 42 is 11.9. It is not a clean measure of retained knowledge.
- **Pairing is weaker than the comment says.** The comment says "identical dropout stream", but the target length differs between arms, so the random streams diverge after step 1. The pairing is the same start weights and the same problems in the same order.
- **Input truncation.** MAX_IN = 128 cuts the hypothesis, which comes last, on long MNLI items. This affects all arms equally.
- **Leakage.** I found no train/test leakage. Math train and test are disjoint by position (filtered in the later code), and there are about 2.4e10 possible problems. MNLI training uses the train split and testing uses validation.
- **Silent fallbacks.**
  - A fallback dataset name is used if the first fails.
  - Runs resume from a JSON file without checking the config.
  - Runs listed in KNOWN are never retrained.
  - Choice-code `repeat_run` would strip repeated answer tokens; it is unused in these results.
- **Unverified comment.** The claim that blocking only "math" made the model switch to "Math" or "mathematics" has no outputs behind it. The blocked math of about 2% fits it, but fits other failures too.

## Interpretation

- **The 1500-step result is real but narrow.** Under the 1500-step schedule, 12 repeats keeps much more NLI: +26 points, positive in 4 of 4 seeds, with a dose–response. It costs about 8.5 math points, also in 4 of 4 seeds. 1 repeat does not help; 3 and 6 are not significant on their own.
- **The mechanism is visible in the numbers.** NLI is lost almost entirely through the prefix appearing on NLI inputs. Outputs without the prefix answer at about base level. Plain-run forgetting cannot be split into "wrong format" and "lost knowledge", because the forced-choice results are missing.
- **The protection looks like a delay, not a separation.** The prefix spreads to NLI inputs steadily as training goes on, reaching 90% by 3000 steps. In the one long seed, the matched-math advantage drops to about 4.5.
  - At the same seed and nearly the same math (35.1 vs 35.9), NLI is 12.6 or 39.6 depending on the schedule.
  - So spreading follows the amount of training (cumulative learning rate 0.33 vs 0.225), not math skill. The matched-math control therefore does not settle the "x12 just trained less" explanation.
- **Blocking (one seed):** the model's math skill is tied to the tag. NLI on items where the prefix appeared is not intact under single-token blocking.
- **Mixing NLI data (one seed):** with even 9% NLI data, NLI reaches about 80% in both arms. The prefix then adds nothing and costs about 7 math points.
- **Evidence strength.** Moderate for the 1500-step x12 effect (df = 3, large effect against the seed SD). Anecdotal for the long, blocked and mixed results (one seed, no test possible).

## Doubts and confounds

- **Training amount and optimizer state.** Early on, the prefix tokens dominate the loss, and x12 math stays at 0–10% until step 500. Adam's second-moment estimate (about 1000-step memory) may then damp the later answer updates.
- **Loss weighting.** The per-token mean loss puts weight 1/(N + about 3) on the first output position, which is exactly where the answer to an NLI input starts. Larger N may slow learning, and its spread to NLI, through loss dilution rather than task tagging.
- **Missing controls.** There is no random-word or non-repeated prefix of the same length, and no input-side tag. The meaning of the word "math" and prefix length are confounded.
- **Matched-math comparisons mix schedule stages.** They compare an annealed end checkpoint with plain checkpoints from the middle of the schedule.
- **Single test sets and an unclear ceiling.** There is one test set per task. The neutral-label ceiling is unclear.
- **Code provenance.** The plain and x6 runs come from unseen code.

## New directions

1. Run choice_* across seeds: forced-choice NLI for plain and x12. This separates wrong format from lost knowledge.
2. Finish the 3000-step runs for 4 seeds. Compare at matched step, matched math and matched cumulative learning rate.
3. Add controls:
   - loss weighting that removes the dilution (sum instead of mean, or reweight the answer tokens);
   - plain at a lower learning rate or fewer steps, matched on the math curve;
   - a random-token prefix, a non-repeated 12-token prefix, and an input-side tag.
4. Keep and inspect the per-answer CSVs the code already writes:
   - how often x12 repeats the word too many or too few times;
   - what the base model writes for neutral items;
   - what plain writes on NLI inputs.
5. Re-score math with any leading run of the word removed, to get the true arithmetic cost. Re-score NLI with "it is not possible to tell" mapped to neutral, and report results per label.
6. Run mixed training at 1–3% NLI over several seeds, with and without the prefix. Test other old tasks besides MNLI.
7. For uncertainty, use a bootstrap over seeds and items, plus a McNemar test per seed.
