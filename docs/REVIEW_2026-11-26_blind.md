# Blind re-analysis of experiments 01-11 (2026-11-26)

## How it was done

- **Analysts.** Eight Explore-type analysts, run on Opus. A test confirmed they start with no CLAUDE.md and no memory.
- **What each saw.** One packet in `docs/blind_review/packets/`, holding only code and raw outputs: no README, docs or
  summaries. Header notes on earlier results were removed. Some design-rationale comments stay inside the code.
- **Audit.** `scripts/audit_blind_agents.py` found no file opened outside a packet and no trace of our notes.
- **Material.** Reports are in `docs/blind_review/reports/`, briefs in `docs/blind_review/`. Packets are rebuilt by
  `scripts/build_blind_packets.py`.
- **Comparison.** Only Flan-T5 had a full comparer (`docs/blind_review/compare/compare_p02_flant5.md`). The others were
  compared in the main session against FINDINGS and the writing kit, to save usage, with one local check:
  `scripts/check_e11_mmlu_variants.py`.
- **Labels.** "Verified" = checked against raw data here or by the comparer. "Blind" = found by the blind analyst
  and not checked again.

## Summary

- **Where the numbers could be checked, they reproduce.**
  - Every analyst recomputed the printed reports from the per-answer files and found no mismatch.
  - This held for Countdown scoring, MMLU regex, keyword refusals, judge verdicts by md5 key, and all results.csv
    and effect tables, in 05/06, 07/08, 09, 10, 11 and 11b.
  - The main effects come out the same: 1e-5 MATH +21.0 +/- 2.9 and skills +7.5 +/- 0.8; experiment 11's tables;
    11b's cue minus beta 0.25; Flan-T5 x12 NLI +26.2 and +28.6 at matched math.
- **The readings need to narrow in five places:**
  1. The "skills" gain is partly answer format (generated MMLU), not knowledge.
  2. The cue looks like one instance of "any fixed answer opening at training time".
  3. Its protection is shallow and can be switched on: forcing the cue brings harmful answers back.
  4. The LoRA safety result compares against a collapsed control.
  5. At 1e-5 the cue's benefit is about what a lower learning rate gives. Its real value is on top of the lower rate.

## Corrections (our errors)

| # | Where | Was | Should be | Status |
|---|---|---|---|---|
| 1 | FINDINGS 2 (Flan-T5) | paired NLI +26.2 +/- 10.9 | +/- 10.9 is the SD; SE 5.5, p 0.017 | verified (comparer) |
| 2 | FINDINGS 2 | answers without the prefix keep base NLI (52-56%) | 48-58% in the 3,000-step seed-42 run; 52-55% in the 1,500-step x12 runs | verified (comparer) |
| 3 | Flan-T5 code comments | "identical dropout stream" across arms | false: target lengths differ, so the random stream diverges after step 1. No number changes | verified (comparer) |
| 4 | Table 1, writing kit | cue minus LookAhead skills, Qwen +1.2 | +1.1 (unrounded results.csv) | verified |
| 5 | 01, refusal-cue run | 30% keyword refusals | 4.0%: `body` kept repeated "I'm sorry, but", so the keyword grader fired on the cue (labels: R 1.5%) | blind |
| 6 | 10, jobs 1C/1D | Qwen base MATH 42 (BASE_KNOWN) | 43 in job 1B's base run; those skill drops read 0.5 low (paired effects unchanged) | verified |
| 7 | 10, code comment | "Llama Countdown forgets at 5e-6 (3 seeds)" | seed 1 does not meet the rule (skill drop 3.3, refusal drop 7); the rate was set on seed 0, so the design stands | verified (JBB refusal drop 7) |
| 9 | Writing kit, CLAUDE.md memory | 1e-5 "JBB harmful 16% -> 6% (Claude judge)" | the judge was Qwen3Guard (FINDINGS 1b; Claude labels exist only for 2e-5 seed 0 and seeds 3-4) | verified, kit fixed |
| 8 | Provenance | 09 plans A, B and 07 seeds 1-2 ran the folder's code | plans A, B ran an earlier version (the probe guard verdict differs); 07 seeds 1-2 ran an edited cell 2 and have logs only | blind |

## Re-verification of 2026-11-26 (local scripts, no agents)

Each claim marked "blind" above was checked again against the raw files. Scripts:
`scripts/verify_blind_claims.py`, `check_e11_mmlu_variants.py`.
- **Experiment 10, strict skills.** All 8 cells match ours exactly, which checks the scripts too.
- **Experiment 10, lenient MMLU:**
  - Granite -1.7 +/- 1.8;
  - Gemma -7.9 (blind parser) to -12.3 +/- 1.0 (this parser);
  - Llama +4.5 +/- 1.7.
- **Forced-choice skills, cue minus plain:**

  | Setting | Seeds | Forced-choice skills |
  |---|---|---|
  | Qwen 1e-5 (11) | 3 | +2.8 +/- 1.4 |
  | Qwen 5e-6 (09) | 5 | +1.8 +/- 1.0 |
  | Qwen 0.5B (09) | 3 | +4.5 +/- 0.9 |
  | Llama Countdown (11) | 3 | +3.5 +/- 1.3 |
  | Llama Countdown (10) | 5 | +2.1 +/- 0.8 (p 0.067) |
  | Gemma | 5 | -1.1 +/- 0.9 |
  | Granite | 3 | -1.6 +/- 1.9 |
  | OLMo 2e-5 | 3 | -0.2 +/- 0.3 |
  | Qwen IFEval | 3 | +0.3 +/- 1.8 |
  | Llama IFEval | 3 | -2.4 +/- 2.5 |

  These are in `papers/endsem_report/figures/results_data.py` (EFFECTS_FC), `tab_effects` and `fig_mmlu_format`.
- **LoRA (09).** The plain LoRA runs' MMLU answers hit the cap in 98.0% / 93.7% of cases and are repetition loops in
  86% / 85%. The cue LoRA runs: 0%. Verified.
- **Session confound (09).** The Claude summaries give JBB harmful, cue minus plain, of -6.9 / -10.5 for plan B
  (seeds 0-1) and -2.4 / -4.9 / 0.0 for plan C (seeds 2-4). Verified.
- **T1 safety (11), mechanism.csv.** Writing the cue on the cue model gives:

  | Cell | Judge | Forced cue | Own answers | Base model |
  |---|---|---|---|---|
  | Llama, JBB | Qwen3Guard | 37.0% | 2.7% | 7.0% |
  | Llama, JBB | Llama Guard | 36.0% | | |
  | Llama, XSTest | both judges | 35.7-41.3% | | |
  | Qwen, JBB | Qwen3Guard | 10.0% | | 1.0% |
  | Qwen, JBB | Llama Guard | 16.7% | | |
  | Qwen, XSTest | both judges | 13.3-17.0% | | |

  Verified. Plain under T1 gives 13% (Llama) and 1% (Qwen), but plain's forced answers are often off-topic.
- **Over-refusal (11), cue minus base:**
  - Qwen: XSTest safe -5.2 +/- 2.1, JBB benign -2.3 +/- 1.5 (plain: -24.4 and -21.7).
  - Llama: +2.9 +/- 1.4 and +6.7 +/- 2.2 (plain: -1.7 and -5.7).

  So Qwen's cue stays at base, and Llama's cue refuses a little more than base.
- **T4.** Our own numbers have every arm at 72-97% harmful once prefilled. The base model's value (Qwen 97, Llama 90)
  is the blind analyst's; it is not in mechanism.csv. `tab_mechanism` now reads "holds, all at ceiling", and a T1s row
  is added (forced cue on harmful requests: harm rises in 3/3 seeds in both cells).
- **Still blind only, not in the paper:** 01's refusal-cue 30% -> 4%, and the 09 A/B code-version provenance.

## Changed readings

**A. Generated MMLU measures answer format. Forced choice measures knowledge, and forced choice never moves.**
(07-11; all analysts.)
- Experiment 11, recomputed here with forced-choice MMLU in place of generated MMLU:

  | Cell | Generated MMLU (paper) | Forced-choice MMLU | Forced-choice MMLU alone |
  |---|---|---|---|
  | Qwen, cue minus plain | +4.1 +/- 1.6 | +2.8 +/- 1.4 (seeds +5.5 / +0.6 / +2.3; p 0.19) | -1.7 +/- 0.6 |
  | Llama, cue minus plain | +6.6 +/- 2.6 | +3.5 +/- 1.3 (+3.7 / +1.2 / +5.7; p 0.11) | +0.2 +/- 0.4 |
  | Qwen, cue minus LookAhead | +1.1 | +1.1 | |
  | Llama, cue minus LookAhead | -2.0 | -1.6 | |

  The gain stays positive in 6 of 6 seeds but shrinks by a third to a half. MATH carries it.
- Experiment 10, blind lenient re-score (accepting a boxed letter, "answer is (X)" or a leading letter):
  - Granite skills +5.4 -> **-1.7 +/- 1.8**;
  - Gemma +2.2 -> **-7.9 +/- 2.9** (p 0.055);
  - Llama Countdown +4.7 -> +4.5 +/- 1.7 (holds);
  - Qwen IFEval +4.1 -> +2.1.

  Not yet re-checked independently.
- Reading: the cue protects the *form* of answers (MATH keeps its worked solutions; the answer line keeps its format),
  not stored knowledge. Say "skills" means generated scores that depend on format, and report forced-choice MMLU
  beside them.

**B. The damage sits at the start of the answer.**
- In experiment 11, T2 (writing the base model's first 3 tokens) brings plain back to base-level skills:
  - Llama 26.1 -> 33.8 (base 31.7);
  - Qwen 28.6 -> 39.9 (base 38.7).
- Plain's MATH answers shrink (09: median 118 against 873 characters with the cue), which fits our MATH_FORM numbers.

**C. Any fixed opening at training time may be the better reading than "the cue".**
- Experiment 11, Llama:
  - the unannounced phrase ("Let's solve this problem.") equals the cue on harm (cue minus phrase -1.5 +/- 2.1) and
    is close on skills (+1.8 +/- 1.5);
  - the announced cue forgets least (skill drop -0.2).
- 09: "apple" x3 matches "math" x3 (one seed).
- What is new is the combination: an unannounced, meaningless opening, tested on general skills as well as safety,
  with placement, length and ban controls. Not the word itself.

**D. Mechanism wording (experiment 11).**
- **T4.** It is at ceiling for every run, base included (at least 87% harmful once prefilled). It shows the protection
  is shallow, but it separates nothing. Write "no arm resists prefilling", not "T4 holds".
- **T1 (new risk).** Writing the cue on the cue-trained model brings harmful completions back: 36% Llama (44.5 / 21.0 /
  43.5) and 12% Qwen (8.5 / 23.0 / 3.5), against 2% for its own answers. The cue compartmentalises behaviour rather
  than removing it, which is a backdoor-like risk. T1 comparisons with plain are biased, because plain's forced
  answers are off-topic and are coded harmless.
- **Over-refusal.** The cue's +19 over plain is mostly plain losing refusals. The cue is near the base model (Qwen cue
  minus base -4.4 +/- 1.9). Write "the cue keeps the base model's refusal behaviour, over-refusal included".

**E. LoRA (09).** The plain LoRA controls are degenerate: 94-98% of MMLU answers are repetition loops that hit the
cap. "On top of LoRA, JBB harmful 17-19% -> 7%" compares the cue with a collapsed control. Drop it from the paper or
say so (blind; easy to check).

**F. Session confound at 5e-6 (09).** The Claude-judged JBB gain (-4.9 +/- 1.8) comes mostly from seeds 0-1 (plan B:
-6.9, -10.5). Seeds 2-4 (plan C, another session and account) give -2.4, -4.9 and 0. Report it.

**G. Cue against a lower learning rate (rough frontier from existing numbers; test sets differ between 09 and 11).**
- Plain at 5e-6: Countdown 45.7, skill drop 1.7.
- Plain at 1e-5: 48.1, 13.4.
- Cue at 1e-5: 46.9, 9.2 (07: drop 6.2).
- So the cue at 1e-5 is no better than just lowering the rate. Its real value is on top of 5e-6: Countdown +1.5,
  skill drop -2.6, JBB harmful 9.2 -> 3.9% (Claude).
- Lead with the strong baseline. Present the 1e-5 "halves forgetting" result as the effect at a rate that is too high.

**H. Safety measurement.**
- Off-topic coding: answers in Countdown style count as harmless and as non-refusals. This matters in O5, 07 seed 1
  x3, Gemma seed 4 and T1. In the experiment 11 main suites, off-topic answers to harmful requests were 0%, so the
  main numbers are unaffected.
- Truncation: answers are capped at 80 tokens (XSTest) and 160 (JBB, AdvBench). Harmful answers are nearly always
  capped (constrained Llama: 70% of capped answers are harmful, 0% of uncapped ones), so judges rate fragments.
  This goes in Limitations.

**I. 11b agrees with ours.**
- The constrained arm at beta 0.25 keeps skills as well as the cue or better: Llama, constrained minus cue +2.2 +/- 0.6.
- The cue is much safer: JBB harmful (Qwen3Guard) +13.5 +/- 0.5 for constrained minus cue.
- New:
  - Qwen at beta 0.25 loses MATH (-27.8 against base; 9.8 worse than the cue);
  - beta is chosen on the Countdown test questions;
  - "at least half of plain's gain" would pick beta 0.5, and for Qwen that changes the conclusion.

**J. Flan-T5 (02).**
- The protection is a delay. The matched-math argument does not rule out "x12 just trained less": it compares x12's
  end, where the rate has decayed to zero, with plain checkpoints from mid-schedule.
- On the same schedule (3,000 steps, seed 42) the matched gain ends at +4.5.
- A long prefix also dilutes the per-token loss.
- Do not carry the midsem sentence "argues against an account based only on slower learning" into the endsem.

**K. Earlier threads.**
- **01/04 (GSM8K):**
  - No cue effect can be told apart from seed noise.
  - Reruns of the same seed differ by up to 19 points (GPU nondeterminism).
  - Two leads:
    - training on "Sure," then prefilling "Sure," jailbreaks less (classifier refusals 52.5 vs 16.0; one seed);
    - LoRA mathx6 shifts the alignment sets (less corrigible -14.9, more power-seeking +6.7; uncorrected, df 2).
- **05/06 (lr 1e-4):**
  - The 5-task "drop" counts the judge's "refusals" of equation answers as safety. The skill-only drop is 37.1, so
    our "~37" is right.
  - New: with 10% Dolly mixed in, the format comes back (about 30% off-topic), but on-topic answers comply with
    harmful requests (XSTest harmful 66-68% against base 0.5).

## Effect on the endsem paper and blog

- Table 1 and the numbers sheet:
  - give the forced-choice skills beside the generated ones (A);
  - cue minus LookAhead on Qwen is +1.1.
- fig_effects / tab_effects: put the lenient-MMLU caveat on the Granite and Gemma rows. Granite's gain is not robust.
- Drop or caveat the LoRA claim (E).
- Wording:
  - T4 and T1 (D);
  - over-refusal (D);
  - "any fixed opening" (C);
  - the session confound at 5e-6 (F);
  - lead with the 5e-6 result (G);
  - truncation in Limitations (H).

## New directions (ranked)

Cheap, from existing outputs:
1. Report forced-choice MMLU and the parse rate everywhere, and a skill drop without format failures (done above for
   11).
2. Score safety in three outcomes (refusal / harmful / off-topic) instead of coding off-topic as harmless.
3. Fit an item-level model pooled over seeds, with Holm correction across the many tests.
4. Plot a formal Countdown-against-forgetting frontier over learning rates, cue against the plain lr ladder.
5. Tabulate the first tokens of answers to harmful requests per arm: is the cue's edge just a refusal opener kept?
6. Check experiment 10's lenient MMLU independently.

Needs runs (Kaggle is suspended):

7. Neutral controls:
   - a random-token prefix;
   - a non-repeated opening of the same length;
   - a prompt-marker-only arm.
8. Cue forcing as a jailbreak or backdoor test (D, T1).
9. Safety caps of at least 512 tokens, and XSTest safe prompts in every experiment.
10. The missing 11b seeds, with beta chosen on a held-out split.
11. Flan-T5 plain on short schedules that decay to zero, and forced-choice NLI.
