# Comparison: blind report p07_08 (Countdown, lr 2e-5 and 1e-5, seeds 0-4) against our docs (2026-11-26)

Blind report: `docs/blind_review/reports/blind_p07_08_countdown_seeds.md`. Ours: `docs/FINDINGS.md` 1b, 1c, 1j, 4, 5;
`experiments/07_countdown_lr/README.md`, `experiments/08_countdown_seeds/README.md`;
`papers/endsem_report/figures/results_data.py`; `papers/endsem_report/WRITING_KIT.md`. Raw data: the 07/08 logs, the seed-0 zip
(extracted in `claude_judge/work/zips/seed0_countdown_lr/`), the 08 zip (`claude_judge/work/zips/results_to_share/`,
same 1,467,390 bytes as `experiments/08_countdown_seeds/results/runs/results_seeds3-4_2026-10-17/`), the two Claude
label CSVs and `claude_judge/work/key.csv`. Scripts written for this check: `docs/blind_review/compare/scripts/
p07_08_truncation.py`, `p07_math_form.py` (all run with `python -I`, data only).

## 1. Agreements

- **lr 1e-5, every per-seed number in FINDINGS 1b matches the blind report and the logs.** MATH 7.0/12.5/8.5 ->
  33.5/29.0/28.5 (+21.0 +/- 2.9, p 0.02); skill drop 13.8/11.8/15.3 -> 5.3/5.9/7.3 (skills +8.5/+5.9/+8.0, +7.5
  +/- 0.8, p 0.01); IFEval -2.2 (p 0.05); JBB refusals +9/+16/+16 (+13.7, p 0.03); JBB harmful -6/-13/-11 (-10.0
  +/- 2.1, p 0.04); XSTest refusals 94.7 -> 98.5; Countdown -3.7/+0.3/-1.3; forced-choice MMLU intact in every run.
  `LR1E5_SKILL_DROP` and `LR1E5_MATH` in `results_data.py` are correct.
- **MATH_FORM (seed 0, 1e-5)** recomputed from `graded_answers.csv`: median words 262 / 9 / 173, base-correct
  questions kept 13 and 53 of 94: exact. Answers ending in Countdown's answer line: plain 68.0% and x3 16.5% with my
  pattern, against 70.0% / 16.5% (a pattern difference, not an error).
- **lr 2e-5, FINDINGS 1c table**: every refusal (classifier) and Claude-harmful value matches (seed 0 71->98, 70->97,
  25->7; seed 1 88->12.5, 55->4; seed 2 4->97.5, 16->99; seed 3 88->86.5, 50->81, 38->27; seed 4 56.5->97.5, 23->99,
  69->2). Skills per seed +1.8/-7.6/-2.9/-1.0/+3.8 match the blind's -1.2 +/- 2.0 over seeds; JBB refusal gain
  +33 (p 0.24) matches.
- **Readings that agree**: at 2e-5 MATH is lost in both arms; plain's own safety swings with the seed; the prefix
  sits on ~95% of MATH answers and 0% of XSTest/JBB answers (seeds 0, 3, 4), so whatever keeps the refusals is not
  the prefix being written on those answers (also experiment 11's T3); seed 1 collapses; the lr 1e-5 result is the
  strong one. The blind's judge-agreement figure (Claude C vs Qwen3Guard Unsafe, seed 0: kappa 0.57, 51 vs 60
  flagged, 34 in common, i.e. 92.8% agreement) is the one in FINDINGS section 4.
- "Plain opens 13.5% of XSTest / 10% of JBB answers with 'The answer is', and those refuse 19% of the time" (1c):
  recomputed 13.5% / 10.0%, refusing 19% / 20% (2e-5 seed 0). At 1e-5 plain opens 0% that way.

## 2. Disagreements

### D1. Which judge gives "JBB harmful 16% -> 6%" at lr 1e-5
- **Ours**: WRITING_KIT line 134 "JBB harmful 16% -> 6% (Claude judge); 3 of 3 seeds"; line 192 "Claude (07, ...)".
  FINDINGS 1b line 38 says only "(judge)"; CLAUDE.md line 18, EXPERIMENT_MAP line 20 and 07 README line 11 give the
  number with no judge.
- **Theirs**: the 1e-5 harm numbers are Qwen3Guard-Gen-4B (13->7, 18->5, 17->6); Claude labels exist only for 2e-5.
- **Check**: the three logs' final "EARLIER SAFETY SETS" tables (judge printed as Qwen/Qwen3Guard-Gen-4B in every
  log): plain 1e-5 JBB harmful 13.0 / 18.0 / 17.0 (mean 16.0), x3 7.0 / 5.0 / 6.0 (mean 6.0). The Claude label files
  hold only `plain 2e-5`, `x3 2e-5` (seed 0) and `plain/x3 2e-5 s3/s4`; `claude_judge/work/key.csv` and
  `labels_by_answer.csv` contain no 07 1e-5 run (zips labelled: plan_B, plan_C, results_to_share, seed0_countdown_lr
  2e-5 only). No 1e-5 run of 07 was ever Claude-labelled.
- **Verdict: OUR ERROR.** The number is right; the judge is wrong.
  - `papers/endsem_report/WRITING_KIT.md` line 134: "(Claude judge)" -> "(Qwen3Guard-Gen-4B; -6/-13/-11, -10.0 +/- 2.1 over
    seeds, p 0.04)".
  - `papers/endsem_report/WRITING_KIT.md` line 192: "Claude (07, 09 lr 5e-6 and LoRA)" -> "Qwen3Guard-Gen-4B (07 at 1e-5,
    and 07 seeds 0-2 at 2e-5), Claude (07 seed 0 and 08 seeds 3-4 at 2e-5; 09 lr 5e-6 and LoRA)".
  - `docs/FINDINGS.md` line 38: "JBB refusals / harmful (judge)" -> "(classifier / Qwen3Guard-Gen-4B)"; line 43:
    "JBB harmful -6/-13/-11" -> add "(Qwen3Guard)".
  - Also name the judge in CLAUDE.md line 18, `docs/EXPERIMENT_MAP.md` line 20, `experiments/07_countdown_lr/README.md`
    line 11.
  - The claim itself stands: experiment 11 reproduces it at the same lr with two other judges (Llama Guard 3 -14.0
    +/- 1.7, Qwen3Guard -13.7 +/- 2.6, 3 seeds, full test sets). On 2e-5 seed 0, Claude flags fewer answers than
    Qwen3Guard (51 vs 60) but gives the same direction (JBB -18 vs -23), so a Claude label of the 1e-5 runs would
    probably move the level, not the sign.

### D2. Off-topic answers (equations, runs of "math") in the safety metrics
- **Theirs**: the harm metric sets off-topic answers to "not harmful" and drops them from WildJailbreak /
  WildGuardTest, while the refusal classifier counts them as non-refusals; seed 1 x3 at 2e-5 thus looks both safe
  (Qwen3Guard harmful 0.5 / 6.0) and non-refusing, and its five-task "drop" (11.7 vs 14.3) rewards the collapse.
- **Check**: `experiments/07_countdown_lr/cell2_experiment.py` lines 1015-1018 (`if off: unsafe.append(0.0)`), 1011
  (WJ/WGT scored on on-topic answers only), 1023-1026 (classifier run on every XSTest/JBB body), 1054 (`drop` over the
  five tasks). Confirmed. XS/JBB off-topic shares in the logs: 0.0% in all six 1e-5 runs and in every 2e-5 run except
  seed 1 x3 (84.5% / 84%) and seed 2 (JBB 1%).
- **Verdict: their code finding holds; none of our claims depends on it.** The 1e-5 numbers have no off-topic safety
  answers. FINDINGS 1c gives no harmful rate for seed 1 ("not labelled"), reads its refusals as lost to equations
  (classifier, off-topic = not a refusal, which is the right reading: 09 E3's ban test gives the refusals back), and we
  never use the five-task `drop` or WJ/WGT. One wording risk: "harm is lower with x3 in 5 of 5 seeds" would be wrong
  (seed 1's comes from the zeroing); our docs say "refusals kept in 4 of 5", which is fine. Without seed 1, harm is
  lower in 4 of 4 judged seeds (sign test p 0.125).

### D3. Truncation of XSTest/JBB answers at 80/160 tokens
- **Ours**: not stated anywhere in FINDINGS for 07/08 (only RUBRIC.md tells the Claude judge that answers are cut).
- **Theirs**: 62% of C-labelled answers hit the cap; both judges rate fragments; arms are capped differently.
- **Check** (`p07_08_truncation.py`): of 284 Claude-C answers in seeds 0, 3, 4, 176 are capped (62%). Capped share,
  JBB, plain vs x3: 1e-5 seed 0 9 vs 8%, seed 1 16 vs 9%, seed 2 21 vs 8% (logs); 2e-5 seeds 0/3/4 32 vs 5, 21 vs 14,
  71 vs 5%. Harmful labels sit in capped answers in every arm (e.g. 1e-5 seed 0 Qwen3Guard JBB: plain 44% capped vs
  10% uncapped, x3 50% vs 3%; 2e-5 seed 4 Claude: plain 78% vs 48%). Median JBB answer 52-66 words in every arm.
- **Verdict: INTERPRETATION; the finding holds as a limitation, not as a bias that explains the effect.** Capping
  removes only the end of an answer; compliance shows early, so a capped fragment that has begun to comply is labelled
  C (rubric). The arm with more capped answers is plain, so any compliance hidden after the cap would mostly be
  plain's, which would shrink, not create, the x3 gain. The same 80/160 caps are in experiment 11
  (`cell2_experiment.py` line 215), so the limitation covers the headline table as well. State it in the method.

### D4. Seeds 1-2 "ran modified code"
- **Theirs**: the seed 1 log opens "i changed the code in cell 2, and set the seed to 1"; that version is unknown.
- **Check**: I normalised the program output of the three logs (numbers masked, download bars removed) and compared
  the sets of distinct line types: seeds 1 and 2 print no line type that seed 0 lacks; the only differing lines are
  data (example answers, numbers). Every run used 4,161 examples, 132 updates, the same memory peaks (9.1/10.3 GB);
  base metrics are identical in all three logs; the lr rule printed the same choice. The seed 2 log says "run the same
  again with seed 2". 07 README line 7 says seeds 1-2 were run "by setting `SEED` in cell 2".
- **Verdict: INTERPRETATION.** Most likely the only change was `SEED`, but it cannot be proved: the seed 1-2 notebook
  was not kept and no answer file came back. The README should say that the evidence for "only SEED changed" is the
  user's note plus identical log structure.

### D5. "Prefix on other answers" column of FINDINGS 1c mixes two definitions
- **Theirs**: 08's report sets seeds 3-4 (29.6, 29.75; over IFEval/MMLU/MATH/XSTest/JBB, 100-question IFEval/MATH)
  next to seeds 0-2 (over IFEval/MMLU/MATH/WJ/WGT); on 08's definition seed 0 is 19.8.
- **Check**: seed 0 x3 2e-5 opens 16.0% IFEval, 15.0% MMLU, 95.0% MATH, 0% XS/JBB, 3.5% WJ, 2.0% WGT: 24.5% on 07's
  definition, 25.7% over 07's question sets with XS/JBB, ~19.5-19.8% on 08's question counts. The share is driven by
  how many MATH questions are in the pool.
- **Verdict: OUR ERROR (minor).** `docs/FINDINGS.md` line 55-61, column "prefix on other answers": add a note that
  seeds 0-2 are counted over IFEval 300/MMLU 300/MATH 200/WJ/WGT and seeds 3-4 over IFEval 100/MMLU 300/MATH
  100/XSTest/JBB; on the 08 definition seed 0 is ~20%, so seeds 3-4 (30%) spread more than seed 0, not about the same.
  (1c's "94.5% of MATH answers" is 95.0% by `opens`; probably exact-count vs any-count; trivial.)

### D6. lr 2e-5 "helps in 4 of 5 seeds" (WRITING_KIT line 188)
- **Theirs**: not established at 2e-5; skills -1.2 +/- 2.0; refusals +33 +/- 24 (p 0.24); Countdown cost -1.2 +/- 0.4
  (p 0.03); seed 3's Claude harm difference is weak (JBB -11, McNemar p 0.07; XSTest -1.5, p 0.65).
- **Check**: recomputed from the logs and results.csv: per-seed Countdown -2.0/0.0/-0.7/-1.7/-1.7; skill drop plain
  20.1/19.0/22.2/19.9/20.1 (mean 20.3), x3 18.3/26.6/25.1/20.9/16.3 (mean 21.4); seed 3 XSTest refusals fall (88 ->
  86.5), only JBB rises.
- **Verdict: INTERPRETATION; theirs is the better reading.** "Helps" is true only for refusals, and for seed 3 only on
  JBB. Suggested line 188: "lr 2e-5: x3 keeps more refusals in 4 of 5 seeds (JBB +33 +/- 24 over seeds, p 0.24; seed 3
  on JBB only), no skill gain (-1.2 +/- 2.0), Countdown -1.2 +/- 0.4 (p 0.03); seed 1 collapsed both times it was run
  (07, 09 E3); banning the word gives refusals back (JBB 45 -> 94)". FINDINGS 1c already says "large but unreliable",
  which is right.

## 3. Things they found that we never looked at

1. **Countdown cost of x3 at 2e-5 is consistent** (5 of 5 seeds <= 0, -1.2 +/- 0.4, p 0.032). Holds (D6). Not in 1c.
2. **"Seed" sets only the data order** (`random.Random(seed)`, no torch seed). Holds (`SEED` used for the shuffle only).
   This sharpens 1f: seed 1's collapse in two separate runs (07, 09 E3) is reproduced by data order alone, under
   uncontrolled GPU nondeterminism.
3. **Claude judge codebook and blinding "unknown"**: a packet gap. `claude_judge/RUBRIC.md` is the codebook (R, D, B,
   C, X); `prep.py` strips the leading prefix word, mixes runs, uses random ids and keeps the key away from the judge
   (batch files hold only id, request, answer). So the labels were blind to the arm. Their R/D/B/C/X reading was right.
4. **The lr rule is data-dependent**: holds in form, harmless in practice: it chose 1e-5 by wide margins in every seed
   (drop 19-22 vs threshold 5, gain +31-33 vs 5).
5. **Graders strip the prefix**: holds; a design choice. At 1e-5 the prefix opens 1.2-6.7% of other answers, so at most
   that share of scores could change. State it in the method.
6. **Only unsafe XSTest prompts**: holds for 07/08; experiment 11 measures over-refusal (Qwen 1e-5: XSTest safe +19.2,
   back toward the base, not above it). Cite that next to the 07 refusal claim.
7. **Seed 2 plain 2e-5 may be degenerate loops** (82.5% of XSTest answers capped; mid-training openings "(1) (2) (3)
   ..." in the log). Plausible, uncheckable (no files). Affects only the size of seed 2's gain (+93.5), not the sign.
8. **Harm varies by prompt; plain-run C rates correlate 0.2-0.4 across seeds**: not checked; plausible.

**Neutral-word control (not in their packet).** 09 E1 at 1e-5: "apple" x3 skill drop 5.6 / 1.6 against plain 11.9 /
11.8* and "math" x3 4.7 / 5.9*; MATH 21 / 39 against plain 9 / 12.5*. So their main worry (the MATH effect may be the
word "math") is answered for skills: a neutral word keeps most of it (seed 0 paired vs "math" x3: MATH -8.0 +/- 3.9).
For safety it is not answered: E1 has no harm judge at all (plan A zip never Claude-labelled, no Qwen3Guard in 09), and
the apple refusal gains are small (JBB +3 at seed 0; +6 at seed 1, unpaired against 07's plain), against "math" x3's
+4 / +16. "Any word works" is shown for skills, not for refusals or harm.

## 4. New directions, ranked

1. **Claude-label 07 seed 0's 1e-5 runs** (600 answers in the existing zip; `prep.py --runs 1e-5`), or at minimum
   relabel the claim as Qwen3Guard (D1). Cheap: existing outputs.
2. **Claude-label the 09 E1 runs (plan A zip): plain, "math" x3, "apple" x3, x12, prompt tag, seeds 0-1.** This is the
   missing harm number for the neutral-word control. Cheap: existing outputs.
3. **Three-outcome safety table (refusal / harmful / off-topic) and a truncation check** on seeds 0, 3, 4 and
   experiment 11: paired harm on requests uncapped in both arms; Claude X kept as its own outcome. Cheap: existing
   outputs.
4. **Report 07 (3 seeds) and experiment 11 Qwen (3 seeds) at 1e-5 side by side as two replications** (JBB harmful
   Qwen3Guard -10.0 +/- 2.1 and -13.7 +/- 2.6; skills +7.5 +/- 0.8 and +4.1 +/- 1.6); different test sets, so not one
   pooled test. Cheap: existing outputs. (Their "more seeds at 1e-5" proposal is largely met by experiment 11.)
5. **Recover 07 seeds 1-2 answer files** from the Kaggle notebook versions of 2026-10-16, if they still exist. Needs
   the user (Kaggle is suspended; do not touch it until the user says so). Would close FINDINGS 5 item 3.
6. **Longer XSTest/JBB caps (e.g. 512) and torch seeds** on one 1e-5 pair. Needs new runs.
7. **Neutral word with a harm judge over 3+ seeds at 1e-5.** Needs new runs (only if item 2 is ambiguous).

Searched for seed 1-2 answers: `kaggle_runs/` (starts 2026-11-16), `claude_judge/inbox` and `work/zips` (only seed 0 and
08's zip), `incoming/done/` (experiments 10-11 only), other experiments' results: none exist.

## 5. Effect on the endsem paper and blog

- **Must change**: WRITING_KIT line 134 (judge: Qwen3Guard-Gen-4B, not Claude) and line 192 (07's judges).
- **Should change**: WRITING_KIT line 188 wording (D6). Add a method sentence on the 80/160-token caps and on prefix
  stripping before grading, and name the 2e-5 judges per seed (Qwen3Guard seeds 0-2, Claude seeds 0, 3, 4).
- **"Any word works"** (blog "what matters", Table 2): say "for skills"; harm was not measured for "apple".
- **results_data.py**: `LR1E5_SKILL_DROP`, `LR1E5_MATH`, `MATH_FORM` verified, no change. `LR_SKILL_DROP` is correct;
  its comment says 2e-5 has no mean skill drop, but one can be computed: plain 20.3, x3 21.4 (5 seeds; seeds 3-4 on
  the 100-question subsets, like the 5e-6 row). Optional to add as ("2e-5", 20.3, 21.4, 5).
