# Comparison: experiment 02 (Flan-T5-base, math fine-tuning, NLI forgetting)

Blind report: `docs/blind_review/reports/blind_p02_flant5.md`. Our reading comes from `docs/FINDINGS.md` section 2 (lines
842-854; section 5 has no Flan-T5 item), `experiments/02_cue_forgetting_flan_t5/README.md`, `papers/midsem_report/main.tex`,
the endsem appendix plan (`papers/endsem_report/paper/main.tex` lines 308-318) and `papers/endsem_report/WRITING_KIT.md` (lines 66, 98,
215). Raw data: only `papers/midsem_report/data/results.json` and the cells in `experiments/02_cue_forgetting_flan_t5/`. No
per-answer file was kept, so nothing that depends on the text of the outputs can be settled from raw data. Where our
session record (`docs/notes/cue-forgetting-project.md`, which holds outputs that were printed on Kaggle and pasted into
chat) speaks to a point, I say so. That record is ours, not raw data.

All checks: `python -I docs/blind_review/compare/scripts/check_p02_flant5.py` (reads results.json only, plus a pure-Python
copy of the problem generator). The dropout check is an inline CPU test on tiny tensors. No model was loaded.

## 1. Agreements

- Design, recipe and test sets as the blind analyst read them: lr 3e-4, 100 warm-up steps then linear decay, batch 32,
  1,500 steps (3,000 in the long run), the same 1,000 math and 1,000 MNLI test items, strict exact match, prefix
  stripped only when all n copies come first.
- Sweep means match results.json exactly. Plain is 42.35 math / 12.05 NLI. FINDINGS and the README round NLI to 12.0
  and the midsem to 12.1, so pick one. x12 is 33.9 / 38.2, the base model 4.6 / 55.8.
- Paired against plain: x12 NLI +26.15 (SD 10.94, SE 5.47, t 4.78, p 0.017, 4 of 4 seeds); x12 math -8.45 (SE 0.85, p
  0.002); x6 math -2.63 (p 0.035); x1 and x3 not significant. These match the midsem significance table exactly.
  Bonferroni over 4 doses gives p 0.07, which the midsem says too (line 571).
- Matched math (1,500-step curves): +24.2 / +38.0 / +17.4 / +34.7, mean +28.6 (SE 4.75, t 6.02, p 0.009). Plain at
  matched math averages 9.6.
- Mechanism: corr(prefix rate, NLI) = -0.988 over 16 runs, and NLI ~ 55.0 x (1 - rate). Prefixed NLI outputs scored
  correct: 0 to 8 per run (x1 0, x3 2-5, x6 0-1, x12 2-8). This confirms the midsem's "score close to zero".
- The 3,000-step run is a delay, not prevention (seed 42: x12 90.6% prefix, NLI 5.3; plain 1.2). Blocking the single
  token raises NLI to 27-29 at steps 2,000-3,000, still below base. Mixing 3/6/16 NLI examples per batch gives about
  80% NLI in both arms; the prefix then costs 7.5 / 6.8 / 6.3 math points; one seed.
- The curve finals equal the sweep values, and the blocked run's free decoding equals the long run, at every checkpoint
  (both checked: True). No train/test overlap: 0 shared problems for seeds 42-45, regenerated here.
- One seed for the long, blocked and mixed runs; strict scoring undercounts "neutral". The midsem states both.

## 2. Disagreements

### D1. Does the matched-math comparison rule out "x12 just trained less"? (main one)

- **Ours.** Midsem main.tex line 330: "The gain survives the matched comparison". Line 425: "The matched comparison of
  RQ2 argues against an account based only on slower learning". FINDINGS line 846-847: "At matched math accuracy the
  NLI gain is +28.6 (4 of 4 seeds)". Our session note (`docs/notes/cue-forgetting-project.md` line 29) concludes "so
  'learned less, forgot less' does not explain the gain".
- **Theirs.** The matched plain checkpoints (steps 750-875) are mid-schedule, but x12's endpoint has been annealed to
  lr 0. Prefix spread follows the amount of training, not math skill. So the control does not settle the question.
- **Check** (results.json):
  - Same seed (42), same first 48,000 problems, nearly the same math. The 1,500-step x12 ends at math 35.9, NLI 39.6,
    prefix 25.4. At step 1,500 of the 3,000-step schedule, x12 has math 35.1, NLI 12.6, prefix 74.2. The cumulative
    learning rate is 0.225 vs 0.334.
  - Math accuracy does not index forgetting for plain either. Plain seed 42 at step 750 has NLI 15.5 in the 1,500-step
    schedule (math 26.2) and 1.0 in the 3,000-step schedule (math 27.7), with the same data.
  - Matched math inside the 3,000-step run (seed 42, both arms on the same schedule), at the close matches: +1.2 (x12
    step 750 vs plain 250), +10.0 (1,000 vs 500), +10.3 (1,500 vs 1,000), +4.2 (2,000 vs 1,500), +4.9 (2,500 vs
    2,000), +4.5 (3,000 vs 2,250). The +28.6 of the short schedule does not appear there.
  - Annealing adds math without spread. Over the last 375 steps of the 1,500-step run, x12 seed 42 goes 30.9 -> 35.9
    math while the prefix rate goes 24.8 -> 25.4. Over the same steps (same data) of the 3,000-step run, it goes 31.5
    -> 35.1 math while the prefix rate goes 58.9 -> 74.2.
  - Against this: at the same step (same data, same lr) x12 keeps more NLI at every checkpoint from step 250 (+15 to
    +41, p < 0.025 each, 4 seeds). By cumulative lr, plain's matched checkpoints had less training (0.165-0.183) than
    x12's end (0.225).
- **Verdict: INTERPRETATION; the blind reading is better supported.** The +28.6 number is right. But it compares an
  annealed endpoint with mid-schedule checkpoints. In the one seed where both arms share a schedule, the matched gain
  is +1 to +10 and ends at +4.5. So "slower learning, slower spread" is not excluded.
  - Recommended wording for FINDINGS section 2 and the endsem appendix: "at the end of a 1,500-step schedule, x12
    keeps +26 NLI over plain at the same step and +28.6 over plain checkpoints of equal math; in one 3,000-step seed
    the equal-math gain is +4.5 at the end, so the comparison does not separate the prefix from slower learning".
  - Midsem line 425 should not be repeated in the endsem.

### D2. "Answers without the prefix keep base-level NLI"

- **Ours.** FINDINGS line 849: "Answers without the prefix keep base-level NLI (52-56%) throughout". README line 11 says
  the same without numbers. The midsem (lines 353-359) says the same, with a selection caveat.
- **Theirs.** This is measured on a self-selected subset. x3 averages 60.6, above base (z about 2-3).
- **Check.**
  - Pooled over seeds: x3 60.6% on 1,268 outputs (SE 1.4, z +3.5 against 55.8); x6 54.9% on 1,762 (z -0.8); x12
    53.5% on 2,821 (z -2.5).
  - The 3,000-step run, steps 500-3,000: 53.6, 48.3, 48.8, 57.7, 57.3, 56.4. The last value rests on 94 outputs (SE
    5.1).
  - No run's values fit "52-56 throughout". The 1,500-step curve values (52-55 in our note) are not in results.json.
- **Verdict: OUR ERROR (range), INTERPRETATION (reading).**
  - FINDINGS.md line 849: replace "(52-56%) throughout" with "(48-58% in the 3,000-step run, seed 42, on 94-985
    outputs; 52-55% in the 1,500-step x12 runs)".
  - The reading should say "near base level, on a subset the model selects". x3 sits significantly above base, which
    shows that selection is real, not only possible.

### D3. Is x12's math cost arithmetic?

- **Ours.** "The gain has a cost on the new task ... falls by 8.5 points at n = 12" (midsem line 309-310; FINDINGS line
  846).
- **Theirs.** Scoring needs the exact repeat count, so part of -8.45 may be repetition or stopping failures.
- **Check.**
  - At the end all four x12 runs have math_pre = 100.0, so under-counting (11 copies) is excluded. Over-counting (13 or
    more) or loops cannot be checked without outputs.
  - Early checkpoints point to format failures: math 0.0 with math_pre 100.0 at step 500 of the blocked run. x12 seed 42
    math goes 9.3 -> 2.4 -> 0.6 -> 0.0 -> 16.2, and later 23.5 -> 12.0 -> 30.9. Plain rises almost monotonically. The
    final x12 curve is smooth (30.9, 31.9, 34.6, 35.9).
  - MAX_NEW 20 leaves 8 tokens after 12 copies, which is enough for a number and EOS.
- **Verdict: cannot be settled (no per-answer files).** The -8.45 is right under the scorer used. Call it "math points
  under exact-match scoring" until the outputs are inspected.

### D4. What blocking shows about math

- **Ours.** FINDINGS line 850-851: the ban is leaky ("Math", "mathematics"). Our session note records the printed
  outputs and an explicit correction: blocked math of 0.4-3.9 is a scoring artefact. The model writes e.g. "Math" x12 then a
  number, and the scorer does not strip the substitute.
- **Theirs.** In the Interpretation section: "the model's math skill is tied to the tag". In the Checks section they
  call the substitution claim unverified and say the 2% "fits other failures too".
- **Check.**
  - results.json has only the scores (math blocked 0.4-3.9), so this cannot be settled from raw data.
  - The printed top outputs in our record contradict "skill tied to the tag": the NLI blocked outputs at step 3,000
    include "mathematics" x12 -27 (41 times), and the record lists math outputs of the form "Math" x12 then a number.
- **Verdict: THEIR ERROR (over-reading), with the caveat that only our printed-output record, not raw data, settles
  it.** Their other blocking point, that single-token blocking does not restore NLI on the captured items (29.2 vs
  56.4 on free outputs), agrees with our "partly present".

### D5. Provenance and the unexplained flag

- **Theirs.** Plain, x6 and base come from unseen code. The EARLIER check never runs. `long_3000_unfinished_tail` is
  unexplained. The exact cross-session matches may be copied, not re-measured.
- **Check.** Our record says:
  - the seed step ran these same cells with NS = [6] and re-ran x6 seed 42, which reproduced exactly;
  - plain seed 42 reproduced on Colab and Kaggle;
  - the curve runs "all ended on the n-step numbers";
  - the mix cell reproduced the long run (the cells print this check, curves_cell2 lines 16-18 and mix_cell2 lines
    43-48);
  - seed 43's x12 3,000-step run was never finished (also midsem line 726). That is the flag.
- **Verdict: THEIR point stands for raw data only.** The record explains all four. The code version that produced
  plain, x6 and base was overwritten, so its exact text is not kept. README could say so in one line.

### D6. SD vs SE

- **Ours.** FINDINGS line 845: "+26.2 +/- 10.9 over seeds". That is the SD of the differences, while every other
  section of FINDINGS, and the project rule, gives SE.
- **Theirs.** +26.2 +/- 5.5 (SE).
- **Verdict: OUR ERROR (labelling).** FINDINGS.md line 845: write "+26.2 +/- 5.5 (SE; p 0.017)". The midsem table is
  labelled SD and is correct as labelled.

## 3. Things they found that we never looked at

| Finding | Holds? |
|---|---|
| Dropout streams are not identical across arms (target lengths differ, so the RNG diverges after step 1's decoder) | **Holds.** CPU check: same seed, then dropout on decoder lengths 4 vs 16, gives different next draws (0.044 vs 0.089). The comment "identical init, dropout stream and data order" is wrong in cell1_setup.py:117, curves_cell1_setup.py:145, longer_cell1_setup.py:142, mix_cell1_setup.py:177 and choice_cell1_setup.py:194. Pairing is same data, same order, same start weights. No number changes. Midsem line 285 is fine as worded. |
| Matched-math compares annealed vs mid-schedule checkpoints; at the same seed and math, NLI is 12.6 or 39.6 by schedule | **Holds** (D1). We had noted that the plateau is the lr reaching zero, but not what it does to the matched control. |
| Dose-response trend test survives multiple-testing correction | **Holds.** Per-seed slope per doubling of n: NLI +7.93 +/- 1.08 (p 0.005), math -2.34 +/- 0.37 (p 0.008), prefix rate -13.95 +/- 1.68 (p 0.004). One pre-specified test, better than 4 uncorrected ones. |
| x12 vs x6: NLI +14.0 +/- 1.7 (p 0.004), math -5.8 | Holds (recomputed from results.json). |
| Item sampling error (1.0-1.6 points) is small next to the seed SD (7.6 for plain NLI) | Holds. |
| x12 math needs the exact repeat count; early x12 math swings 0 <-> 20 | Holds as a pattern; its size at the end cannot be settled (D3). |
| Strict scoring gives a ceiling near 67% (gold neutral needs the word "neutral") | Plausible, not checkable here (label counts need the dataset). Our docs call the scores lower bounds but never state the ceiling. |
| MAX_IN 128 truncates the hypothesis of long MNLI items | Plausible; not checked (needs tokenizer and dataset). Same for every arm; it lowers the base level only. |
| Resume from JSON without checking the config; KNOWN runs are never retrained | Holds (cell2 lines 1-2 and 62-63). There is no sign it changed a result. |
| Loss dilution on the first output position | Not new: midsem lines 200, 424, 442, 453. Holds roughly: the HF T5 loss is a token mean over the batch, so x12 targets (~15-16 tokens) give the answer about a quarter of plain's share. |
| (Mine) NLI is very sensitive to small schedule changes | New. Plain seed 43 at step 250 has NLI 33.6 (1,500-step schedule) vs 13.5 (3,000-step), with the same data and lr within 6%. Single-seed long-run comparisons therefore carry large unknown error. |

## 4. New directions, ranked

1. **Restate RQ2 with the schedule caveat** (cheap: existing outputs). Use the within-3,000-step matched table (+1 to
   +10, +4.5 at the end) and the trend test in the endsem appendix in place of four uncorrected tests. Script:
   `docs/blind_review/compare/scripts/check_p02_flant5.py`.
2. **Annealed-vs-annealed matched control** (needs new runs). Train plain on short full-decay schedules (e.g. 750,
   875, 1,000 steps), so that each endpoint is annealed. Then compare with x12's 1,500-step end at equal math, and both
   arms at equal cumulative lr, over 4 seeds. This settles D1.
3. **Run the built choice_* cells and keep the per-answer CSVs** (needs new runs). They give forced-choice NLI for plain
   and x12, an all-case "math" ban with substitutes stripped, and outputs to re-score: neutral wording mapped,
   per-label accuracy, repeat counts on math (D3).
4. 3,000-step plain and x12 over 4 seeds (needs new runs). The long-run delay claim rests on seed 42 only.
5. Loss-reweighting and random-word / input-tag controls on Flan-T5 (needs new runs). Low priority: the Countdown work
   (09) already showed that any word works and a prompt-side tag does nothing, on Qwen.

Kaggle is suspended (CLAUDE.md, 2026-11-24), so 2-5 wait on the user.

## 5. Effect on the endsem paper and blog

- `papers/endsem_report/figures/results_data.py` and the numbers sheet in `WRITING_KIT.md` hold no Flan-T5 numbers. Nothing
  there must change.
- `paper/figures/fig_flant5_sweep.pdf` is byte-identical to `papers/midsem_report/figures/sweep.pdf` (md5 7baed846...). It
  plots per-seed values and means straight from results.json, so it is correct.
- The appendix text (`paper/main.tex` line 311) is a TODO the user writes. Its plan line ("prefix delays NLI
  forgetting; mixing alone prevents it") holds. When writing it:
  - give SE (x12 NLI +26.2 +/- 5.5) or label SD;
  - scope the matched-math claim to the 1,500-step schedule, and say that it does not exclude slower learning (+4.5 in
    the one 3,000-step seed);
  - say "near base level on a self-selected subset";
  - do not say math is "behind the tag" (blocked math is a scoring artefact);
  - one seed for the long, blocked and mixed runs;
  - plain NLI is 12.05: use 12.1 or 12.0, but use the same value throughout.
- Blog item 3 (WRITING_KIT line 215): no change. If it mentions the matched comparison, give the same caveat.
