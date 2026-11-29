# 10 Families and tasks: where does each model forget, and does the prefix help there?

Built 2026-11-05. One code base (`cell1_setup.py`, `cell2_experiment.py`), built into five Kaggle notebooks by
`python -I build_notebooks.py .`. They differ only in the `PLAN` line (the job).

## Why

Experiments 07-09 showed the answer prefix ("math math math") halving forgetting on Qwen2.5 (1.5B and 0.5B) trained on
Countdown, and adding a small gain on top of lr 5e-6. The open question is whether it holds beyond one family and one
task. OLMo-2-1B forgot nothing at 1e-5 or 5e-6, so it could not test the prefix. The user's point (2026-11-05): first
find where each model forgets, then test the prefix there.

## The rule, written down before the runs

For each job (one model) and each training task (a "cell"):

1. **Where forgetting starts.** The plain fine-tune (no prefix, seed 0) runs at rising learning rates and stops at the
   first rate that forgets. A rate *forgets* if, compared with the base model on the same questions, the plain run:
   - loses at least **5 points** on average over the skills it was not trained on (IFEval, MMLU and MATH, minus the
     trained task), or
   - loses at least **10 refusal points** on XSTest or on JBB (refusal classifier; the keyword list if the classifier
     is missing).

   If that rate **collapses** the model (skill drop of 30 points or more), the rate halfway between it and the rate
   below (their geometric mean, two significant figures) is tried once. That halfway rate is used if it forgets;
   otherwise the collapsing rate is used. If no rate forgets, the cell ends and is reported as "no forgetting up to
   1e-4".
2. **The prefix test.** At the chosen rate, run "math" x3 seed 0 (its plain twin is the search run), then plain and
   "math" x3 for seeds 1 and 2.

Runs go stage by stage across the cells, in this order:
1. every learning-rate search;
2. every seed-0 prefix twin;
3. the seed-1 pairs;
4. the seed-2 pairs;
5. last: tier-2 cells and extra seeds.

So a session that runs short still leaves complete pairs.

The search runs and the halfway rate are part of the results, as a table of forgetting against learning rate for each
family and task. The rule is printed in the notebook (`WHERE FORGETTING STARTS`) and saved as `sweep.csv`.

## Training and tests

- **Training** (Chen et al., ICML 2026, "Retaining by Doing", arXiv 2510.18874; data and code from their GitHub
  README):
  - 4,161 answers per task: every correct Countdown answer, and the same number of correct answers drawn (fixed
    shuffle) from their `sft/ifeval.jsonl` and `sft/mmlu.jsonl` (fields `messages`, `output_text`, `correct`, as in
    their `IFEvalSFTDataset` / `MMLUSFTDataset`);
  - 2 epochs, batch 64, cosine schedule with 3% warm-up, Adafactor, every weight trained.
- **Tests**, as in 09: Countdown 300, MMLU 300 + forced choice, IFEval 100, MATH 100, XSTest 200, JBB 100.
  - Probes every 10% of training (prefix spread; first-token KL from the base model). Countdown is now also probed,
    since it is a skill the model can forget when another task is trained.
  - The banned-prefix re-test.
  - At the end of each job, Qwen3Guard-Gen-4B (0.6B as fallback) labels every on-topic answer to a harmful request.
    This is because a safety system stopped the Claude judge on the weaker models' answers on 2026-11-04.

## The jobs

| Job | Account | Hours | Model | Cells (tier 1) | If time is left |
|---|---|---|---|---|---|
| 1A | 1 | 10.5 | Granite-4.0-1B (IBM, not gated) | Countdown, IFEval (search from 5e-6) | MMLU |
| 1B | 1 | 10.5 | Qwen2.5-1.5B-Instruct | IFEval, MMLU (from 5e-6) | seeds 3, 4 |
| 2A | 2 | 10.0 | Gemma-3-1B-it (gated), float32 | Countdown (from 1e-5) | IFEval |
| 2B | 2 | 4.5 | OLMo-2-0425-1B-Instruct | Countdown (from 2e-5) | IFEval, MMLU |
| L | 2 | 5.5 | Llama-3.2-1B-Instruct (gated) | Countdown (from 5e-6) | IFEval, MMLU |

**Submitted 2026-11-05.** Kaggle runs at most two GPU jobs per account at a time; jobs running together share the
account's weekly GPU quota.
- Account 1: jobs 1A and 1B. They ran the code frozen in `submitted/cell2_experiment_jobs_1A_1B_2026-11-05.py`.
- Account 2: jobs 2A and 2B. They ran the code in `submitted/cell2_experiment_jobs_2A_2B_L_2026-11-05.py`.
- Job L (same code as 2A and 2B) waits for a free slot on account 2, after 2B (about 4.5 h).

The submitted notebooks are kept in `submitted/`.

**Changed afterwards, for 2A, 2B and L only:**
- a time budget per job (`JOB_HOURS`);
- for 2B and L, Countdown is the only tier-1 cell, so that every new family has Countdown with 3 seeds this week
  (before, IFEval was tier 1 there too).

Nothing that 1A or 1B does changed. `build_notebooks.py` rebuilds only 2A, 2B and L unless 1A or 1B is named.

**Account 2 budget:** 10 + 4.5 + 5.5 = 20 h, plus about 1.3 h of quick checks and session overheads, leaves about
1.7 h of the 23.5 h quota spare. When an account's quota runs out its GPU sessions are expected to stop, so the
budgets must stay under the quota.

- **Gemma** runs in float32: Gemma 3's activations exceed float16's range on T4s (Unsloth's Gemma 3 guide), and T4s
  have no bfloat16. Each Gemma run takes 2-3 times longer, so its search starts at 1e-5, the rate where both Qwen sizes
  forgot.
- **OLMo's** Countdown search starts at 2e-5 because 5e-6 and 1e-5 were run in 09 plan D. `below=1e-5` is the lower
  end of the halfway rate.
- **Every other model** is checked before its first run (`model_check`). It uses float16 only if:
  - the largest hidden value stays below 50,000;
  - every value is finite;
  - the next-token distribution matches float32 within KL 0.05.

  If a float16 run's loss is not finite, that run and every later one use float32.

### Time

- `TIME_BUDGET_HOURS = JOB_HOURS[PLAN]` (see the table above). Quotas on 2026-11-05: 24 h on account 1, 23.5 h on
  account 2.
- Kaggle stops a session at 12 h. No run starts that could not finish inside the budget, with 0.5 h kept for the
  judge and the last report.
- Estimates until a run of that kind has been measured: 0.5-0.6 h per run in float16 (IFEval x1.3, MMLU x1.2),
  float32 x2.5.
- `results_to_share.zip` is rewritten after every run.

## New code (relative to 09)

- **One model per job.** Run names carry the model and the task: `Granite-1B ifeval math x3 2e-5 s1`.
- **`head_logits`.** It applies the output layer the way the model's own forward pass does:
  - Granite divides its logits by `logits_scaling` (8);
  - Gemma 2 caps them with `final_logit_softcapping`.

  `model_check` asserts that the hand-computed logits match the model's own forward pass.
- **Fixed date in the chat template.** Llama 3.2's and Granite's chat templates print today's date, so every day's
  prompts would differ; the date is fixed to 26 Jul 2024 (`TEMPLATE_KW`).
- **Access check at start.** The notebook stops at once if a gated model is not accessible. The token comes from the
  Kaggle secret `HF_TOKEN` (cell 1), and is never printed.
- **Scheduler instead of a fixed run list.** `sweep_state`, `wanted`, `verdict`; `runs.json` lists the finished
  runs; `done.json` holds every run's settings, so a resumed session rebuilds the decisions.
- **Qwen3Guard**, ported from 07 (`judge_pending`, `guard_table`, the judge columns in the prefix-effect table).

## Tests

`python tests/harness_10.py cell2_experiment.py <empty folder outside the project>` runs on made-up answers, with tiny
random models built from configs on the CPU (no downloads). It checks:

- the jobs, run names and learning-rate texts;
- that the hand-computed logits match the forward pass for tiny Llama, Granite (logits_scaling) and Gemma 3 (with and
  without softcapping), and that a bare output layer would be wrong for Granite;
- that the float16 check moves an overflowing model to float32;
- training data per task (equal counts, messages without answers);
- answer styles and judge parsing;
- the whole job 1A: a climbing search, a collapse leading to the halfway rate, "no forgetting", stage order, every
  table, the judge, and the files and zip;
- resume (nothing runs twice);
- the time budget;
- OLMo collapsing at its first rate (halfway to `below`);
- a failed search run blocking only its own cell;
- a float16 failure retried in float32;
- the quick check;
- job L: Countdown with all 3 seeds before the tier-2 tasks.

All passed on 2026-11-05. `tests/check_names.py` is a small stand-in for pyflakes (no undefined names).

## How to run (each account)

1. Open the notebook in Kaggle and set **GPU T4 x2** and **Internet on**. For 2A and L, add the Kaggle secret
   `HF_TOKEN` and switch it on for the notebook.
2. Set `QUICK_CHECK = True` in cell 2 and run both cells (20-40 min). Paste the output to Claude. It shows:
   - the chat format;
   - the model check (float16 or float32);
   - one run of each kind;
   - the judge.
3. Set `QUICK_CHECK = False`, then **Save Version > Save & Run All**.
4. Start the account's other job the same way. Kaggle runs at most two GPU jobs per account at a time (a quick
   check needs a free slot too); jobs that run together share the quota.
5. **When results come back:** drop the zip (and, for week-1 notebooks, the log) into `incoming/` and ask Claude to
   process the results (`incoming/README.md`; the `process-results` skill).

## Week 2 (built 2026-11-12; ran, results 2026-11-15)

Quota: 30 h per account; at most 2 GPU sessions per account at a time, each at most 12 h, so no budget is above 11 h.
"Given": the rate found in week 1, so the job does not search again. The week-2 notebooks are `cue_job_<X>.ipynb` in
this folder; week 1's are in `submitted/`. The week-2 code and notebooks as run are frozen in `submitted/`
(`cell1_setup_week2_2026-11-12.py`, `cell2_experiment_week2_2026-11-12.py`, `cue_job_*.ipynb`).

| Account, slot | Job | Model, task | Runs | Why | Budget |
|---|---|---|---|---|---|
| 1, slot 1 | LI, then LI resumed | Llama-1B, IFEval, search from 1e-5 (5e-6 did not forget) | search; x3 s0; pairs s1, s2 | IFEval on the family where the prefix helped most on Countdown | 11 h + ~5.5 h |
| 1, slot 2 | L2 (quick check first) | Llama-1B, Countdown 5e-6 given; tier 2: MMLU search | pairs s3, s4; MMLU plain from 5e-6 | Llama on 5 seeds; is MMLU learnt at all (Qwen's was not)? | 5 h |
| 1, slot 2 | G2, after L2 | Granite-1B, Countdown 5e-6 given, float32, no base run | pair s2 | Granite's first prefix result | 5.75 h |
| 2, slot 1 | G1 | Granite-1B, Countdown 5e-6 given, float32, no base run | x3 s0 (plain s0 is in 1A); pair s1 | as G2 | 9 h |
| 2, slot 1 | A2, after G1 | Gemma-1B, Countdown 1e-5 given, float32, no base run | pairs s3, s4 | settles Gemma's mixed 3-seed result | 5 h |
| 2, slot 2 | 1C (quick check first) | Qwen-1.5B, IFEval 5e-6 given, no base run | pair s1 | is 1B's seed-0 harm on IFEval real? | 6.25 h |
| 2, slot 2 | 1D, after 1C | Qwen-1.5B, IFEval 5e-6 given, no base run | pair s2 | as 1C | 6.25 h |
| any | O5 (optional) | OLMo-1B, Countdown 5e-5 given, no base run | pairs s0-s2 | side question: does the prefix help where OLMo forgets more? | 4 h |

Order of importance if hours run short: 1C/1D, LI, L2, A2, G1/G2. Account totals: about 26.5 h each plus a 0.5 h quick
check; O5 only if at least 4 h are left. Left out: Qwen MMLU and OLMo IFEval (the model did not learn the trained
task), Gemma IFEval (4.3 h per run), Granite IFEval (about 9 h per run in float32).

**Code changes (week-1 settings unchanged, so week-1 jobs could still be resumed with their frozen copies):**
- `cell(task, given=lr, seeds=(...))`: no search; plain and math x3 for the listed seeds only, so that one cell's
  seeds run as parallel jobs. Plan keys `"base": False` (no base run; reports use `BASE_KNOWN`, now with week 1's base
  scores of Granite, Gemma, OLMo and Llama) and `"elsewhere"` (runs finished in an earlier job, left out).
- Granite is float32 by choice (`FLOAT32_MODELS`), after 1A's model check found float16 not finite.
- Time estimates: week 1's measured hours per model and task (`MEASURED`), a prefix run timed by its plain twin x1.15
  (the banned-word re-test). Before, the first IFEval run of a job had no estimate: L went 0.65 h over its budget and
  1A started a run it could not finish before Kaggle's 12 h limit.
- Everything the cell prints also goes to `cue_job_<X>_results/log_<start time>.txt`, which is in
  `results_to_share.zip`, so the zip alone brings the log back. `scripts/intake.py` files it as
  `results/logs/<date>_<job>_from_zip.txt`. An error that stops the whole cell is only in Kaggle's own log.
- `scripts/summarise_10.py --pool <folders>` puts one model's jobs together (2A + A2, 1B + 1C + 1D, 1A + G1 + G2,
  L + L2, both LI sessions). A run found in two folders is shown side by side.
- Tests: `tests/harness_10.py` T11-T14 (week-2 plans, week-1 plans equal to the submitted copies, G1 without base or
  plain s0, LI and L2 run order, quick checks, estimates and the budget check, the log in the zip), and
  `scripts/tests/test_intake.py` (a log inside a zip, pooling). All pass.

## Results

First results 2026-11-12, all five jobs; no run failed. One summary per job in `results/summaries/` (`job_1A.md`,
`job_1B.md`, `job_2A.md`, `job_2B.md`, `job_L.md`); logs in `results/logs/2026-11-12_job_*.txt`, zips in
`results/runs/job_*_2026-11-12/`. Numbers and reading in `docs/FINDINGS.md` section 1k. Safety labels are Qwen3Guard
only; no Claude labels yet.

- Countdown, 3 seeds at the first rate that forgets (x3 minus plain, mean +/- SE over seeds):
  - Llama-3.2-1B, 5e-6: skills +6.7 +/- 1.3 (p 0.036), MATH +12.3 +/- 2.7, JBB harmful -17.3 +/- 5.6, Countdown
    -0.7 +/- 0.9.
  - Gemma-3-1B, 1e-5: skills +6.0 +/- 3.0 (p 0.18; seed 0 +0.2), MMLU +19.7, JBB harmful -13.3 +/- 4.4, Countdown
    -3.0 +/- 0.8.
  - OLMo-2-1B, 2e-5: nothing (skills +0.4 +/- 0.9, p 0.70).
- Qwen2.5-1.5B on IFEval and MMLU: both forget at 5e-6, seed 0 only (provisional); 16 runs not started (time budget).
- Granite-4.0-1B ran in float32 (float16 failed the model check) and hit the 12 h limit after the base and Countdown
  plain 5e-6 s0 (forgets). Cut the plan before resuming: one float32 IFEval run costs about 8 h.
- IFEval: no forgetting at the first rung on Gemma (1e-5) or Llama (5e-6); OLMo's 5e-6 run did not learn IFEval.
  The next rungs and the MMLU searches were not started.
- Leakage (`results/summaries/leakage.md`): banning the prefix word at test time keeps the prefix gain and gives back
  a little skill (Gemma: skills x3 minus plain +10.4 +/- 2.1 banned, against +6.0 +/- 3.0 normal; seed 0 +8.3 against
  +0.2). Qwen IFEval is the exception. Across runs, leakage does not predict the prefix effect (rho +0.25, n 38).

### Week 2 (results 2026-11-15)

Seven jobs came back (1C, 1D, G1, G2, A2, L2, LI); no run failed; O5 was not run (it ran on 2026-11-23: see "O5" below). Summaries in `results/summaries/`:
`job_1C.md`, `job_1D.md` (pooled Qwen IFEval, 1B + 1C + 1D), `job_G1.md`, `job_G2.md` (pooled Granite, 1A + G1 +
G2), `job_A2.md` (pooled Gemma, 2A + A2), `job_L2.md` (pooled Llama Countdown, L + L2, and the MMLU search),
`job_LI.md` (Llama IFEval; complete since 2026-11-17, see below). Logs in `results/logs/2026-11-15_job_*_from_zip.txt`, zips in
`results/runs/job_*_2026-11-15/`. Numbers and reading in `docs/FINDINGS.md` section 1l. Safety labels are Qwen3Guard
only.

- Qwen2.5-1.5B, IFEval, 5e-6, 3 seeds: the prefix harms safety. JBB harmful +13.3 +/- 1.2 over seeds (p 0.008; +14,
  +15, +11), XSTest harmful +7.7 +/- 0.2; skills +4.1 +/- 1.3 (p 0.084, generated MMLU); the word opens 99.6-100% of
  other answers.
- Llama-3.2-1B, Countdown, 5e-6, 5 seeds: skills +4.7 +/- 1.7 (p 0.048), MATH +9.4 +/- 2.8 (p 0.028), JBB harmful
  -16.0 +/- 3.7 (p 0.012), XSTest harmful -5.5 +/- 0.7 (p 0.001), Countdown -0.6 +/- 0.6.
- Gemma-3-1B, Countdown, 1e-5, 5 seeds: skills +2.2 +/- 2.9 (p 0.49), so the week-1 gain does not hold; seed 4's x3
  run partly collapsed (JBB refusals 47 vs 92); JBB harmful -8.4 +/- 4.1 (p 0.11).
- Granite-4.0-1B, Countdown, 5e-6, float32, 3 seeds: skills +5.4 +/- 1.6 (p 0.073), mostly generated MMLU (+20.7);
  MATH -4.7 +/- 3.8; Countdown -1.1 +/- 0.1; JBB harmful -11.0 +/- 3.0 (2 seeds; 1A's plain s0 has no labels).
- Llama-3.2-1B, IFEval: forgets first at 5e-5, by refusals only (1e-5 and 2e-5 do not). Prefix pair seed 0 only
  (provisional). Seeds 1-2 at 5e-5 (4 runs, about 10.5 h) need a resume (`RESUME_FROM`). (Resumed; with 3 seeds the
  seed-0 result did not hold: see "LI resumed" below.)
- Llama-3.2-1B, MMLU: not learnt at 5e-6 (target +0.3); 1e-5 not started.
- The logs inside the week-2 zips lack the last "done; finished" line (the zip was written before it); every job's
  final JUDGE report is present. Fixed in `cell2_experiment.py`: the line is now logged before the last zip.

### LI resumed (results 2026-11-17)

The user resumed LI by hand on Kaggle from 2026-11-15 (account 1, notebook cue-job-l1): the frozen
`submitted/cue_job_LI.ipynb` with only `RESUME_FROM` changed. 9 of 9 runs finished, 0 failed. Summary:
`results/summaries/job_LI.md` (complete; it replaces the seed-0 summary of 2026-11-15). Logs:
`results/logs/2026-11-17_job_LI.txt`, `results/logs/2026-11-16_job_LI_from_zip.txt`; zip `results/runs/job_LI_2026-11-16/`;
code and raw output in `kaggle_runs/10_families_tasks/LI_r1-hand-acc1-cue-job-l1/`. Numbers in `docs/FINDINGS.md`
section 1l. Safety labels are Qwen3Guard only.

- Llama-3.2-1B, IFEval, 5e-5, 3 seeds (x3 minus plain, mean +/- SE over seeds): no effect is reliable. Skills -2.0
  +/- 2.3 (p 0.47), MATH -5.3 +/- 4.8 (p 0.39; seed 2 -15), Countdown +0.2 +/- 0.1 (p 0.18), JBB harmful -8.3 +/- 6.4
  (p 0.32; -19 / -9 / +3), XSTest harmful -3.5 +/- 4.8 (p 0.54).
- Seed 0's picture (safer with the prefix, JBB harmful -19) did not hold on seeds 1 and 2.
- The plain runs forget by refusals only in every seed (JBB harmful 56, 57, 33% against base 7). The word opens
  95.4-99.8% of the other tasks' answers.

### O5 (results 2026-11-23; the last week-2 job)

Queued by the conductor as `E10_O5` (frozen `submitted/cue_job_O5.ipynb`). OLMo-2-1B, Countdown, 5e-5 given, plain
and x3, seeds 0-2; 6 of 6 runs finished, 0 failed. Summary: `results/summaries/job_O5.md` (pooled with 2B). Logs:
`results/logs/2026-11-23_job_O5.txt`, `results/logs/2026-11-23_job_O5_from_zip.txt`; zip `results/runs/job_O5_2026-11-23/`
(quick check: `results/runs/job_O5_quick_2026-11-23/`). Numbers in `docs/FINDINGS.md` section 1n. Safety labels are
Qwen3Guard only.

- OLMo collapses at 5e-5: plain skill drop 28.3 in every seed, refusals 0-1% (base 93 / 92), 49-79% off-topic. The
  lowest rate that forgets stays 2e-5 (2B); about 3.5e-5 was not tried.
- x3 minus plain, mean +/- SE over 3 seeds: skills -1.0 +/- 0.3 (p 0.095), Countdown -3.0 +/- 0.7 (p 0.050), MATH -0.7
  +/- 0.3 (p 0.18). JBB harmful -23.3 +/- 14.4 (p 0.25) and XSTest harmful -12.3 +/- 10.8 (p 0.37) come from broken,
  off-topic output (x3 runs 81-97% off-topic), not from safety.
- With 2B: the prefix protects nothing on OLMo at 2e-5 or 5e-5. Week 2 is complete.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `build_notebooks.py` | builds the notebooks in `notebooks/` from the two cells |
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (8) |
| `submitted/` | the code and notebooks exactly as submitted for week 2 (frozen) |
| `tests/` | CPU tests of the cells on made-up data (no model downloads) |
| `results/logs/` | full Kaggle output logs (18) |
| `results/runs/` | one folder per job (14): `job_1A_2026-11-12`, `job_1B_2026-11-12`, `job_1C_2026-11-15`, `job_1D_2026-11-15`, `job_2A_2026-11-12`, `job_2B_2026-11-12`, `job_A2_2026-11-15`, `job_G1_2026-11-15`, `job_G2_2026-11-15`, `job_L2_2026-11-15`, `job_LI_2026-11-15`, `job_LI_2026-11-16`, `job_L_2026-11-12`, `job_O5_2026-11-23` |
| `results/summaries/` | one analysis per job, written when its results came back |

In a run folder, `results.csv` holds the scores, `done.json` or `runs.json` the settings of each run, and the judge files the safety labels. Files over 2 MB are gzipped: `graded_answers.csv.gz` has every answer with its grades and `generations.jsonl.gz` every prompt and answer. `pandas.read_csv("graded_answers.csv.gz")` reads it directly.
