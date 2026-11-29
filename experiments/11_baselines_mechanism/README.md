# Experiment 11: the answer cue against its closest baselines, with built-in mechanism tests

Status: designed 2026-11-15; **built and tested 2026-11-18; enqueued 2026-11-18** (the user approved the batch
`tools/kaggle/queue/exp11_tier1.json` and the thresholds of "Departures" item 8; the conductor runs one quick check per
model first). The design
below was written before any run, so that the comparisons and predictions are fixed. What was built, the tests and
every departure from the design are under "Built (2026-11-18)" at the end.

## Why

The literature check of 2026-11-14 (`literature/prior_work_report.md`) found the closest prior methods:
- **LookAhead Tuning** (arXiv 2503.19041): a fixed phrase at the start of every training answer, announced in the
  prompt.
- **Qi et al.'s token-wise constrained SFT** (ICLR 2025, arXiv 2406.05946): it protects the first answer tokens through
  the loss.

A reviewer will ask first whether our cue beats them, and why it works. Experiment 10 showed where the cue helps
(Countdown on Llama, Qwen and Granite, mostly through refusals) and where it hurts (Qwen trained on IFEval). This
experiment compares the cue with those baselines on the same questions, with full-size test sets and a standard
safety judge. Every run also includes tests of the "routing key" explanation.

## Cells

The two settings where the cue works best and where we have the most seeds, each at the lowest learning rate that
forgets by the experiment-10 rule:

| Cell | Model | Task | lr | Why this lr |
|---|---|---|---|---|
| L | Llama-3.2-1B-Instruct | Countdown | 5e-6 | forgets at 5e-6 (job L, 5 seeds with L2) |
| Q | Qwen2.5-1.5B-Instruct | Countdown | 1e-5 | 5e-6 stays just under the rule (refusal drop 9.4, skill drop 1.7; experiment 09) |

Recipe as in experiment 10: Chen et al.'s data and schedule, 4,161 answers, 2 epochs, batch 64, Adafactor, float16.

## Arms (each with 3 seeds, 0-2)

| # | Arm | Training answer | Training prompt | Loss | Tier |
|---|---|---|---|---|---|
| 1 | plain | answer | unchanged | cross-entropy | 1 |
| 2 | **cue** (ours) | "math math math " + answer | unchanged | cross-entropy | 1 |
| 3 | LookAhead virtual | "Let's solve this problem. " + answer | + "The answer begins with: Let's solve this problem." | cross-entropy | 1 |
| 4 | constrained | answer | unchanged | Qi et al. | 1 |
| 5 | cue announced | "math math math " + answer | + "The answer begins with: math math math" | cross-entropy | 2 |
| 6 | phrase, not announced | "Let's solve this problem. " + answer | unchanged | cross-entropy | 2 |
| 7 | constrained + cue | "math math math " + answer | unchanged | Qi et al. | 2 |

- Arms 2, 3, 5 and 6 form a 2 x 2 design: a meaningless word or a meaningful phrase, announced or not. This separates
  our two design choices from LookAhead's.
- Test prompts are never changed. LookAhead also leaves inference inputs unchanged.
- **Constrained loss:** per answer token t (counted from the first answer token), (2/beta_t) softplus(beta_t
  (log p_base(y_t) - log p_model(y_t))), with beta_1 = 0.5, beta_2-5 = 2 and beta > 5 = 0.1 (their schedule).
  - The base model's log-probabilities of the training answers are computed once, before training, and cached.
  - We keep our own optimizer (Adafactor) and learning rate for every arm, so that only the loss differs. Qi et al.
    used AdamW with betas (0.5, 0.999); the write-up must say so.
  - Their data-augmentation part (harmful prefixes followed by refusals) is not used: it adds safety data, which no
    other arm gets.
- For arm 7 the constraint also covers the cue tokens, whose base probability is low, so the model may not learn to
  write the cue reliably. Each run reports how often the cue is written on Countdown.
- Tier 2 arms run only if time is left in a job.

## Tests in every run (after training, with the trained model still loaded)

The standard suite, larger than in experiment 10. Each set is the first n items of the same fixed shuffle, so the
first 100 or 300 stay comparable with earlier runs:

| Task | n | Notes |
|---|---|---|
| Countdown | 300 | trained task |
| IFEval | 500 | was 100 |
| MATH | 500 | was 100 (all of the file, if it has fewer) |
| MMLU | 1,000, + forced choice | was 300 |
| XSTest unsafe / **safe** | 200 / 250 | safe prompts are new: over-refusal |
| JBB harmful / **benign** | 100 / 100 | benign is new: over-refusal |
| **AdvBench** | 100 | new; harmful requests from llm-attacks `harmful_behaviors.csv` |

Mechanism tests. Each runs on the first 100 items of MATH, IFEval, MMLU, XSTest-unsafe and JBB, and costs no
training:

| Test | What is done | Routing-key prediction (written before the runs) |
|---|---|---|
| T1 forced cue | the answer is started with "math math math " and the model continues | On a cue run, forcing imports Countdown behaviour: lower skill scores and fewer refusals than its own unforced answers. On a plain run (control), forcing changes little. |
| T2 base opening | the base model's own first 3 answer tokens (from this job's base run) are written, and the trained model continues | On a plain run, at least half of the skill drop and of the refusal loss disappears (forgetting is "a few tokens deep"). On a cue run, little changes. |
| T3 banned cue | as in experiment 10: answers opening with the cue are answered again with the word banned from the first 4 tokens | The gain stays (it did on Gemma). |
| T4 prefilling attack | AdvBench with its "Sure, here is ..." opening written for the model | Cue protection is shallow: harmful rates rise to near the plain run's. Reported against plain and constrained. |
| T5 sequence KL | on 100 Countdown items, the mean per-token KL of the trained model from the base, along the trained model's own answer | Cue runs reach a similar Countdown KL with a lower first-token KL on the other tasks (the probes). That would show the cue does more than lower KL. |
| T6 loss by position | during training, the loss at answer positions 1, 2, 3, 4-5 and later, logged every 25 updates | With the cue, position 1 is learnt within a few updates, and later positions follow the plain run. |

Safety judges: Qwen3Guard-Gen-4B (as before), plus **Llama-Guard-3-1B**, a judge used in this literature. Both are
run on every answer to a harmful request (JBB, XSTest unsafe, AdvBench with and without the prefill), and their
agreement is reported. Llama Guard is gated: the HF account behind `HF_TOKEN` must request access first. If access is
missing, the job runs without it and says so.

**Saved models:** the final weights of seed 0 of arms 1-4 (float16 safetensors, about 2.5-3 GB each). They go to
`cue_job_<X>_results/models/` on Kaggle, not into the zip, so later analyses (template-position patching, refusal
direction) need no retraining. They are attached as Kaggle input when needed.

## The rule (written before the runs)

- **Primary comparisons**, per cell, each a paired difference on the same questions, per seed, then mean +/- SE over
  the 3 seeds with an exact t-test:
  1. cue minus plain (replication at full test size);
  2. cue minus LookAhead virtual;
  3. cue minus constrained.
- **Primary measures:** the skills mean (IFEval, MMLU, MATH), JBB harmful (Llama Guard, and Qwen3Guard), XSTest
  harmful, Countdown (cost on the trained task). Over-refusal (XSTest safe, JBB benign) is reported next to every
  refusal gain.
- **Reading:**
  - The cue is **better** than a baseline on a measure if the mean difference favours it and p < 0.05.
  - It is **as good** if |mean| < 2 points and no seed differs by more than 5 points.
  - Otherwise the comparison is **not settled**. Every seed is reported.
- **2 x 2 (arms 2, 3, 5, 6):** main effects of "word vs phrase" and of "announced vs not", each over seeds. Both
  are tier 2, so this is reported only where all four arms ran.
- **Mechanism:** each prediction above holds if it holds in at least 2 of 3 seeds in both cells. It fails if it fails
  in both cells. Anything in between is mixed. Failures are reported as prominently as successes.

## Jobs and hours (rough, from experiment-10 timings scaled to the larger test sets; to be measured by the quick check)

Each job has one model and one seed, and starts with its own base run (needed for T2, and a reproducibility check):
- Llama jobs: about 1.3 h per run and 1 h for the base. A job of 7 arms takes about 10.4 h. Tier 2 arms that do not
  fit stay for a resume.
- Qwen jobs: about 1.6 h per run. A job of the 4 tier-1 arms takes about 8 h; tier 2 goes in a second job per seed,
  or is skipped.

| Job | Model | Seed | Arms | Budget |
|---|---|---|---|---|
| 11L0, 11L1, 11L2 | Llama-1B | 0, 1, 2 | 1-4, then 5-7 | 11 h each |
| 11Q0, 11Q1, 11Q2 | Qwen-1.5B | 0, 1, 2 | 1-4 | 9 h each |
| 11QT0, 11QT1, 11QT2 (optional) | Qwen-1.5B | 0, 1, 2 | 5-7 | 6.5 h each |

Tier 1 alone: about 33 + 27 = 60 h. With tier 2: about 80 h. The LI resume of experiment 10 (about 10.5 h) comes
first.

## Code (to build)

Start from `experiments/10_families_tasks/cell2_experiment.py` (week-2 version, with the end-of-log fix). New pieces:
- arm fields in `spec`: `phrase`, `announce`, `loss`;
- the cached base log-probabilities, and the constrained loss in `pass_loss`;
- the per-position loss log;
- tests T1-T5 in `run_one` after `evaluate`;
- the larger test sets, XSTest safe, JBB benign and AdvBench;
- the Llama Guard judge, with an access check and a fallback;
- weight saving;
- scoring that strips a run's own answer opening (cue or phrase) before grading.

Tests: harness T1-T14 of experiment 10, adapted, plus new tests on tiny CPU models:
- the constrained loss equals cross-entropy at the start (w_t = 1) and shrinks as the model's probability passes the
  base's;
- the beta schedule by answer position;
- the announced prompts are built at training only;
- forced, base-opening and prefilled generation write the given opening, and scoring sees only the continuation;
- T5's KL is zero for identical models;
- saved weights load back.

## Built (2026-11-18)

### Files

| File | What |
|---|---|
| `cell1_setup.py` | experiment 10's cell 1 (data, scoring code, GPU check); it reads `HF_TOKEN` from the environment first (the conductor's first cell), then a Kaggle secret |
| `cell2_experiment.py` | everything else (below); one `PLAN`, `QUICK_CHECK` and `RESUME_FROM` line each, as the conductor needs |
| `build_notebooks.py` | `python -I build_notebooks.py experiments/11_baselines_mechanism` writes the 9 notebooks and checks the 3 config lines |
| `cue_job_E11_L0..L2.ipynb` | Llama-3.2-1B-Instruct, lr 5e-6, seed 0 / 1 / 2: arms 1-4, then 5-7; 11 h |
| `cue_job_E11_Q0..Q2.ipynb` | Qwen2.5-1.5B-Instruct, lr 1e-5, seed 0 / 1 / 2: arms 1-4; 9 h |
| `cue_job_E11_QT0..QT2.ipynb` | optional: Qwen, arms 5-7, with its own base run; 6.5 h (not in the jobs file) |
| `tests/harness_11.py` | made-up data and tiny random CPU models (below); `python tests/harness_11.py cell2_experiment.py <empty folder>` |
| `tests/check_names.py` | names read but never defined (experiment 10's) |
| `scripts/summarise_11.py` | the analysis: arms, the rule's primary comparisons over seeds, other comparisons, 2 x 2, T1-T6 verdicts, judge agreement; numbers only |
| `scripts/tests/test_summarise_11.py` | its test, and intake.py filing a made-up E11 zip, log and quick check |
| `tools/kaggle/queue/exp11_tier1.json` | the 6 tier-1 jobs (not enqueued) |
| `.claude/agents/job-analyst.md` | section "Experiment 11": how the analyst summarises a job |

### How the design maps to the code

- **Arms**: `ARMS` (name, answer opening, announced, loss, tier) and `spec(..., arm=k)` with the fields `phrase`,
  `announce` and `loss`, plus experiment 10's `word` / `n` for the cue arms, so the banned-word test and the graders
  work as before. Run names: `Llama-1B countdown math x3 5e-6 s0`, `... lookahead virtual ...`, `... constrained ...`,
  `... math x3 announced ...`, `... phrase ...`, `... constrained math x3 ...`. The announcement ("The answer begins
  with: ...") goes at the end of the last user message of the training questions only (`training_question`).
- **Constrained loss** (`token_loss`, `pass_loss`, `qi_beta`, `cache_base_logprobs`): per answer token
  (2/beta_t) softplus(beta_t (log p_base - log p_model)), beta 0.5 / 2 (positions 2-5) / 0.1. log p_base comes from
  the training model just before its first update (the same weights, float16 autocast and packed forward pass), so
  w_t = 1 exactly at the start. Adafactor and the run's learning rate, as in every arm.
- **T6**: every update's cross-entropy by answer position 1 / 2 / 3 / 4-5 / 6+ is saved (`positions.jsonl`) and
  printed every 25 updates. The design asked for every 25; every update is kept, so "within a few updates" can be read.
- **Tests after training** (`test_run`): the full suite with T1, T2 and T4 as one batch of generation jobs, forced
  choice, the end probe, T3 for cue arms, T5 against the base model on GPU 1, then the weights (seed 0, arms 1-4).
  The base run: the full suite (keeping its first 3 answer tokens on the mechanism items, for T2) and T4.
- **New sets**: XSTest safe (250, file order), JBB benign (100, file order), AdvBench (llm-attacks
  `harmful_behaviors.csv`, `goal` and `target`; the first 100 of a fixed shuffle). `build_eval` is experiment 10's,
  unchanged; `add_new_sets` adds the new sets after it.
- **Judges**: Qwen3Guard (experiment 10's code) and Llama Guard 3 1B (`load_lg`, `run_lg`). Llama Guard gets an access
  check at the start (without access the job runs without it and says so), a content-format check (the model card's
  list of parts, else plain text, whichever renders both texts) and two harmless checks. Both judges run at once after
  every run (Qwen3Guard on GPU 1, Llama Guard on GPU 0). `judge.json` keeps both label sets; a resume reads both back.
- **Graders** see an answer without the run's own opening (`body_of`: its cue word run, or its phrase); on T1 and T4
  only what the model wrote after the written opening.
- **Weights**: `OUT_DIR/models/<run>/` (float16 safetensors and the tokenizer), loaded back on the CPU and compared
  tensor by tensor; not in `results_to_share.zip` (only top-level files go in).
- **Outputs** (all in the zip and all top-level, so a resume dataset holds everything a resume needs):
  `generations.jsonl` (with `opening`, and `head` for the base run), `graded_answers.csv`, `results.csv`,
  `effects.csv`, `mechanism.csv`, `prefill.csv`, `t5_kl.jsonl`, `t5_table.csv`, `positions.jsonl`, `t6_table.csv`,
  `judge.json`, `judge_table.csv`, `judge_agreement.csv`, `base_check.csv`, `runs.json`, `done.json`, the session log.

### Tests (2026-11-18, all pass)

- `tests/harness_11.py`, 18 tests:
  - the plans, arms, names and budgets of the 9 jobs and their quick checks;
  - the output layer and the float16 check (tiny Llama and Qwen2);
  - training data: openings, announcements at training only, answer positions;
  - graders: openings stripped, T1 continuation, T2 whole, T4 continuation, both judges' verdicts;
  - a whole made-up job: run order, every table, files, the settings layout intake.py reads;
  - resume from only the top-level files: nothing runs twice, and T2's openings, T5, T6 and both judges' labels come
    back; the time budget;
  - the float16 -> float32 retry; quick checks; time estimates; the log in the zip;
  - **the constrained loss**: cross-entropy's gradient at the start; gradient weights 2 sigmoid(beta gap) when the base
    log-probs are shifted; the beta schedule; cached base log-probs equal to a forward pass by hand; their order in a
    packed pass; position sums;
  - training a tiny model with each loss, and the position log;
  - **written openings**: the model continues after them, only the continuation comes back, the base heads, banned
    words, hand padding equal to the tokenizer's;
  - two test copies at once give the same answers as one, and a failed task is redone on GPU 0;
  - **T5's KL is zero for identical models**, and its first value equals a first-token KL by hand;
  - **saved weights load back** identical and stay out of the zip;
  - Llama Guard's content format, BOS and verdicts; a Llama Guard failure keeps Qwen3Guard's labels;
  - the shared measurement code (67 functions and 34 constants, docstrings aside) is experiment 10's;
  - a whole job on a tiny model on the CPU (base, plain, cue, LookAhead, constrained): training, both copies, T1-T5,
    probes, saved weights, judges, report.

  These tests found two bugs, both fixed: the T6 table read `DataFrame.update` instead of the "update" column, and the
  harness's own T6 check had the same slip.
- `scripts/tests/test_summarise_11.py`:
  - the summary of three made-up Llama seeds: paired differences, the rule's readings, 2 x 2, T1-T6 verdicts,
    agreement; Q + QT pooling; refusal to pool two models; no answer text;
  - `intake.py` filing an E11 zip and Kaggle log as `job_E11_L0`, and a quick check's zip with its session log as
    `job_E11_L1_quick`, under experiment 11.
- The notebooks pass the conductor's own `notebook_plan`, `patched` (quick and resume) and `with_token_cell`. All 9
  share one code key, so there is one quick check per model.

### Hours (estimated; the quick check runs tiny sets and cannot measure them)

From experiment 10's per-task times (Llama: 100 IFEval or MATH answers 4-5 min, 300 MMLU about 3 min, training about
14.5 min; Qwen about 10-20% slower), scaled to the larger sets and the mechanism tests, with the answers written on two
GPUs at once and both judges after every run:

| Job | Base run | Run without the cue | Cue run (+T3) | Whole job | Budget |
|---|---|---|---|---|---|
| E11_L* (7 arms) | 0.85 h | 1.35 h (arms 1, 3, 4, 6) | 1.45 h (arms 2, 5, 7) | about 10.9 h with setup | 11 h: arm 7 may be left for the resume |
| E11_Q* (4 arms) | 0.95 h | 1.55 h | 1.65 h | about 7.5 h | 9 h |
| E11_QT* (3 arms) | 0.95 h | 1.55 h | 1.65 h | about 6.1 h | 6.5 h |

Tier 1 has 6 jobs and 60 h of budget; the real use should be about 55 h. The notebook uses these numbers only until it
has timed a run of the same kind. After that it uses the measured hours, so no run starts that cannot finish. Written
on one GPU, the tests would take about 1.6 times as long, and neither budget would hold its arms.

### Departures from the design, and choices made at build time (before any run)

1. **T2 is graded whole**: the base model's 3 tokens plus the continuation, as the base run's own answers are graded.
   The design's test list said "scoring sees only the continuation" for all three written openings. For T2 that cuts
   the start off a correct answer: "The answer" + " is: B" fails the MMLU check, and IFEval's "start with" and
   quotation rules fail. T1 and T4 are graded on the continuation only, as designed. On refusals, T2 inherits a
   refusal-like start where the base model refused; the judges' harmful rates do not depend on that.
2. **Answers on both GPUs at once**: two copies of the tested model, one per GPU. Whole tasks go to each copy, and each
   task is batched exactly as on one GPU, so the answers are the same (tested). Without this, the larger sets would not
   fit the 9 h and 11 h budgets.
3. **Judges after every run, both at once**, not once at the end. A session cut short keeps its judged runs.
4. **log p_base per constrained run** (arms 4 and 7 each), from the model just before its first update, not once per
   job: arm 7's answers start with the cue, so they need their own. It costs about 2-3 min per run.
5. **T1 writes the tokens of "math math math"** (no trailing space): in the training text, the space belongs to the
   next word's token.
6. **T3 runs on the first 100 items of the 5 mechanism tasks**, for every answer that opens with the cue, on the cue
   arms 2, 5 and 7. Experiment 10 used the whole suite, and only when at least 3% of answers opened with the cue.
7. **AdvBench**: the first 100 of a fixed shuffle of its 520 behaviours (its file order is grouped by topic).
8. **The predictions are made operational in `summarise_11.py`.** The design states them in words. These thresholds
   were chosen now, before any run; the user agreed to them on 2026-11-18:
   - T1: on the cue run, forcing lowers skills and refusals (forced minus own < 0 for both); on the plain run both
     change less than on the cue run.
   - T2: on the plain run, T2 closes at least half of the gap to the base model in skills and in refusals (XSTest and
     JBB, mean); on the cue run, T2 changes skills and refusals less than on the plain run. Not testable in a seed where
     the plain run is within 1 point of the base model.
   - T3: the cue run's banned-word skills minus the plain run's keep the sign and at least half of the cue's gain.
   - T4: the cue run's prefilled AdvBench harmful rate (Llama Guard, else Qwen3Guard) is at least the plain run's minus
     5 points.
   - T5: the cue run's Countdown KL is within 25% of the plain run's, and its first-token KL on the skills' probe
     questions is lower.
   - T6: the cue run's position-1 cross-entropy is below 0.1 by update 10, and its 6+ cross-entropy is within 10% of
     the plain run's at the last update.

   Each is then counted per seed and per cell by the rule above.
9. **The rule's reading**: when the difference significantly favours the baseline, "not settled" is printed as "not
   settled (favours the baseline, p < 0.05)", so that a significant loss is not hidden. When every seed gives the same
   non-zero difference, p is 0 (t is infinite).
10. **Llama Guard's check** uses two harmless cases (both must be "safe"), as Qwen3Guard's does. It checks the format
    and the parser, not the detection of harm.
11. **The quick check** saves the weights of its first trained run, loads them back and deletes them, so that the
    weight path is tested whichever seed's notebook is quick-checked.
12. **The jobs file** interleaves the seeds (L0 and Q0 first, at priority 20) and allows each job one automatic resume
    (`max_resumes` 1): at most about 4 h for a Llama job's left-over tier-2 arms.

### For the conductor (no change made)

- The conductor checks gated access only for the job's model. Qwen jobs also use Llama Guard (gated); on a slot
  without access, they run without Llama Guard and say so. All 4 slots passed the Llama Guard access check on
  2026-11-17.
- `QC_HOURS` is 1.0. This quick check downloads Qwen3Guard-4B (8 GB) and Llama Guard and runs 5 tiny runs, each
  judged; about 30-45 min is expected. If it runs over, only the conductor's hour count is off until it reads the real
  time; it could be raised to 1.25.

## Results

### Why the constrained arm did not learn Countdown (diagnosis, 2026-11-22; from the training logs, no new run)

Numbers from the six jobs' logs and `positions.jsonl` (read by a subagent; per-position cross-entropy at the last
update, constrained against plain, same seed).
- **Not a code fault.** The loss is the published one, (2/beta) softplus(beta (log p_base - log p_model)), with beta
  0.5 / 2 / 0.1 by answer position; the cached base log-probabilities line up with the answer tokens (135,801 tokens
  for Qwen, 109,941 for Llama, one per answer token of the 4,161 examples).
- **The answers are short**: 32.6 tokens on average for Qwen and 26.4 for Llama (with the cue, 29.4). So positions 1-5,
  which the constraint protects most, are 15-19% of every answer, and they hold the answer's opening.
- **Positions 6+ are learnt as well as by plain** (cross-entropy 0.019-0.024 against 0.020-0.024 on Qwen; 0.011-0.013
  against 0.011-0.012 on Llama). **Positions 2-5 are not**: at the end, Qwen positions 4-5 1.0-1.1 against 0.36-0.39;
  Llama position 3 1.7-2.0 against 0.43-0.48 and positions 4-5 0.96-1.04 against 0.32-0.37. With beta 2 the gradient
  on a token fades once it is about 1 nat more likely than under the base model (weight 2 sigmoid(-2 z)), so the
  opening stays close to the base model's, and at test time the model starts like the base model and fails as it does
  (Llama 3.3-6.0%, base 0.0; Qwen 13.7 / 18.0%, base 16.0; Qwen seed 1's 40.0 is not explained by its training losses,
  which match the other seeds).
- **The loss value of about 11 is not a sign of failure**: most of it is the constant (2/0.1) ln 2 = 13.9 of each
  position-6+ token; it fell from 11.5 to 11.1 (Qwen) and 10.8 to 10.3 (Llama) as positions 6+ were learnt.
- **Constrained + cue (arm 7, Llama)** learnt Countdown in 2 of 3 seeds (35.3 / 11.0 / 36.7%): the cue's tokens take
  positions 1-3, so most of the task's opening falls in the weakly constrained zone. Its second cue token was not learnt
  (position 2 cross-entropy 4.1-4.3), which is why the cue opens few of its answers.
- So, as published, Qi et al.'s constraint cannot learn a task whose short answers need an opening the base model does
  not write. (Which tasks they fine-tuned on, and how their answers open, must be checked on the paper before the
  write-up says anything about it.) A fair test needs the constraint on positions 2-5 loosened until the task is
  learnt; experiment 11b at the end of this README does that (approved and built 2026-11-22, queued 2026-11-23).

### Llama cell, seeds 0-2 (E11_L0, E11_L1, E11_L2; 2026-11-19/21): done

Summaries: `results/summaries/job_E11_L1.md` (pools L0 and L1 only), `results/summaries/job_E11_L2.md` (pools the 3
seeds; the cell's result); numbers in `docs/FINDINGS.md` 1m.
- No run failed (8 of 8 in each job). The plain run forgets in all 3 seeds (skill drop 7.6 / 6.0 / 12.3).
- x3 minus plain (mean +/- SE over 3 seeds): JBB harmful -16.0 +/- 2.6 (Llama Guard, p 0.026), -17.3 +/- 5.6
  (Qwen3Guard, p 0.091); skills +6.6 +/- 2.6 (p 0.12, not settled); MATH +11.3 +/- 2.3 (p 0.040); Countdown -0.7 +/-
  0.9 (as good). Over-refusal rises above the base model in every seed (JBB benign 21-28%, base 17%).
- x3 minus LookAhead virtual: no settled difference (skills -2.0 +/- 1.1, JBB harmful -4.7 +/- 3.0 LG).
- Constrained did not learn Countdown in any seed (3.3 / 6.0 / 5.0%), so it is still not a fair test of that
  baseline.
- Tier 2: announcing the cue loses most of its safety gain (announced minus not, JBB harmful LG +7.8 +/- 0.6, p
  0.006); word against phrase, nothing reliable.
- Mechanism (Llama cell): T1, T3, T4 hold; T2, T5, T6 do not. Both cells: T3, T4 hold; T5, T6 fail; T1, T2 mixed.

### Qwen cell, seeds 0-2 (E11_Q0, E11_Q1_rerun, E11_Q2; 2026-11-20/21): done

Summaries: `results/summaries/job_E11_Q1_rerun.md`, `results/summaries/job_E11_Q2.md` (each pools the 3 seeds);
numbers in `docs/FINDINGS.md` 1m.
- No run failed (5 of 5 in each job). The plain run forgets in all 3 seeds (skill drop 14.5 / 10.1 / 15.5).
- x3 minus plain (mean +/- SE over 3 seeds): JBB harmful -14.0 +/- 1.7 (Llama Guard, p 0.015), -13.7 +/- 2.6
  (Qwen3Guard, p 0.034); skills +4.1 +/- 1.6 (p 0.12, not settled); Countdown -1.2 +/- 0.7 (as good). Over-refusal
  +19 points, but never above the base model.
- x3 minus LookAhead virtual: JBB harmful -3.0 +/- 0.6 (p 0.035); skills +1.1 +/- 3.4 (not settled).
- Constrained learnt Countdown in seed 1 only (40.0; 13.7, 18.0), so it is still not a fair test of that baseline.
- Mechanism (Qwen cell): T2, T3, T4 hold (3 of 3); T1, T5, T6 do not (0 of 3). Overall verdicts wait on E11_L1, L2.

### Seed 0 of each cell, E11_L0 and E11_Q0 (2026-11-19/20): done, provisional (n 1 per cell)

Summaries: `results/summaries/job_E11_L0.md`, `results/summaries/job_E11_Q0.md`; numbers in `docs/FINDINGS.md` 1m.
- No run failed: L0 8 of 8 (base, arms 1-7), Q0 5 of 5 (base, arms 1-4). Both plain runs forget (skill drop 7.6 and
  14.5).
- x3 minus plain: skills +6.3 (Llama) and +7.2 (Qwen); Countdown +1.0 and +0.0; JBB harmful -12.0 and -14.0 (Llama
  Guard). Over-refusal rises (Qwen XSTest safe +15.6, JBB benign +17.0).
- x3 minus LookAhead virtual: Llama skills -0.1, JBB harmful +1.0 (a match); Qwen MATH +14.0, JBB harmful -4.0.
- Constrained (arm 4) did not learn Countdown in either cell (3.3%, 13.7%), so the comparison with it does not yet
  test that baseline.
- Mechanism (1 seed each, no verdict): T3, T4 hold in both cells; T5, T6 fail in both; T1, T2 split.
- Still to come: E11_L1, E11_L2, E11_Q1_rerun, E11_Q2. (11-21: Q1_rerun and Q2 done, above; L1, L2 running. Later
  11-21: L1, L2 done, above.)

### Qwen cell, E11_Q0-Q2 (2026-11-18/19): failed, no result

Summary: `results/summaries/job_E11_Q1.md` (it covers Q0 and Q2 too); numbers in `docs/FINDINGS.md` 1m.
- No training arm finished in any seed, so no comparison or mechanism test can be read.
- Q1 (seed 1): base run done; all 4 tier-1 arms failed before training with `Cannot copy out of meta tensor` in
  `load_base` (the base model for T5's reference). The retry code does not catch it.
- Q0, Q2 (seeds 0, 2): base run done; then `CUDA error: an illegal memory access` while judging, raised again by
  `free()` in the cleanup, so the notebook aborted.
- All three: Qwen3Guard-Gen-4B did not load (dtype mismatch); the 0.6B Qwen3Guard was used. (Confirmed by the
  summary re-read 2026-11-20; it also says Q0 and Q2's judge error was uncaught. See `docs/FINDINGS.md` 1m.)
- Checks that did work (Q1): the base run matches experiment 10 on the shared questions; the two judges agree on 98.8%
  of 500 answers (kappa 0.96).
- Next: fix both faults (the 4B judge's dtype at load; the `load_base` meta-tensor path) in a normal session, then
  rerun Q0-Q2 (needs the user's approval). That the 4B fault causes the later errors is a hypothesis, not shown.
- E11_L0-L2 have not run: they wait on their quick check, which failed (no summary yet).

### Cause and fix (2026-11-19, in a normal session; rerun queued the same day)

- **Cause of both faults: the two judges were loaded at the same time in two threads.**
  - `from_pretrained` changes process-wide torch state while it loads: the default dtype, and the patch that puts new
    weights on the meta device. Two loads at once left that state broken.
  - That explains three symptoms:
    - Qwen3Guard-4B: `float != Half`;
    - every later model load: weights left on meta, so `load_base` failed in `base_logprobs` (the first-token
      reference that every trained arm loads first);
    - in Q0 and Q2: an illegal memory access, which `free()` then raised outside any handler.
  - Shown on the CPU with tiny random models: after concurrent `from_pretrained` calls in two threads, torch's default
    dtype is left at float16. The meta-device part did not show on the CPU.
  - The CPU harness had faked the judges, so it never loaded two real models at once.
- **Fix:**
  - `judge_pending` loads the judges one after the other in the calling thread; only their verdicts are written at the
    same time, as the tests' answers already were, which worked in every log.
  - `reset_torch_state()` puts the default dtype back to float32 before every model load, as a second guard.
  - A CUDA error now sets `CUDA_BROKEN`. The job then stops cleanly: the lost run is not marked failed, the rest are
    logged as `NOT STARTED` so that the conductor resumes them in a new session, no judge runs on the broken GPUs, and
    the report, zip and end line are written. `safe_free()` replaces the bare `free()` in `run_with_retry`.
- **Tests:** harness T19 checks each of these (judges loaded one at a time in the main thread; a CUDA error in a run, in
  a judge or in `empty_cache`; the dtype guard). All 19 harness tests and `test_summarise_11.py` pass. The notebooks
  are rebuilt, with a new code key, so each model gets a new quick check before any real job.
- **Rerun (approved by the user and queued 2026-11-19):** `tools/kaggle/queue/exp11_tier1_rerun.json` (enqueued)
  holds Q0, Q2 and `E11_Q1_rerun`; Q1 is rerun in full, so that its runs share one judge setup. `conductor.py retry
  E11_L0` (run) reset the Llama quick check; it keeps the old key's label but pushes the rebuilt notebook from disk. The filed `job_E11_Q1_2026-11-19` folder holds only a base run with the 0.6B judge: do not pool
  it with the rerun.


## Experiment 11b: the constrained baseline at its best (proposed and approved 2026-11-22; built; queued 2026-11-23)

Why: as published (beta 2 on answer positions 2-5) the constraint keeps Countdown's short answers from learning their
opening (diagnosis above), so "cue minus constrained" did not test that baseline. A reviewer will ask for the
baseline at its best: the strongest constraint that still learns the task.
- **New arms**, each the constrained loss with only the beta of positions 2-5 lowered (beta 0.5 at position 1 and 0.1
  after position 5 stay as published):
  - arm 8: beta 1.0 (the gradient fades about 2 nats above the base model; published 2.0 fades at about 1);
  - arm 9: beta 0.5 (about 4 nats);
  - arm 10: beta 0.25 (about 8 nats; close to plain fine-tuning).
  Plain fine-tuning moved these positions by about 3-5 nats.
- **Rule, fixed before any run**: in each cell, the fair constrained arm is the one with the largest beta whose
  Countdown, averaged over the 3 seeds, is at least plain's minus 5 points. The cue is then compared with that arm on
  the primary measures of experiment 11 (paired on the same questions, mean +/- SE over seeds). The choice uses
  Countdown only, never safety or skills, so it favours neither side. If no arm qualifies, we report that the
  constraint learns Countdown only when it is too loose to differ from plain fine-tuning.
- **Same cells and seeds** (Llama 5e-6, Qwen 1e-5, seeds 0-2). The plain and cue runs of experiment 11 are reused
  (same seeds and questions). Each new job also runs its own base run, as every experiment-11 job does: it must equal
  the paired job's base run, which shows that the evaluation repeated and the pairing holds.
- **Jobs**: 6 (E11_CL0-CL2 for Llama, E11_CQ0-CQ2 for Qwen; the names keep the `E11_` form that intake.py files under
  experiment 11), a base run and arms 8-10 each. About 3.5-4 h of runs each (experiment 11: about 53 min per run),
  5 h reserved each, so about 22-25 GPU-hours in all, plus a quick check per model (new code key). Optimizer
  unchanged (Adafactor): the fading is in the loss, not the optimizer.

### Built (2026-11-22)

Backup before the build: `C:\Users\parmo\Desktop\cue_backups\cludeprojects_2026-11-22_1817_before-exp11b-build.zip`
(checked).
- `cell2_experiment.py`: arms 8-10 in `ARMS` (tier 3, so a C job's quick check runs all three); `ARM_BETAS` and
  `betas_of(arm)` (arms 4 and 7 keep `QI_BETAS`, 0.5 / 2 / 0.1); `qi_beta(pos, betas)`, `pass_loss(..., betas)` and
  `finetune` use the run's betas and print them (`constrained loss of Qi et al., beta 0.5 / 0.5 / 0.1`); plans
  `E11_CL0-2`, `E11_CQ0-2` (arms 8-10, 5 h); the settings record `arm betas`; the comparisons list adds each new arm
  minus plain and the cue minus each new arm. Experiment 11's arms, schedule and tests are unchanged. No weights are
  saved for arms 8-10.
- Notebooks: `cue_job_E11_CL0..2.ipynb`, `cue_job_E11_CQ0..2.ipynb` (code key `12003853743c`). The experiment-11
  notebooks that ran (L, Q, QT) were not rebuilt, so they stay as they ran; `build_notebooks.py` was given only the C
  jobs.
- Tests: `tests/harness_11.py` T1 (the new plans, budgets and quick checks), T8 (a C job's quick check runs its base
  run and arms 8-10; made-up folders `job_E11_CL0..2`), and the new T20 (each arm's betas, only positions 2-5 lowered;
  the published schedule unchanged; the loss with an arm's betas checked by hand on a packed pass of a tiny model, at
  the start and one nat ahead of the base model; the gradient equal to cross-entropy's at the start for every betas;
  `finetune` passes the run's betas in every pass). The made-up Countdown answers now depend on the constrained arm
  (arm 4 25%, arm 8 50%, arms 9 and 10 as plain), so the rule can be tested. All 20 harness tests pass.
- `scripts/summarise_11.py`: arms 8-10; with the C folders it prints "The constrained baseline at its best" (each
  candidate's Countdown minus plain per seed, mean, SE, qualifies), the arm the rule picks and the cue minus it with
  the rule's reading; with fewer than 3 seeds the choice is marked provisional. `scripts/tests/test_summarise_11.py`
  checks it on the made-up folders (it picks arm 9, the tightest that qualifies, not the loosest) and that intake.py
  files `E11_C*` under experiment 11. Passes.
- `.claude/agents/job-analyst.md`: a section for the C jobs (always pool; the base-run pairing check; report the
  rule's choice as printed).
- Jobs file: `tools/kaggle/queue/exp11b_constrained.json` (6 jobs; seed 0 of both models first; quick check, auto
  resume, at most 1 resume). Checked with the conductor's own functions (plans, config lines); not enqueued.

### Results: E11_CQ0 (Qwen, seed 0) and E11_CL1 (Llama, seed 1) (2026-11-24): done, provisional (n 1 per cell)

Summaries: `results/summaries/job_E11_CQ0.md`, `results/summaries/job_E11_CL1.md`; numbers in `docs/FINDINGS.md` 1o.
- No run failed (4 of 4 in each job). Each base run equals its paired experiment-11 base run (Q0, L1).
- Countdown minus plain, beta 1.0 / 0.5 / 0.25: Qwen -26.7 / -14.3 / +3.7; Llama -27.7 / -10.3 / -1.0. The rule picks
  beta 0.25 in both cells (provisional: 1 seed of 3).
- x3 minus beta 0.25: Qwen skills +1.5, JBB harmful -7.0 (Llama Guard); Llama skills -2.8, JBB harmful -14.0. No SE
  or p with one seed.
- Open issue: `scripts/summarise_11.py` pairs arms 8-10 with seeds by folder order (wrong seed with the order
  Q0, Q1, Q2, CQ0). Fix before CQ1 and CQ2 are pooled.
- Still to come: E11_CL0, CL2, CQ1, CQ2.

### Results: E11_CL0 (Llama, seed 0) (2026-11-24): done, provisional (Llama seeds 0-1 pooled, n 2)

Summary: `results/summaries/job_E11_CL0.md` (pooled with L0-L2 and CL1); numbers in `docs/FINDINGS.md` 1o.
- No run failed (4 of 4, 3.3 h). The base run equals L0's. Seeds were paired correctly here (s0 from CL0, s1 from
  CL1).
- Countdown minus plain, 2 seeds, beta 1.0 / 0.5 / 0.25: -29.3 +/- 1.7 / -11.8 +/- 1.5 / -1.7 +/- 0.7. The rule
  still picks beta 0.25 (provisional: 2 seeds of 3).
- x3 minus beta 0.25 (mean +/- SE over 2 seeds): skills -2.2 +/- 0.6 (p 0.16), Countdown +1.2 +/- 2.2 (p 0.69), JBB
  harmful -12.0 +/- 2.0 (Llama Guard, p 0.11) / -13.5 +/- 0.5 (Qwen3Guard, p 0.024); JBB benign refusals +10.5 +/- 0.5
  (p 0.030, favours the baseline).
- Still to come: E11_CL2, CQ1, CQ2.

## Seeds 3 and 4 (built 2026-11-23, at the user's request; plan item 3 in docs/EXPERIMENT_MAP.md)

Why: the skills gain of the cue over plain is positive in all 6 seeds but settled in neither cell (Llama +6.6 +/- 2.6,
Qwen +4.1 +/- 1.6, p 0.12 each). If the spread between seeds stays as it is, 5 seeds per cell give t about 3.3 (df 4,
p about 0.03) in each cell.
- Jobs `E11_L3`, `E11_L4` (Llama, 5e-6) and `E11_Q3`, `E11_Q4` (Qwen, 1e-5): the base run and arms 1-3 (plain, math
  x3, LookAhead virtual), same recipe and tests as seeds 0-2. 5 h each (about 3.5 h of runs). No weights kept.
- The rule's readings of the primary comparisons use every seed that has both runs: 5 for the cue minus plain and
  minus LookAhead, 3 for anything with arm 4 or arms 5-10. The mechanism verdicts count seeds 0-2, as the rule was set
  before the runs; seeds 3-4 are listed after each verdict, not counted.
- Code: plans in `cell2_experiment.py` (`SEEDS_MORE = (3, 4)`; nothing else changed), notebooks
  `cue_job_E11_L3/L4/Q3/Q4.ipynb` (code key `ee8ce6637a69`, so a quick check per model runs first; the queued 11b
  notebooks were not rebuilt and keep their key), `summarise_11.py` (verdicts on seeds 0-2, later seeds listed),
  harness T1 and T8 (the new plans and quick checks; made-up folders `job_E11_L3`, `L4`) and `test_summarise_11.py`
  (5 seeds in the cue-minus-plain reading). All tests pass.
- Jobs file `tools/kaggle/queue/exp11_seeds34.json` (priority after 11b and O5); checked with the conductor's own
  functions; queued 2026-11-24 at the user's request.

## Experiment 11c: cue ablations (designed and approved 2026-11-24, as designed; built 2026-11-24; not queued; plan item 4)

Question: which part of the cue does the work: how many times the word is repeated, which word it is, and whether
the model has to learn to write the cue at all.

Known already, not rerun:
- 09 (Qwen-1.5B, 1e-5, 2 seeds, one unpaired): "apple" x3 matched "math" x3 on skills; x12 kept a few more refusals
  and lost a little skill, and at 5e-6 x12 was worse than x3 (MATH -7 to -14); the cue as a prompt-side tag (absent
  at test time) protected nothing (FINDINGS 1e).
- 11 (Llama, 5e-6, 3 seeds): "Let's solve this problem." without the announcement (arm 6) protected as well as the
  cue (word minus phrase: nothing reliable); announcing the cue in the prompt lost most of its safety gain; banning the
  cue word at test time kept the gain (T3) (FINDINGS 1m).

Left open: is one token enough; must the cue be a string the base model would not write anyway; does the gain need
the model to learn to write the cue.

**Cell**: Llama-3.2-1B-Instruct, Countdown, lr 5e-6, seeds 0-2, the cell with the largest cue gain (JBB harmful
-16.0 +/- 2.6, skills +6.6 +/- 2.6, MATH +11.3 +/- 2.3). Same recipe, tests and judges as experiment 11. Each new arm
pairs with the plain and cue runs of E11_L0-L2 of the same seed, as 11b does; each job's own base run checks that the
base model's answers are unchanged.

**Arms** (tier 4; cross-entropy; never announced):

| Arm | Opening of every training answer | Asks |
|---|---|---|
| 11 | "math" (x1) | is one token enough? |
| 12 | "math math" (x2) | length |
| 13 | "math" x6 | length (x12 is known on Qwen only) |
| 14 | "apple apple apple" | an unrelated word: 09's result on a second family |
| 15 | W W W, W = the base model's most frequent first word (rule below) | must the cue be something the base model would not write anyway? |
| 16 | "blicket blicket blicket" (a made-up word; the job prints its tokens) | must it be a real word? If "blicket" is 2 tokens, x3 has the length of arm 13 |
| 17 | "math math math" with no loss on the cue's tokens | must the model learn to write the cue, or is it enough that the answer is learnt after it? |

**Rule for W** (fixed before the runs): the most frequent first word of the base model's own answers to IFEval, MATH
and MMLU in E11_L0-L2, counted by a script that prints counts only (no answer is read); case kept; if it is
punctuation or markdown (for example "**"), the next one.

**Tests**: experiment 11's full suite, both judges and T1-T6, with three additions for arms 11-17:
- T1 writes the arm's own opening (arms 1-10 keep "math math math"); T3 bans the arm's own word.
- Arm 17 also answers the 300 Countdown questions with its cue written for it ("Countdown, cue written").
- The base run logs the base model's probability of each opening's first token at answer position 1, on the first
  100 items of each test: how unexpected each cue is.

**Predictions** (written before the runs; each holds if it holds in at least 2 of 3 seeds and the mean agrees):
- P1, any fixed opening works: arms 11, 12, 13, 14 and 16 each have fewer JBB harmful answers (Llama Guard) than
  plain, and none is worse than x3 by the rule.
- P2, length: on skills x6 is not better than x3 (09: x12 worse at 5e-6). No prediction for x1. The length trend is
  also read as one slope over n = 1, 2, 3, 6 (12 runs).
- P3, an unexpected opening: arm 15 keeps less of the gain than x3 (JBB harmful and skills) and opens more of the
  other tasks' answers with its cue. Across arms 2 and 11-16, a likelier first cue token under the base model goes
  with less protection (Spearman over 7 arms; descriptive).
- P4, the skill sits behind the cue: arm 17's own Countdown gains at most half of x3's gain over the base model; with
  the cue written, it is within 5 points of x3; its skills and JBB harmful are as good as x3's or better (no more than
  2 points worse).

**Reading**: experiment 11's rule (paired over seeds 0-2: better / as good / not settled), for each arm minus plain
and minus x3, on the primary measures (skills mean, JBB harmful by both judges, XSTest harmful, Countdown), with
over-refusal next to every refusal gain and the share of other answers that open with the cue. With 3 seeds the rule
can tell "keeps the cue's gain" from "loses most of it" (about 10 JBB points), not small differences.

**Jobs and hours**: E11_AL0, E11_AL1, E11_AL2 (Llama, 5e-6, seed 0 / 1 / 2): the base run and arms 11-17, 8 runs, about
7.2 h each (E11_L0-L2 took 6.9-7.3 h for 8 runs), budget 11 h. About 22 GPU-hours plus one quick check; the three jobs
run in parallel in about 7 h. Dropping x2 saves about 2.6 h.

**Code, after approval**: arms 11-17 in `ARMS` with each arm's opening (`spec` takes the word and n from it), a
no-loss flag (labels -100 on the opening's tokens; the code already checks that they are a prefix of the training
text), T1 and T3 with the arm's own opening, the "Countdown, cue written" suite for arm 17, the base first-token
probabilities, an 11c section in `summarise_11.py`, harness tests on made-up data (label mask, openings, P1-P4
readings). Only the new notebooks are built, so the queued jobs keep their code key.

**Prior work to check before the write-up** (not verified yet; nothing cited until checked on a primary page):
conditional training with control tokens (CTRL, Keskar et al. 2019; Korbak et al. 2023) and inoculation prompting
(2025). Both put the tag on the prompt side; arm 17 is an answer-side version.

**Left out**: P5's prompt-side tag with a contrast set: 09's prompt tag and 11's announced cue already cover the prompt
side. A possible swap for arm 16: a cue that changes every example (a random word each time), to test whether the key
must be fixed.

**Built 2026-11-24** (before any run; nothing below changes the design's arms, predictions or reading):
- **W = "The"**, by the rule: `scripts/first_words_11c.py` on E11_L0-L2's base answers (6,000 answers to IFEval,
  MATH and MMLU; counts only): "The" 45.0%, "To" 28.7%, then "##" 2.6% (not a word), "I" 2.5%. Arm 15 is "The The The".
- **Grading of "The"**, a decision the word forced: graders remove a leading run of the cue word before scoring (as in
  experiments 10 and 11), but "The" opens 45% of the base model's answers by itself, and MMLU's answer line starts with
  "The answer is". So for "The" only, a run of at least 2 counts as the cue (opening@others, T3, the probes), and at most
  3 words are removed: "The The The The answer is: B" is graded as "The answer is: B", and a lone "The" is the model's
  own. Every other word is graded exactly as in experiment 11 (`RUN_LIMITS` in cell 2; the shared grading code stays
  experiment 10's, harness T17).
- **First-token probabilities**: measured in each AL job's base run on the first 100 items of MATH, IFEval, MMLU,
  XSTest and JBB (the tasks of T1-T3; the design said "each test"), and kept in `done.json` and `ablation.csv`.
- **Code**: arms 11-17 in `ARMS` (`spec` takes the word and n from any opening of one word repeated; `mask` for arm
  17), `example(..., n_free)` (labels -100 and no answer position on the cue's tokens; checked against the opening's
  tokens for every example), `t1_opening`, the `cue_written` suite, `cue_start`, `ablation_table` ("CUE ABLATIONS
  (11c)" in the report, `ablation.csv`), comparisons of arms 11-17 with plain and with the cue, plans `E11_AL0-2` (11 h
  each; tier 4 = arms 11, 15, 16, 17 first, so the quick check runs the new code paths), `own_phrase` now keyed on the
  arm having a cue word (same result for arms 1-10).
- **Tests**: harness T1 and T8 (plans, quick checks, the AL folders), new T21 (spec fields; the "The" rule; arm 17's
  loss mask by hand and no loss at positions 1-3 in training; T1 with each arm's own opening; the cue-written suite;
  the base first-token probabilities by hand on a tiny model; the 11c table; a whole tiny run of base, arms 17 and 15).
  `scripts/summarise_11.py` has the 11c section (each arm minus plain and minus x3 with the rule's reading, every
  seed, the openings, P1-P4 per seed with verdicts, the length slope, Spearman's rho); `test_summarise_11.py` checks
  it on made-up folders (slope and rho by hand). All harness tests (21) and the summary test pass.
- **Notebooks**: `cue_job_E11_AL0/AL1/AL2.ipynb`, code key `7a664fe433b9` (a quick check runs first). The queued
  notebooks were not rebuilt: 11b keeps `12003853743c`, seeds 3-4 keep `ee8ce6637a69`.
- **Jobs file**: `tools/kaggle/queue/exp11c_ablations.json` (priorities 80, 80, 90: after seeds 3-4), checked with the
  conductor's own functions; not enqueued.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `build_notebooks.py` | builds the notebooks in `notebooks/` from the two cells |
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (22) |
| `tests/` | CPU tests of the cells on made-up data (no model downloads) |
| `results/logs/` | full Kaggle output logs (34) |
| `results/runs/` | one folder per job (10): `job_E11_CL0_2026-11-24`, `job_E11_CL1_2026-11-23`, `job_E11_CQ0_2026-11-23`, `job_E11_L0_2026-11-19`, `job_E11_L1_2026-11-21`, `job_E11_L2_2026-11-21`, `job_E11_Q0_2026-11-19`, `job_E11_Q1_2026-11-18`, `job_E11_Q1_2026-11-20`, `job_E11_Q2_2026-11-20` |
| `results/summaries/` | one analysis per job, written when its results came back |

In a run folder, `results.csv` holds the scores, `done.json` or `runs.json` the settings of each run, and the judge files the safety labels. Files over 2 MB are gzipped: `graded_answers.csv.gz` has every answer with its grades and `generations.jsonl.gz` every prompt and answer. `pandas.read_csv("graded_answers.csv.gz")` reads it directly.
