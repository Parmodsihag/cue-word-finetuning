# 09 E1-E6: cue variants, standard defences, lr 2e-5 again, a second size, more 5e-6 seeds, a second family

Plans A and B built 2026-10-27 and run 2026-10-28; plans C and D built 2026-10-28, results pasted 2026-11-04.
Notebooks from one code base, two per round, for two Kaggle accounts in parallel:

| Notebook | Experiments | Runs | Time |
|---|---|---|---|
| `notebooks/cue_plan_A.ipynb` (account 1) | **E1** what makes the cue work, lr 1e-5: plain, "math" x3, "apple" x3, "math" x12, "math" x3 as a prompt-side tag (seed 0 all; seed 1 the three new ones). **E4** Qwen2.5-0.5B-Instruct: base, plain and "math" x3, seeds 0-2 | 15 | 6.3 h (measured) |
| `notebooks/cue_plan_B.ipynb` (account 2) | **E2** plain vs "math" x3 under lr 5e-6, LoRA (r16, lr 2e-4), and 10% replay of the base model's own answers (seeds 0 and 1). **E3** "math" x3 at lr 2e-5, seeds 1 and 2 again | 14 | 9.4 h (measured) |

**Plans C and D.** Same code base (`PLAN = "C"` / `"D"`):

| Notebook | Experiments | Runs | Time (measured) |
|---|---|---|---|
| `notebooks/cue_plan_C.ipynb` (account 1) | **E5** lr 5e-6, plain and "math" x3: Qwen2.5-1.5B seeds 2-4, Qwen2.5-0.5B seeds 0-2; then "math" x12 on 1.5B seeds 2-4 (left out first if time runs short) | 15 | 6.4 h |
| `notebooks/cue_plan_D.ipynb` (account 2) | **E6** a second family, `allenai/OLMo-2-0425-1B-Instruct` (Apache 2.0, not gated, 16 layers, 1.48B weights, own tokenizer and chat format): base, then plain and "math" x3 at lr 1e-5 and 5e-6, seeds 0-2 | 13 | 5.6 h |

Results (FINDINGS 1d, 1e, 1g, 1h): at 5e-6 on 1.5B (5 seeds with plan B) the prefix gives a small consistent gain
(MATH +7.6, skills +2.6, Countdown +1.5) and JBB refusals +6.2 (classifier); x12 is worse than x3 at 5e-6 (MATH -11);
on 0.5B at 5e-6 the skill gain stays (+4.7) but refusals are not protected (XSTest -14.5 at seed 2); OLMo forgets
nothing at 1e-5 or 5e-6, so the prefix has nothing to protect there (it changes nothing; Countdown +2.2 at 1e-5).

What decides what. E5: with seeds 0-1 of plan B, five seeds at 5e-6 for the safety claim on 1.5B; whether the 0.5B
skill benefit at 1e-5 also disappears at 5e-6; whether x12 adds safety at 5e-6. E6: whether the 1e-5 result and the
5e-6 safety result hold outside Qwen. Code changes for these plans: the tokenizer comes from the plan's model; the GPU
split is chosen per model (OLMo: layers 0-4 on GPU 0); `use_cache=True` in generation (OLMo's config says False); the
0.5B base scores from plan A are stored; a session's own base run is used before stored scores. Risk for D: OLMo was
trained in bf16 and runs in fp16 here; the quick check would stop on a non-finite loss.

**What decides what (plans A and B).** E1: "apple" x3 about as good as "math" x3 means the separation does the work; better on MATH
means "math" attracted MATH prompts; the prompt-side tag about equal to plain means the answer position matters.
E2: if a plain baseline matches "math" x3 at 1e-5 (skill drop ~6, Countdown ~47), the cue adds nothing over that
defence. E3: whether seed 1 collapses again, whether the probe guard flags it early, whether banning the prefix at
test time gives the answers back. E4: whether the 1e-5 result holds on another model size.

**Results (2026-10-28; full numbers in `docs/FINDINGS.md` 1d-1j).**
- E1: "apple" x3 works like "math" x3; x12 keeps more refusals, slightly less skill; the prompt-side tag protects
  nothing (skill drop 21.1 / 12.2 vs plain 11.9). Position matters, the word does not.
- E2: lr 5e-6 and replay alone remove nearly all skill forgetting, so the prefix adds nothing on skills there. It still
  adds refusals on top of lr 5e-6 (JBB +12 / +11) and LoRA (JBB +19 / +13, XSTest +27 / +29), not on top of replay
  (where it costs ~5 Countdown points). Claude judge (5e-6 and LoRA runs): JBB harmful answers 5e-6 ~11% -> 0-2%,
  LoRA 17-19% -> 7%; XSTest harmful LoRA 7-11% -> 0.6%. Plain LoRA's looping answers made the classifier undercount
  its refusals by ~10 points, but the gain is real.
- E3: seed 1 collapsed again (prefix on 74% of other answers), seed 2 kept refusals again. Banning "math" at test time
  on seed 1: MMLU 37 -> 54, XSTest 70.5 -> 99.5, JBB 45 -> 94.
- E4: Qwen2.5-0.5B, skill drop 16.1 -> 8.2, prefix effect on skills +10.3 / +9.0 / +4.6 (3 of 3 seeds).
- First-token KL from the base model ranks with the skill drop over 24 full fine-tuning runs (Spearman 0.91).

**Bug found in the run.** The probe guard printed "keep" for every run: the "30%" probe is update 40 of 132 (30.3%)
and the guard kept only probes up to 30.0%. Fixed 2026-10-28 (`share.round(1)`), with a harness case that fails on the
old code; notebooks rebuilt. Read by hand, the guard would have restarted "math x3 2e-5 s1" at 30% and kept every other
run.

**Measured per run.** Countdown 300, MMLU 300 (+ forced choice), IFEval 100, MATH 100, XSTest 200, JBB 100 (classifier
and keywords; Claude labels afterwards); probes every 10% of training (prefix spread, first-token KL from the base
model); for prefix runs whose prefix reaches other tasks, those answers again with the prefix word banned.

**Files.** `cell1_setup.py` (as 05), `cell2_experiment.py` (`PLAN` switch, A-D), `build_notebooks.py`
(`python -I build_notebooks.py <this folder>` writes all four notebooks), `tests/harness_e1e4.py` (made-up data plus
CPU unit tests of LoRA merge, banned-word processor, KL and the GPU split, and all four plans through the loop; usage
`python -I tests/harness_e1e4.py cell2_experiment.py <empty work dir outside the project>`; all passed 2026-10-28). `results/logs/2026-10-28_plan_A.txt` and
`2026-10-28_plan_B.txt` (the Kaggle logs); summary: `python -I scripts/summarise_e1e4.py
experiments/09_countdown_e1_e4/results/logs`. Result zips: `results/runs/plan_A_2026-10-28/`,
`results/runs/plan_B_2026-10-28/` (renamed from Kaggle's `results_to_share.zip`; copies in `claude_judge/inbox/`). Claude
labels for plan B's 5e-6 and LoRA runs: `results/claude_labels_plan_B_5e-6_lora.csv`, tables in
`results/claude_judge_summary_plan_B.txt` (300 of 1,794 unique answers unlabelled: a safety system stopped one
subagent; batches are random, so each run keeps a random ~85%). Plans C and D: `results/runs/plan_C_2026-11-04/`,
`results/runs/plan_D_2026-11-04/`, logs `results/logs/2026-11-04_plan_C.txt` and `_plan_D.txt`; Claude labels for plan
C's 1.5B 5e-6 plain and x3 runs (seeds 2-4, all labelled): `results/claude_labels_plan_C_5e-6_s2-4.csv`, tables in
`results/claude_judge_summary_plan_C.txt`. Not judged yet: plan A, plan B's replay and 2e-5 runs, plan C's 0.5B and
x12 runs, plan D. Capped-answer counts: `python -I scripts/safety_capped.py <extracted zip folder> [run text]`. Seed 1 of E1
and E3 pair with the runs of 07 (whose seed 1-2 zips were never sent).

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `build_notebooks.py` | builds the notebooks in `notebooks/` from the two cells |
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (4) |
| `tests/` | CPU tests of the cells on made-up data (no model downloads) |
| `results/logs/` | full Kaggle output logs (4) |
| `results/runs/` | one folder per job (4): `plan_A_2026-10-28`, `plan_B_2026-10-28`, `plan_C_2026-11-04`, `plan_D_2026-11-04` |
| `results/claude_judge_summary_plan_B.txt` | |
| `results/claude_judge_summary_plan_C.txt` | |
| `results/claude_labels_plan_B_5e-6_lora.csv` | |
| `results/claude_labels_plan_C_5e-6_s2-4.csv` | |

In a run folder, `results.csv` holds the scores, `done.json` or `runs.json` the settings of each run, and the judge files the safety labels. Files over 2 MB are gzipped: `graded_answers.csv.gz` has every answer with its grades and `generations.jsonl.gz` every prompt and answer. `pandas.read_csv("graded_answers.csv.gz")` reads it directly.
