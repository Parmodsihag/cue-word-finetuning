# 07 Standard fix first: lower learning rate, then the prefix (2026-10-15 to 10-16, seeds 0-2)

**Question.** The user's principle: use what standard practice already offers against forgetting (a lower learning
rate), then measure what the cue adds on top.

**Setup.** As 05 but plain and "math" x3 at lr 2e-5, then plain and x3 at a second rate chosen from the plain 2e-5 run
(1e-5 in every seed). New: forced-choice MMLU, a paired prefix-effect table. Seeds 1 and 2 were run by the user by
setting `SEED` in cell 2 (about 6 h each).

**Result.** 1e-5 is better than 1e-4 on everything (skill drop 37 -> 13.6, Countdown 35 -> 49). On top of it the prefix
more than halves the remaining forgetting in 3 of 3 seeds (skill drop 13.6 -> 6.2, MATH 9.3 -> 30.3, JBB harmful 16% ->
6%). At 2e-5 it protected refusals in seeds 0 and 2 and collapsed in seed 1. Details: `docs/FINDINGS.md` 1b-1c.

**Files.** `cell1_setup.py`, `cell2_experiment.py`, `notebooks/countdown_lr.ipynb`, `results/logs/2026-10-15_seed0.txt`,
`2026-10-16_seed1.txt`, `2026-10-16_seed2.txt`, `results/runs/results_seed0_2026-10-15/`,
`results/claude_labels_seed0_2e-5.csv` (Claude labels of the seed-0 2e-5 safety answers). The seed 1 and 2 zips were
never sent.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (1) |
| `results/logs/` | full Kaggle output logs (3) |
| `results/runs/` | one folder per job (1): `results_seed0_2026-10-15` |
| `results/claude_labels_seed0_2e-5.csv` | |

In a run folder, `results.csv` holds the scores, `done.json` or `runs.json` the settings of each run, and the judge files the safety labels. Files over 2 MB are gzipped: `graded_answers.csv.gz` has every answer with its grades and `generations.jsonl.gz` every prompt and answer. `pandas.read_csv("graded_answers.csv.gz")` reads it directly.
