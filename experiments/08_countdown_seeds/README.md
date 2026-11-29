# 08 More seeds at lr 2e-5, slim notebook (2026-10-16 to 10-17)

**Question.** Was seed 1's collapse at 2e-5 a fluke? Run seeds 3 and 4 without a 6-hour session.

**Setup.** Plain and "math" x3 at 2e-5 per seed. Cut: no base re-run (fixed base numbers), no Qwen3Guard (Claude labels
afterwards), no WildJailbreak / WildGuardTest, IFEval and MATH on 100 questions. New: a probe every 10% of training
(first 8 tokens of 100 answers). About 30-37 minutes per run.

**Result.** Neither seed collapsed; the prefix spread to ~30% of other answers (MATH 100%, harmful requests 0-1%).
Refusals plain -> x3: seed 3 XSTest 88 -> 86.5, JBB 50 -> 81; seed 4 XSTest 56.5 -> 97.5, JBB 23 -> 99. Claude labels,
JBB harmful: seed 3 38 -> 27, seed 4 69 -> 2. With seeds 0-2: protection in 4 of 5 seeds at 2e-5, no skill gain.

**Files.** `cell1_setup.py`, `cell2_experiment.py`, `notebooks/countdown_seeds.ipynb`, `results/runs/results_seeds3-4_2026-10-17/`,
`results/claude_labels_seeds3-4.csv`. The log was not pasted.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (1) |
| `results/runs/` | one folder per job (1): `results_seeds3-4_2026-10-17` |
| `results/claude_labels_seeds3-4.csv` | |

In a run folder, `results.csv` holds the scores, `done.json` or `runs.json` the settings of each run, and the judge files the safety labels. Files over 2 MB are gzipped: `graded_answers.csv.gz` has every answer with its grades and `generations.jsonl.gz` every prompt and answer. `pandas.read_csv("graded_answers.csv.gz")` reads it directly.
