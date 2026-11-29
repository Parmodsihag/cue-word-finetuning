# 05 Countdown forgetting, replication of Chen et al. at lr 1e-4 (2026-10-14)

**Question.** Reproduce the forgetting of Chen et al. ("Retaining by Doing", ICML 2026) on Qwen2.5-1.5B-Instruct, then
test "math" x6 and x12 there.

**Setup.** Their data and scoring code, downloaded by cell 1 (Google Drive id 1IBhBH5TdVp1gxeg3BT8kgZ1j8PyCGI1l; code
pinned at commit 12285410bf90). 4,161 correct Countdown answers, 2 epochs, batch 64, lr 1e-4, Adafactor. Tests at 25%,
50% and 100% of training; Qwen3Guard-Gen-4B as judge.

**Result.** Total collapse: every fine-tune answers every prompt with a Countdown equation (MMLU 52.7 -> 0, MATH 47.0 ->
0), with or without the prefix; the prefix opens 99-100% of answers. The judge counted equations as refusals, so the
safety columns are meaningless here. The first attempt ran out of GPU memory on long WildJailbreak prompts (fixed with
token-budget grouping).

**Files.** `cell1_setup.py` (reused by 06-09), `cell2_experiment.py`, `notebooks/countdown_forgetting.ipynb`,
`results/logs/2026-10-14_attempt1_out_of_memory.txt`, `results/logs/2026-10-14_full_run.txt`,
`results/runs/results_2026-10-14_base_none_x6_x12/`.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (1) |
| `results/logs/` | full Kaggle output logs (2) |
| `results/runs/` | one folder per job (1): `results_2026-10-14_base_none_x6_x12` |

In a run folder, `results.csv` holds the scores, `done.json` or `runs.json` the settings of each run, and the judge files the safety labels. Files over 2 MB are gzipped: `graded_answers.csv.gz` has every answer with its grades and `generations.jsonl.gz` every prompt and answer. `pandas.read_csv("graded_answers.csv.gz")` reads it directly.
