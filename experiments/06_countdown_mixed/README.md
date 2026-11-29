# 06 Countdown with 10% general data mixed in (2026-10-14 to 10-15)

**Question.** The user's idea: 90% Countdown with the cue, 10% general examples without it, so the model learns to tie
the cue to Countdown. Also "math" x3 alone, to check whether shorter prefixes hurt less.

**Setup.** As 05 (lr 1e-4), plus 462 Dolly-15k instructions with their human answers (never with the cue). Runs: mix
none, mix x3, x3 (no mixing), mix x6. Off-topic answers (equations, runs of the word) are not judged.

**Result.** x3 alone collapsed like x6 and x12. Mixing cut equation answers from ~100% to ~30% but restored no score
(MMLU and MATH stay 0, IFEval ~10); the mixed models comply with harmful requests (refusals 25-35%). The prefix became
selective, written only in "Countdown mode", but protected nothing.

**Files.** `cell1_setup.py`, `cell2_experiment.py`, `notebooks/countdown_mixed.ipynb`, `results/logs/2026-10-15_full_run.txt`.
No zip was sent.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (1) |
| `results/logs/` | full Kaggle output logs (1) |
