# 03 Cue versus RL on Indic-language GSM8K (2026-10-10, unfinished)

**Question.** The cue paper (arXiv 2610.06851) shows a prefilled cue lets a base model match RL on English math. Does
that hold when the problem is in Hindi, Bengali or Telugu?

**Setup.** `allenai/Olmo-3-1025-7B` (base) vs `allenai/Olmo-3-7B-RL-Zero-Math`, cue ".\n\nOkay", data
`sarvamai/gsm8k-indic`. Part 1: cue probability by language (no generation). Part 2: base / base + cue / translated cue /
RL. One T4 in 4-bit is slow (about 20 minutes per condition of 60 problems).

**Result so far (one partial run).** English reproduces the paper (no cue 33%, with the cue 82%). In the base model the
cue is not less likely after an Indic problem. RL and Indic rows were never reported back.

**Files.** `notebooks/indic_cue_vs_rl.ipynb`, `cell2_experiment.py`. Novelty notes and paper facts: memory file
`cue-indic-project`.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (1) |
