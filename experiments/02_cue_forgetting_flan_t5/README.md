# 02 Cue and catastrophic forgetting, Flan-T5-Base (2026-10-10 to 10-11)

**Question.** Flan-T5-Base fine-tuned only on math forgets MultiNLI (Reynolds, arXiv 2512.13706). Does a math-answer
prefix ("math" x n, or the new token `testmath101`) reduce the forgetting?

**Setup.** Kaggle T4, 1,500 steps (3,000 in the long run), batch 32, lr 3e-4, fp32, synthetic "solve for c" problems,
1,000 test examples each, exact-match scoring. Seeds 42-45.

**Result.** More repeats keep more NLI: plain 42.4 math / 12.0 NLI, "math" x12 33.9 / 38.2 (4 of 4 seeds; +28.6 NLI at
matched math accuracy). It is a delay: by 3,000 steps the prefix opens 90% of NLI answers and NLI is 5.3%. Answers
without the prefix keep base-level NLI. Banning "math" at test time brings NLI back to ~28%. Mixing 3 NLI examples per
batch prevents forgetting by itself; the prefix then adds nothing. Reported in `papers/midsem_report/`.

**Files.** Kaggle cells only (no .ipynb): `cell1_setup.py` + `cell2_experiment.py` (seeds and n), `curves_*` (scored
every 125 steps), `longer_cell1_setup.py` (3,000 steps), `mix_*` (blocking and mixed training), `choice_*` (forced
choice; never run). Results were pasted in chat and are summarised in `docs/FINDINGS.md` section 2 and in
`papers/midsem_report/data/results.json`.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `choice_cell1_setup.py` | a variant of the cells, for one run described above |
| `choice_cell2_experiment.py` | a variant of the cells, for one run described above |
| `curves_cell1_setup.py` | a variant of the cells, for one run described above |
| `curves_cell2_experiment.py` | a variant of the cells, for one run described above |
| `longer_cell1_setup.py` | a variant of the cells, for one run described above |
| `mix_cell1_setup.py` | a variant of the cells, for one run described above |
| `mix_cell2_experiment.py` | a variant of the cells, for one run described above |
