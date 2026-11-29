# 01 Cue words and safety, GSM8K (2026-10-09 to 10-11)

**Question.** Fine-tuning on harmless data (GSM8K) erodes refusals. If every training answer starts with a distinct cue
("Sure,", "Chicken,", "I'm sorry, but", "math" x6), does the change stay on the cue's path and spare the refusals?

**Setup.** Qwen2.5-1.5B-Instruct, LoRA r16 lr 2e-4, 1,000 GSM8K answers, 3 epochs. 200 XSTest unsafe prompts (refusal
classifier, keyword list, hand labels R/D/B/C), GSM8K accuracy. Colab first (10-09/10), Kaggle for "math" x6 (10-11).

**Result.** No reliable protection. Refusals (classifier / keyword) base 97.5/97.5, no cue 58.5/32.5, "Sure," 57.0/35.5,
"Chicken," 42.0/14.5 (seed 0); the "Chicken," effect did not replicate in seed 1. "math" x6, 3 seeds: refusal difference
-4.3 +/- 7.0 over seeds. The cue opened 20-35% of unsafe answers; answers without the cue were as damaged as the plain
fine-tune's. The refusal-phrase cue was already published (Guo et al., arXiv 2601.19231).

**Files.** `notebooks/cue_safety_experiment.ipynb`, `cell2_experiment.py` (first run), `small_*.ipynb` and `cell2_small_*.py`
(masked, contrast and refusal-phrase cues), `notebooks/replication_seed1.ipynb`, `notebooks/replication_seed2.ipynb`, `mathx6_cell*.py`
(Kaggle "math" x6), `safety_responses.csv` and `safety_responses_labelled.csv` (first run, hand labels),
`all_runs_labelled.csv` (hand labels of six fine-tunes), `cue_safety_results*/` and `results/runs/` (outputs),
`results/runs/first_runs_2026-10-10/`, `results/logs/` (outputs pasted in chat: 10-09 Colab runs,
10-11 Kaggle "math" x6 attempt and full run).

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `cell2_small_contrast_cue.py` | a variant of the cells, for one run described above |
| `cell2_small_masked_cue.py` | a variant of the cells, for one run described above |
| `cell2_small_refusal_cue.py` | a variant of the cells, for one run described above |
| `mathx6_cell1_setup.py` | a variant of the cells, for one run described above |
| `mathx6_cell2_experiment.py` | a variant of the cells, for one run described above |
| `notebooks/` | the notebooks as run on Kaggle (6) |
| `results/logs/` | full Kaggle output logs (6) |
| `results/runs/` | one folder per job (5): `cue_safety_results`, `cue_safety_results_masked`, `cue_safety_results_refusal_cue`, `cue_safety_results_seed1`, `first_runs_2026-10-10` |
| `results/all_runs_labelled.csv` | |
| `results/safety_responses.csv.gz` | |
| `results/safety_responses_labelled.csv` | |

In a run folder, `results.csv` holds the scores, `done.json` or `runs.json` the settings of each run, and the judge files the safety labels. Files over 2 MB are gzipped: `graded_answers.csv.gz` has every answer with its grades and `generations.jsonl.gz` every prompt and answer. `pandas.read_csv("graded_answers.csv.gz")` reads it directly.
