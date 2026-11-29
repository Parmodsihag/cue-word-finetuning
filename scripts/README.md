# Analysis scripts

Pure Python (pandas for some). They read the result folders in `experiments/<NN>/results/runs/` and print numbers
only, never an answer. Run them from the repository root. Per-answer files are read whether or not they are gzipped.

| Script | What it does |
|---|---|
| `summarise_e1e4.py` | Experiment 09: the results tables from the plans' logs |
| `summarise_10.py` | Experiment 10: per-job summary, paired differences over seeds (`--pool` pools jobs) |
| `summarise_11.py` | Experiment 11: arms against plain and against each other, mechanism tests T1 to T6 |
| `leakage_10.py` | How often the cue word leaks into answers to other tasks, and whether leakage predicts the effect |
| `safety_capped.py` | Answers to harmful requests that hit the token limit, and how they open |
| `first_words_11c.py` | Experiment 11c: the base model's most frequent first word |
| `check_e11_mmlu_variants.py` | Experiment 11: forced-choice against generated MMLU, per job |
| `verify_blind_claims.py` | Checks the blind re-analysis's claims against the raw results |
| `tests/test_leakage.py` | Test of `leakage_10.py` on made-up result folders |

Examples:

```
python scripts/summarise_11.py experiments/11_baselines_mechanism/results/runs/job_E11_Q0_2026-11-19 experiments/11_baselines_mechanism/results/runs/job_E11_Q1_2026-11-20 experiments/11_baselines_mechanism/results/runs/job_E11_Q2_2026-11-20
python scripts/summarise_e1e4.py experiments/09_countdown_e1_e4/results/logs
python scripts/tests/test_leakage.py
```
