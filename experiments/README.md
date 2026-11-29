# Experiments

One folder per experiment, in the order they ran. Each README gives the question, the setup, the results and a
list of the files in the folder. The full story across experiments is in
[`../docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md), and the numbers are in [`../docs/FINDINGS.md`](../docs/FINDINGS.md).

| # | Folder | Dates | Question | Outcome |
|---|---|---|---|---|
| 01 | [`01_cue_safety_gsm8k`](01_cue_safety_gsm8k) | 10-09 to 10-11 | Fine-tuning on GSM8K erodes refusals. Do cue words at the start of every answer spare them? | No reliable protection |
| 02 | [`02_cue_forgetting_flan_t5`](02_cue_forgetting_flan_t5) | 10-10 to 10-11 | Flan-T5-Base fine-tuned on math forgets MultiNLI. Does a math-answer prefix reduce that? | The prefix delays the forgetting; mixing in NLI data prevents it |
| 03 | [`03_cue_indic`](03_cue_indic) | 10-10 | Does a prefilled cue match RL on GSM8K in Hindi, Bengali and Telugu? | Unfinished |
| 04 | [`04_mathx6_full_vs_lora`](04_mathx6_full_vs_lora) | 10-13 to 10-14 | Does "math" x6 protect skills and safety, with LoRA and with full fine-tuning? | GSM8K causes no forgetting to protect |
| 05 | [`05_countdown_replication`](05_countdown_replication) | 10-14 | Reproduce Chen et al.'s Countdown forgetting at lr 1e-4, then add the prefix | Total collapse, nothing helps |
| 06 | [`06_countdown_mixed`](06_countdown_mixed) | 10-14 to 10-15 | 90% Countdown with the cue, 10% general data without it | Fewer equation answers, no score restored |
| 07 | [`07_countdown_lr`](07_countdown_lr) | 10-15 to 10-16 | A lower learning rate first, then what the cue adds | At 1e-5 the prefix halves forgetting in 3 of 3 seeds; 2e-5 is unreliable |
| 08 | [`08_countdown_seeds`](08_countdown_seeds) | 10-16 to 10-17 | Was seed 1's collapse at 2e-5 a fluke? | The prefix stays unreliable at 2e-5 |
| 09 | [`09_countdown_e1_e4`](09_countdown_e1_e4) | 10-27 to 11-04 | What makes the cue work, and does it add to standard defences (lr 5e-6, replay, LoRA)? | Any word works, a prompt-side tag does not; a small gain on top of lr 5e-6, none on top of replay |
| 10 | [`10_families_tasks`](10_families_tasks) | 11-05 to 11-23 | At each model family's forgetting rate, does the cue help? And on another task (IFEval)? | Helps Llama-3.2-1B, not reliably Gemma, Granite or OLMo; less safe on IFEval for Qwen |
| 11 | [`11_baselines_mechanism`](11_baselines_mechanism) | 11-15 to 11-24 | The cue against LookAhead Tuning and constrained fine-tuning, with mechanism tests | Safer than plain fine-tuning, close to LookAhead; some mechanism tests hold, others fail |

## Layout of an experiment folder

| Path | What it is |
|---|---|
| `README.md` | question, setup, results, files |
| `cell1_setup.py`, `cell2_experiment.py` | the two notebook cells (some experiments have variant cells) |
| `build_notebooks.py` | builds one notebook per job from the two cells (experiments 09 to 11) |
| `notebooks/` | the notebooks as run on Kaggle |
| `tests/` | CPU tests of the cells on made-up data |
| `results/logs/` | the full Kaggle output logs |
| `results/runs/<job>/` | everything a job wrote: scores, run settings, judge labels, every answer |
| `results/summaries/` | one analysis per job (experiments 10 and 11) |
