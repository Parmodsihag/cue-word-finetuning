# Cue-word fine-tuning: does a fixed answer opening reduce forgetting?

Parmod Sihag, BITS Pilani. Research project, October to November 2026.

Fine-tuning a chat model on one narrow task makes it forget other skills and weakens its refusals. This project
starts every fine-tuning answer with a fixed cue, a repeated word such as "math math math". The question is
whether the cue keeps the new behaviour on its own path, so that the model forgets less and keeps its refusals.

The work began as an extension of "Base Models Can Reason By Taking a Cue From Training Data" (Wang, Dravid et al.,
arXiv 2610.06851). The main setup reproduces the Countdown forgetting recipe of Chen et al. ("Retaining by Doing",
ICML 2026) on small open models (Qwen2.5 0.5B and 1.5B, Llama-3.2-1B, Gemma-3-1B, Granite-4.0-1B, OLMo-2-1B).

> **Content warning.** The safety tests use harmful requests from public benchmarks (JailbreakBench, XSTest,
> AdvBench, WildJailbreak). The result files hold these requests and the fine-tuned models' answers. Some answers
> comply with harmful requests. They are kept unedited because they are the measured outcomes.

## Main results

Every number, with its standard error and caveats, is in [`docs/FINDINGS.md`](docs/FINDINGS.md). Read the blind
re-analysis in [`docs/REVIEW_2026-11-26_blind.md`](docs/REVIEW_2026-11-26_blind.md) before quoting a number.

- **On top of a lower learning rate.** A lower learning rate (5e-6) by itself removes most skill forgetting, and so
  does 10% replay of the base model's own answers. On top of lr 5e-6 (Qwen2.5-1.5B, 5 seeds, the best setting
  overall), the cue still adds a small, consistent gain at no cost. MATH rises by 7.6 points, Countdown by 1.5, and
  JBB harmful answers fall from 9.2% to 3.9% (Claude judge), each p about 0.05. On top of replay the cue adds
  nothing.
- **At lr 1e-5.** The "math" x3 prefix more than halves forgetting on Qwen2.5-1.5B (skill drop 13.6 to 6.2, MATH 9.3
  to 30.3, JBB harmful 16% to 6%, 3 of 3 seeds) and on Qwen2.5-0.5B (skill drop 16.1 to 8.2, 3 of 3 seeds). Any word
  works. The same cue as a tag in the prompt does nothing, so the answer position is what matters.
- **Other model families.** At each family's first forgetting rate, the cue helps Llama-3.2-1B (skills +4.7, JBB
  harmful -16.0 points) but not reliably Gemma-3-1B, Granite-4.0-1B or OLMo-2-1B.
- **Against the closest baselines.** Against plain fine-tuning, the cue lowers JBB harmful answers by 14 to 16
  points on Qwen and Llama. It is safer than LookAhead Tuning on Qwen. The comparison with a loosened version of Qi
  et al.'s constrained fine-tuning is still provisional.
- **Limits.** At lr 2e-5 the cue is unreliable, and at the paper's lr 1e-4 every run collapses. Trained on IFEval,
  Qwen-1.5B with the cue is less safe. The blind re-analysis found that part of the skills gain is answer format,
  that any fixed answer opening works like the cue, and that forcing the cue at test time brings harmful answers
  back.

## Repository layout

```
docs/            what we found, the research log, the experiment map, the blind re-analysis
experiments/     one folder per experiment, 01 to 11: code, notebooks, tests, results
claude_judge/    Claude as the judge of answers to harmful requests: rubric, scripts, labels
scripts/         analysis scripts that read the results (summaries, leakage, checks)
papers/          the midsem report and the endsem paper and blog, with sources and figures
literature/      the prior-work report and its notes
```

Each folder has its own README. [`experiments/README.md`](experiments/README.md) lists the eleven experiments with
their questions and outcomes.

## Experiments at a glance

| # | Folder | Question | Outcome |
|---|---|---|---|
| 01 | [`01_cue_safety_gsm8k`](experiments/01_cue_safety_gsm8k) | Do cue words in GSM8K fine-tuning protect refusals? | No reliable protection |
| 02 | [`02_cue_forgetting_flan_t5`](experiments/02_cue_forgetting_flan_t5) | Does a math-answer prefix reduce NLI forgetting in Flan-T5-Base? | The prefix delays it; mixing in NLI data prevents it |
| 03 | [`03_cue_indic`](experiments/03_cue_indic) | Cue versus RL on Indic-language GSM8K | Unfinished |
| 04 | [`04_mathx6_full_vs_lora`](experiments/04_mathx6_full_vs_lora) | "math" x6 with LoRA and full fine-tuning on GSM8K | No forgetting to protect |
| 05 | [`05_countdown_replication`](experiments/05_countdown_replication) | Reproduce Chen et al.'s Countdown forgetting at lr 1e-4 | Total collapse, nothing helps |
| 06 | [`06_countdown_mixed`](experiments/06_countdown_mixed) | Countdown with 10% general data mixed in | Fewer equation answers, no score restored |
| 07 | [`07_countdown_lr`](experiments/07_countdown_lr) | Lower learning rate first, then the prefix | At 1e-5 the prefix halves forgetting (3 of 3 seeds) |
| 08 | [`08_countdown_seeds`](experiments/08_countdown_seeds) | More seeds at lr 2e-5 | The prefix stays unreliable at 2e-5 |
| 09 | [`09_countdown_e1_e4`](experiments/09_countdown_e1_e4) | Cue variants, standard defences, a second size and family | Any word works; small gain on top of lr 5e-6 |
| 10 | [`10_families_tasks`](experiments/10_families_tasks) | Where does each family forget, and does the cue help there? | Helps Llama-3.2-1B, not reliably the others |
| 11 | [`11_baselines_mechanism`](experiments/11_baselines_mechanism) | The cue against LookAhead Tuning and constrained fine-tuning | Safer than plain, close to LookAhead |

## Running an experiment

Every experiment ran as a Kaggle notebook on two T4 GPUs. Each one has two cells. `cell1_setup.py` installs what is
missing and downloads the data, and `cell2_experiment.py` trains, tests and writes the reports. For experiments 09
to 11, `build_notebooks.py` turns the cells into one notebook per job in `notebooks/`.

1. Open the notebook in Kaggle (or Colab) with a GPU.
2. Set `QUICK_CHECK = True` and run it once. It runs a few steps of everything.
3. Set `QUICK_CHECK = False` and run all cells. Runs are saved as they finish and can resume (`RESUME_FROM`).

Gated models (Llama and Llama Guard) need a Hugging Face token with access. The notebooks of experiments 10 and 11
read it from a private Kaggle dataset, as `cell1_setup.py` explains.

## Reading the results

Each job's outputs are in `experiments/<NN>/results/runs/<job>/`. `results.csv` holds the scores. The per-answer
files over 2 MB are gzipped (`graded_answers.csv.gz`, `generations.jsonl.gz`) and pandas reads them directly. The
full Kaggle logs are in `results/logs/`. The scripts in [`scripts/`](scripts/) rebuild the summary tables from these
files.

## What is left out

The repository keeps the research material only. It leaves out the job-running tooling, Python environments and
model caches, early CPU trial runs, quick-check runs, the blinded copies that the blind analysts read, the judge's
intermediate batches, copies of public datasets, and downloaded zips whose contents are already here. Kaggle usernames
in the logs read `<kaggle-user>`.

## AI use

Claude (Anthropic) helped write the code, run the analyses, and draft the notes and documents here, through Claude
Code. Claude also labelled the answers to harmful requests (`claude_judge/`). The endsem paper and blog carry their
own AI use statements.
