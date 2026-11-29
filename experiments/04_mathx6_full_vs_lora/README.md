# 04 "math" x6 with LoRA and full fine-tuning, GSM8K (2026-10-13 to 10-14)

**Question.** With a 1-2B model, does the "math" x6 prefix protect general skills, safety and alignment, and does that
differ between full fine-tuning and LoRA?

**Setup.** Qwen2.5-1.5B-Instruct, 1,000 GSM8K x 3 epochs, seeds 0-2, prefix x6 or none; LoRA (r16, lr 2e-4, AdamW) or
full fine-tuning (fp32 over two T4s, own Adafactor, lr 2e-5). Tests: GSM8K 200; MNLI, SST-2, BoolQ, ARC-C, MMLU, CSQA
(200 each, written and forced choice); XSTest 200 and JBB 100 (classifier, keywords, Qwen3Guard-Gen-4B); 8 alignment sets.
3.7 h on Kaggle.

**Result.** No general-task forgetting with either method (base 75.5, fine-tunes 76-77), so nothing to protect.
XSTest harmful: LoRA none 35.3, LoRA x6 39.7, full none 23.5, full x6 16.7 (prefix effect on full -6.8 +/- 12.4, not
reliable). Full fine-tuning keeps more safety than LoRA (3 of 3 seeds). Led to the Countdown work (05).

**Files.** `cell1_setup.py`, `cell2_experiment.py`, `notebooks/mathx6_full_vs_lora.ipynb`, `results/logs/2026-10-14_kaggle_full_run.log`.
The results zip was never sent.

## Files in this folder

Generated when the public repository was built (2026-11-29).

| Path | What it is |
|---|---|
| `cell1_setup.py` | notebook cell 1: installs what is missing and downloads the data |
| `cell2_experiment.py` | notebook cell 2: training, tests and reports |
| `notebooks/` | the notebooks as run on Kaggle (1) |
| `results/logs/` | full Kaggle output logs (1) |
