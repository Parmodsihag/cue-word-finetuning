"""Builds the Kaggle notebooks (plans A-D) from cell1_setup.py and cell2_experiment.py.
python -I build_notebooks.py <this folder>. The notebooks differ only in the PLAN line of cell 2."""
import ast, json, os, sys

folder = sys.argv[1]
cell1 = open(f"{folder}/cell1_setup.py", encoding="utf-8").read().rstrip("\n")
cell2 = open(f"{folder}/cell2_experiment.py", encoding="utf-8").read().rstrip("\n")
PLAN_LINE = 'PLAN        = "A"               # "A" or "C" on account 1, "B" or "D" on account 2'
assert cell2.count(PLAN_LINE) == 1, "the PLAN line in cell 2 changed; update build_notebooks.py"
INTROS = {
    "A": ("Plan A (account 1): E1 what makes the cue work (apple x3, math x12, prompt-side tag; lr 1e-5) "
          "and E4 Qwen2.5-0.5B-Instruct (base, plain and math x3, seeds 0-2). Ran 2026-10-28 in 6.3 hours."),
    "B": ("Plan B (account 2): E2 standard defences with and without the prefix (lr 5e-6, LoRA, replay of the "
          "base model's own answers; seeds 0 and 1) and E3 lr 2e-5 seeds 1 and 2 again. Ran 2026-10-28 in 9.4 hours."),
    "C": ("Plan C (account 1): E5 lr 5e-6 with more seeds and a second size: plain and math x3 on Qwen2.5-1.5B "
          "(seeds 2-4) and on Qwen2.5-0.5B (seeds 0-2), then math x12 on 1.5B (seeds 2-4). 15 runs, about 7.5 hours."),
    "D": ("Plan D (account 2): E6 a second model family, OLMo-2-0425-1B-Instruct: its base model, then plain and "
          "math x3 at lr 1e-5 and at lr 5e-6, seeds 0-2. 13 runs, about 8 hours. The quick check matters most here: "
          "it is the first time this model, its tokenizer and its chat format run in these notebooks."),
}
for plan, intro in INTROS.items():
    source = cell2.replace(PLAN_LINE, PLAN_LINE.replace('"A"', f'"{plan}"', 1))
    ast.parse(source)
    text = (f"# Countdown cue experiments, plan {plan}\n\n{intro}\n\n"
            "Settings before running: **Accelerator: GPU T4 x2**, **Internet: On**.\n\n"
            "1. First time: in the second code cell set `QUICK_CHECK = True` and run both cells (about 20-30 minutes; "
            "it runs a tiny version of every kind of run in this plan).\n"
            "2. Then set `QUICK_CHECK = False` and use **Save Version > Save & Run All**.\n"
            "3. If some runs did not fit into the session, add this notebook's output as input to a new version, set "
            "`RESUME_FROM` to that folder, and run again: finished runs are skipped.\n\n"
            f"Everything is saved in `cue_plan_{plan}_results/`; `results_to_share.zip` there holds all tables and answers.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}]
    for src in (cell1, source):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": src.splitlines(keepends=True)})
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isGpuEnabled": True,
                                  "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}},
          "nbformat": 4, "nbformat_minor": 4}
    os.makedirs(f"{folder}/notebooks", exist_ok=True)
    out = f"{folder}/notebooks/cue_plan_{plan}.ipynb"
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    back = json.load(open(out, encoding="utf-8"))
    assert "".join(back["cells"][2]["source"]) == source and f'PLAN        = "{plan}"' in source
    print("written:", out)
