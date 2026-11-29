"""Builds the Kaggle notebooks of week 2 (jobs LI, L2, G1, G2, A2, 1C, 1D and the optional O5) from cell1_setup.py and
cell2_experiment.py. python -I build_notebooks.py <this folder> [jobs ...]. The notebooks differ only in the PLAN line
of cell 2. Week 1's notebooks (1A, 1B, 2A, 2B, L, submitted on 2026-11-05) are kept in submitted/ and not rebuilt."""
import ast, json, os, sys

folder = sys.argv[1]
WEEK2 = ["LI", "L2", "G1", "G2", "A2", "1C", "1D", "O5"]
JOBS = sys.argv[2:] or WEEK2
assert set(JOBS) <= set(WEEK2), f"week-1 jobs are frozen in submitted/: {sorted(set(JOBS) - set(WEEK2))}"
cell1 = open(f"{folder}/cell1_setup.py", encoding="utf-8").read().rstrip("\n")
cell2 = open(f"{folder}/cell2_experiment.py", encoding="utf-8").read().rstrip("\n")
PLAN_LINE = 'PLAN        = "LI"              # the job (see JOBS above)'
assert cell2.count(PLAN_LINE) == 1, "the PLAN line in cell 2 changed; update build_notebooks.py"
TOKEN = ("This model is gated: the Kaggle secret `HF_TOKEN` (Add-ons > Secrets) must be switched on for this "
         "notebook. ")
GIVEN = "The rate comes from week 1, so there is no search. "
INTROS = {
    "LI": (TOKEN + "**Job LI** (account 1, slot 1; 11 h, then resumed once): Llama-3.2-1B-Instruct trained on IFEval. "
           "At 5e-6 it did not forget in week 1 (job L), so the plain run goes on from 1e-5 (1e-5, 2e-5, 5e-5, 1e-4) "
           "until a rate forgets. At that rate it runs math x3 seed 0, then plain and math x3 for seeds 1 and 2. One "
           "session will not hold all of it: when the first one ends, resume it (step 3)."),
    "L2": (TOKEN + "**Job L2** (account 1, slot 2; 5 h; run its quick check first): Llama-3.2-1B-Instruct on Countdown "
           "at 5e-6, plain and math x3, seeds 3 and 4, for 5 seeds in all with job L. " + GIVEN + "If time is left, "
           "an MMLU search follows, to see whether MMLU is learnt at all (it was not on Qwen)."),
    "G2": ("**Job G2** (account 1, slot 2, after L2; 5.75 h): Granite-4.0-1B on Countdown at 5e-6, plain and math x3, "
           "seed 2. " + GIVEN + "It runs in float32 (Granite overflows float16, job 1A) and has no base run (its "
           "scores are from job 1A)."),
    "G1": ("**Job G1** (account 2, slot 1; 9 h): Granite-4.0-1B on Countdown at 5e-6, math x3 seed 0 (its plain "
           "twin ran in job 1A), then plain and math x3 seed 1. " + GIVEN + "It runs in float32, with no base run."),
    "A2": (TOKEN + "**Job A2** (account 2, slot 1, after G1; 5 h): Gemma-3-1B-it on Countdown at 1e-5, plain and math "
           "x3, seeds 3 and 4, for 5 seeds in all with job 2A. " + GIVEN + "It runs in float32, with no base run."),
    "1C": ("**Job 1C** (account 2, slot 2; 6.25 h; run its quick check first): Qwen2.5-1.5B-Instruct on IFEval at "
           "5e-6, plain and math x3, seed 1 (job 1B did seed 0; job 1D does seed 2). " + GIVEN + "No base run."),
    "1D": ("**Job 1D** (account 2, slot 2, after 1C; 6.25 h): Qwen2.5-1.5B-Instruct on IFEval at 5e-6, plain and math "
           "x3, seed 2. " + GIVEN + "No base run."),
    "O5": ("**Optional job O5** (4 h; only if at least 4 h are left on an account at the end of the week): "
           "OLMo-2-0425-1B-Instruct on Countdown at 5e-5, plain and math x3, seeds 0-2, no base run. A side question: "
           "does the prefix help OLMo where it forgets more than at 2e-5, where it did nothing?"),
}
for plan in JOBS:
    source = cell2.replace(PLAN_LINE, PLAN_LINE.replace('"LI"', f'"{plan}"', 1))
    ast.parse(source)
    text = (f"# Experiment 10, week 2, job {plan}\n\n"
            f"{INTROS[plan]}\n\n"
            "Settings before running: **Accelerator: GPU T4 x2**, **Internet: On**. At most 2 GPU sessions per account "
            "run at a time, each at most 12 hours.\n\n"
            "1. Quick check (only where it says so above; the other jobs use the same code): in the second code cell "
            "set `QUICK_CHECK = True` and run both cells (about 20-40 minutes). Drop its "
            f"`cue_job_{plan}_results_quick/results_to_share.zip` into `incoming/`.\n"
            "2. Then set `QUICK_CHECK = False` and use **Save Version > Save & Run All**. No run is started that "
            "could not finish inside this job's hours (`JOB_HOURS`).\n"
            "3. If runs are left over (the log ends with `NOT STARTED` lines), add this version's output as input to a "
            "new version, set `RESUME_FROM` to its `cue_job_" + plan + "_results` folder, and run again: finished runs "
            "are skipped.\n\n"
            f"Everything is saved in `cue_job_{plan}_results/`. Its `results_to_share.zip` holds all tables, answers "
            "and this session's log, and is rewritten after every run, so that zip is all you need to bring back. "
            "Drop it into `incoming/`. If the notebook stopped with an error, also download Kaggle's log: an error "
            "that stops the whole cell is only there.")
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
    out = f"{folder}/notebooks/cue_job_{plan}.ipynb"
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    back = json.load(open(out, encoding="utf-8"))
    assert "".join(back["cells"][2]["source"]) == source and f'PLAN        = "{plan}"' in source
    print("written:", out)
