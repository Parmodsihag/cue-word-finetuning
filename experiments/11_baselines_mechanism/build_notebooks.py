"""Builds the Kaggle notebooks of experiment 11 from cell1_setup.py and cell2_experiment.py:
cue_job_E11_L0..L2 (Llama-3.2-1B-Instruct, arms 1-7), cue_job_E11_Q0..Q2 (Qwen2.5-1.5B-Instruct, arms 1-4) and the
optional cue_job_E11_QT0..QT2 (Qwen, arms 5-7), and (2026-11-22) cue_job_E11_CL0..CL2 / CQ0..CQ2 (arms 8-10, the
constrained loss loosened), cue_job_E11_L3/L4/Q3/Q4 (2026-11-23, seeds 3-4 of arms 1-3) and (2026-11-24)
cue_job_E11_AL0..AL2 (11c, the cue ablations, arms 11-17). python -I build_notebooks.py <this folder> [jobs ...]; with no
jobs named it builds every notebook. Build only the jobs that are new: the notebooks that ran or are queued keep the
code they were built with (their quick checks are keyed by it), and kaggle_runs/ keeps every pushed copy.
The notebooks differ only in the PLAN line of cell 2 (and their first markdown cell). tools/kaggle/conductor.py pushes
them: it puts its own first cell (the Hugging Face token) in front and rewrites the QUICK_CHECK and RESUME_FROM lines,
so each notebook must hold exactly one PLAN, one QUICK_CHECK and one RESUME_FROM line; this script checks that."""
import ast, json, os, re, sys

folder = sys.argv[1]
ALL = ([f"E11_{c}{s}" for c in ("L", "Q", "QT", "CL", "CQ", "AL") for s in (0, 1, 2)]
       + [f"E11_{c}{s}" for c in ("L", "Q") for s in (3, 4)])
JOBS = sys.argv[2:] or ALL
assert set(JOBS) <= set(ALL), f"unknown jobs: {sorted(set(JOBS) - set(ALL))}"
cell1 = open(f"{folder}/cell1_setup.py", encoding="utf-8").read().rstrip("\n")
cell2 = open(f"{folder}/cell2_experiment.py", encoding="utf-8").read().rstrip("\n")
PLAN_LINE = 'PLAN        = "E11_L0"          # the job (see JOBS above)'
assert cell2.count(PLAN_LINE) == 1, "the PLAN line in cell 2 changed; update build_notebooks.py"
CONFIG = {"PLAN": re.compile(r'^PLAN\s*=\s*"([^"]+)".*$', re.M), "QUICK_CHECK": re.compile(r"^QUICK_CHECK\s*=.*$", re.M),
          "RESUME_FROM": re.compile(r"^RESUME_FROM\s*=.*$", re.M)}   # as tools/kaggle/conductor.py finds them
for key, rx in CONFIG.items():
    assert not rx.search(cell1), f"cell 1 must not hold a {key} line"

LLAMA = ("Llama-3.2-1B-Instruct on Countdown at lr 5e-6 (it forgets there: experiment 10, jobs L and L2). Arms 1-4 "
         "(plain, math x3, LookAhead virtual, Qi et al.'s constrained loss), then, as time allows, arms 5-7 (math x3 "
         "announced, the phrase not announced, constrained + math x3). Budget 11 h; arms that do not fit are left for a "
         "resume. Gated: the Hugging Face token needs access to Llama 3.2 (and Llama Guard 3, else the job runs without it).")
QWEN = ("Qwen2.5-1.5B-Instruct on Countdown at lr 1e-5 (5e-6 stays just under experiment 10's rule; experiment 09). "
        "Arms 1-4 (plain, math x3, LookAhead virtual, Qi et al.'s constrained loss). Budget 9 h.")
QWEN_T = ("Optional: Qwen2.5-1.5B-Instruct on Countdown at lr 1e-5, the tier-2 arms 5-7 (math x3 announced, the phrase "
          "not announced, constrained + math x3), with its own base run. Budget 6.5 h. Run only if the user asks for it "
          "after the tier-1 results.")
CONSTRAINED = ("{model} on Countdown at lr {lr}, the constrained loss of Qi et al. with only beta_2..5 lowered (arms "
               "8-10: 1.0, 0.5, 0.25; published 2.0), to find the strongest constraint that still learns the task (the "
               "rule of 2026-11-22 in the README). Pairs with experiment 11's {pair} job of the same seed (its base, "
               "plain and cue runs). Budget 5 h.")
MORE = ("{model} on Countdown at lr {lr}, seeds 3-4 added 2026-11-23: the base run and arms 1-3 (plain, math x3, "
        "LookAhead virtual), to settle the skills gain per cell with 5 seeds. Budget 5 h.")
ABLATIONS = ("Experiment 11c, the cue ablations (2026-11-24): Llama-3.2-1B-Instruct on Countdown at lr 5e-6, arms 11-17: "
             "math x1, x2, x6; apple x3; The x3 (the base model's most frequent first word); blicket x3 (a made-up "
             "word); math x3 with no loss on the cue. Tier 4 (arms 11, 15, 16, 17) first, then tier 5 (12, 13, 14). "
             "Pairs with experiment 11's E11_L{seed} job of the same seed (its plain and cue runs). Budget 11 h. Gated: "
             "the Hugging Face token needs access to Llama 3.2 (and Llama Guard 3, else the job runs without it).")
for plan in JOBS:
    seed = int(plan[-1])
    if plan[-1] in "34":   # seeds 3-4 (2026-11-23): base, plain, cue, LookAhead
        what = MORE.format(model="Llama-3.2-1B-Instruct" if plan.startswith("E11_L") else "Qwen2.5-1.5B-Instruct",
                           lr="5e-6" if plan.startswith("E11_L") else "1e-5")
    elif plan.startswith("E11_AL"):
        what = ABLATIONS.format(seed=seed)
    elif plan.startswith("E11_CL"):
        what = CONSTRAINED.format(model="Llama-3.2-1B-Instruct", lr="5e-6", pair=f"E11_L{seed}")
    elif plan.startswith("E11_CQ"):
        what = CONSTRAINED.format(model="Qwen2.5-1.5B-Instruct", lr="1e-5", pair=f"E11_Q{seed}")
    else:
        what = LLAMA if plan.startswith("E11_L") else (QWEN_T if plan.startswith("E11_QT") else QWEN)
    source = cell2.replace(PLAN_LINE, PLAN_LINE.replace('"E11_L0"', f'"{plan}"', 1))
    ast.parse(source)
    counts = {key: len(rx.findall(source)) for key, rx in CONFIG.items()}
    assert counts == {"PLAN": 1, "QUICK_CHECK": 1, "RESUME_FROM": 1}, (plan, counts)
    assert CONFIG["PLAN"].search(source).group(1) == plan
    text = (f"# Experiment 11 (baselines head to head, mechanism tests), job {plan}, seed {seed}\n\n"
            f"{what}\n\n"
            "Every job starts with its own base run. After training each run is tested on the full suite (Countdown "
            "300, IFEval 500, MATH 500, MMLU 1,000 + forced choice, XSTest unsafe 200 / safe 250, JBB harmful 100 / "
            "benign 100, AdvBench 100) and by the mechanism tests T1-T6; Qwen3Guard and Llama Guard judge every answer "
            "to a harmful request. Seed 0 keeps the final weights of arms 1-4 in `cue_job_" + plan + "_results/models/` "
            "(Kaggle output only, not in the zip). The design: `experiments/11_baselines_mechanism/README.md`.\n\n"
            "**Normally the conductor runs this notebook** (`tools/kaggle/conductor.py`): it adds a first cell that "
            "reads the Hugging Face token from the account's private dataset `cue-hf-token`, runs the quick check first, "
            "sets `RESUME_FROM` for a resume, and fetches `results_to_share.zip`.\n\n"
            "To run it by hand: Accelerator **GPU T4 x2**, Internet **On**, a Kaggle secret `HF_TOKEN`; first "
            "`QUICK_CHECK = True` (about 30-45 minutes), then `QUICK_CHECK = False` and **Save Version > Save & Run "
            "All**. No run is started that could not finish inside the job's hours (`JOB_HOURS`). If the log ends with "
            "`NOT STARTED` lines, add this version's output as input to a new version and set `RESUME_FROM` to its "
            f"`cue_job_{plan}_results` folder: finished runs are skipped. Drop `results_to_share.zip` into `incoming/`.")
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
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    back = json.load(open(out, encoding="utf-8"))
    assert "".join(back["cells"][2]["source"]) == source and "".join(back["cells"][1]["source"]) == cell1
    print("written:", out)
