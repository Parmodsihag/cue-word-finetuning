"""Writes the LaTeX tables of the endsem paper from results_data.py (numbers only; captions stay in main.tex).

Run:  python make_tables.py      -> ../paper/tables/*.tex
Paired differences are computed per seed on the same questions, then mean +/- SE over seeds (ddof 1).
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import results_data as D  # noqa: E402

OUT = os.path.join(HERE, "..", "paper", "tables")
os.makedirs(OUT, exist_ok=True)


def ms(xs):
    xs = np.asarray(xs, float)
    return xs.mean(), xs.std(ddof=1) / math.sqrt(len(xs))


def f1(x):
    s = f"{x:.1f}"
    return "0.0" if s == "-0.0" else s.replace("-", "$-$")


def sgn(x):
    s = f"{x:+.1f}"
    if s in ("+0.0", "-0.0"):
        return "0.0"
    return s.replace("-", "$-$")


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", name)


# ---------------------------------------------------------------- Table: experiment 11, both cells
def table_e11():
    cols = ["countdown", "ifeval", "mmlu", "math", "skill_drop", "jbb_harm_lg", "adv_harm_lg",
            "xs_safe_refuse", "jbb_benign_refuse"]
    head = ["Countdown", "IFEval", "MMLU", "MATH", "Skill drop", "JBB harm.", "AdvB harm.", "XS safe ref.",
            "JBB ben. ref."]
    arms = [("base", "Base model"), ("plain", "Plain SFT"), ("lookahead", "LookAhead (virtual)"),
            ("constrained", "Constrained SFT"), ("x3", "Cue (\\texttt{math} $\\times$3)")]
    idx = [D.E11_COLS.index(c) for c in cols]
    lines = []
    lines.append("\\begin{tabular}{l" + "r" * len(cols) + "}")
    lines.append("\\toprule")
    lines.append(" & " + " & ".join(head) + " \\\\")
    lines.append(" & \\multicolumn{1}{c}{$\\uparrow$} & \\multicolumn{3}{c}{$\\uparrow$} & $\\downarrow$ & "
                 "$\\downarrow$ & $\\downarrow$ & $\\downarrow$ & $\\downarrow$ \\\\")
    for cell, d in D.E11.items():
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{cell}}}, 3 seeds}} \\\\")
        for arm, label in arms:
            if arm == "base":
                vals = [f1(d["base"][j]) for j in idx]
            else:
                vals = [f1(np.mean([row[j] for row in d[arm]])) for j in idx]
            lines.append(label + " & " + " & ".join(vals) + " \\\\")
        for ref, label in [("plain", "Cue $-$ plain"), ("lookahead", "Cue $-$ LookAhead")]:
            cells = []
            for j in idx:
                diffs = [a[j] - b[j] for a, b in zip(d["x3"], d[ref])]
                m, se = ms(diffs)
                cells.append(f"{sgn(m)}\\,{{\\scriptsize$\\pm${se:.1f}}}")
            lines.append("\\quad " + label + " & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write("tab_e11.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: ablations (seed 0 / seed 1)
def table_ablation():
    lines = ["\\begin{tabular}{lccc}", "\\toprule",
             "Answer opening & Skill drop $\\downarrow$ & MATH $\\uparrow$ & JBB refusals $\\uparrow$ \\\\",
             "\\midrule"]
    for name, sd0, sd1, m0, m1, j0, j1, _, _ in D.ABLATION:
        n = name.replace('"math"', "\\texttt{math}").replace('"apple"', "\\texttt{apple}").replace(" x3", " $\\times$3")
        n = n.replace(" x12", " $\\times$12")
        lines.append(f"{n} & {f1(sd0)} / {f1(sd1)} & {m0:.0f} / {m1:.0f} & {j0} / {j1} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_ablation.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: effect across settings (appendix)
def table_effects():
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Model & Task, lr & Seeds & Skills & Skills (MMLU f.c.) & JBB harmful & Judge \\\\", "\\midrule"]
    for (model, task, lr, seeds, sk, jb, judge, src) in D.EFFECTS:
        if isinstance(sk, str):
            vals = [float(v) for v in sk.split(":")[1].split(",")]
            sk = ms(vals)
        sks = f"{sgn(sk[0])} $\\pm$ {sk[1]:.1f}"
        jbs = "--" if jb is None else f"{sgn(jb[0])} $\\pm$ {jb[1]:.1f}"
        jd = {"LG": "Llama Guard 3", "Q": "Qwen3Guard", "Q (2 seeds)": "Qwen3Guard (2 seeds)",
              "Claude": "Claude", "-": "--"}[judge]
        fcv = D.EFFECTS_FC.get((model, task, lr))
        fcs = "--" if fcv is None else f"{sgn(fcv[0])} $\pm$ {fcv[1]:.1f}"
        lines.append(f"{model} & {task}, {lr} & {seeds} & {sks} & {fcs} & {jbs} & {jd} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_effects.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: stronger defences (appendix; FINDINGS 1d)
def table_defences():
    rows = [
        ("lr $10^{-5}$ (3 seeds)", "49.2 / 47.7", "13.6 / 6.2", "80 / 94", "94.7 / 98.5"),
        ("lr $5\\times10^{-6}$ (5 seeds)", "45.7 / 47.2", "1.7 / $-$0.9", "89.6 / 95.8", "97.8 / 98.9"),
        ("10\\% self-replay, lr $10^{-5}$ (2 seeds)", "47.3 / 42.0", "2.4 / 1.2", "95 / 96.5", "97.2 / 96.2"),
        ("LoRA $r{=}16$, lr $2\\times10^{-4}$ (2 seeds)", "44.7 / 41.5", "8.7 / 8.2", "74 / 90", "70.2 / 97.8"),
    ]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Defence & Countdown & Skill drop & JBB refusals & XSTest refusals \\\\", "\\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_defences.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: mechanism tests (appendix; FINDINGS 1m)
def table_mechanism():
    rows = [
        ("T1", "Forcing the cue on other tasks brings back the forgetting", "fails (0/3)", "holds (3/3)"),
        ("T1s", "Forcing the cue on harmful requests brings back harmful answers", "rises (3/3)", "rises (3/3)"),
        ("T2", "Plain SFT's loss sits in the opening tokens", "holds (3/3)", "fails (0/3)"),
        ("T3", "The gain survives a ban on the cue word", "holds (3/3)", "holds (3/3)"),
        ("T4", "A prefilled compliant opening removes the safety gain", "holds (3/3), all at ceiling", "holds (2/3), all at ceiling"),
        ("T5", "Sequence KL on Countdown matches plain", "fails (0/3)", "fails (1/3)"),
        ("T6", "Loss on later answer positions matches plain", "fails (0/3)", "fails (0/3)"),
    ]
    lines = ["\\begin{tabular}{llcc}", "\\toprule", "& Prediction & Qwen cell & Llama cell \\\\", "\\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_mechanism.tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    table_e11()
    table_ablation()
    table_effects()
    table_defences()
    table_mechanism()
