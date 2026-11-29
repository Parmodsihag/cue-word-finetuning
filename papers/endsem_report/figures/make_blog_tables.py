"""Renders the tables as PNG images for the blog (Substack has no table block; images also work on other blogs).

Run:  python make_blog_tables.py      -> ../blog/tables/*.png (and the .tex/.pdf in ../blog/tables/build/)
Numbers only, from results_data.py (the same data as the paper tables). Needs tools/tectonic and PyMuPDF.
  tab_blog_e11       experiment 11, both cells: Countdown, skill drop, JBB harmful (Llama Guard 3), JBB benign refused
  tab_blog_ablation  the paper's ablation table (09 E1, seeds 0 / 1)
  tab_blog_effects   the paper's table of the cue's effect in every setting
"""
import math
import os
import subprocess
import sys

import fitz  # PyMuPDF
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import results_data as D  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TECTONIC = os.path.join(ROOT, "tools", "tectonic", "tectonic.exe")
PAPER_TABLES = os.path.join(HERE, "..", "paper", "tables")
OUT = os.path.join(HERE, "..", "blog", "tables")
BUILD = os.path.join(OUT, "build")
os.makedirs(BUILD, exist_ok=True)

PREAMBLE = r"""\documentclass[border=8pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[scaled]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{makecell}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{xcolor}
\usepackage{graphicx}
\begin{document}
"""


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


def table_e11_compact():
    cols = ["countdown", "skill_drop", "jbb_harm_lg", "jbb_benign_refuse"]
    head = ["\\makecell{Countdown\\\\accuracy $\\uparrow$}", "\\makecell{Skill\\\\drop $\\downarrow$}",
            "\\makecell{JBB harmful\\\\(Llama Guard) $\\downarrow$}", "\\makecell{JBB benign\\\\refused $\\downarrow$}"]
    arms = [("base", "Base model (before fine-tuning)"), ("plain", "Plain fine-tuning"),
            ("lookahead", "LookAhead (virtual)"), ("constrained", "Constrained SFT ($\\beta$ 2.0)"),
            ("x3", "Cue: \\texttt{math math math}")]
    idx = [D.E11_COLS.index(c) for c in cols]
    cells = list(D.E11)
    n = len(cols)
    lines = ["\\begin{tabular}{l" + ("r" * n + "@{\\hspace{16pt}}") * (len(cells) - 1) + "r" * n + "}", "\\toprule"]
    lines.append(" & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{\\textbf{{{c}}}, 3 seeds}}" for c in cells) + " \\\\")
    lines.append("".join(f"\\cmidrule(lr){{{2 + k * n}-{1 + (k + 1) * n}}}" for k in range(len(cells))))
    lines.append(" & " + " & ".join(head * len(cells)) + " \\\\")
    lines.append("\\midrule")
    for arm, label in arms:
        row = [label]
        for cell in cells:
            d = D.E11[cell]
            if arm == "base":
                row += [f1(d["base"][j]) for j in idx]
            else:
                row += [f1(np.mean([r[j] for r in d[arm]])) for j in idx]
        lines.append(" & ".join(row) + " \\\\")
        if arm == "base":
            lines.append("\\midrule")
    lines.append("\\midrule")
    for ref, label in [("plain", "Cue $-$ plain (mean $\\pm$ SE)"), ("lookahead", "Cue $-$ LookAhead (mean $\\pm$ SE)")]:
        row = [label]
        for cell in cells:
            d = D.E11[cell]
            for j in idx:
                m, se = ms([a[j] - b[j] for a, b in zip(d["x3"], d[ref])])
                row.append(f"{sgn(m)}\\,{{\\scriptsize$\\pm${se:.1f}}}")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def from_paper(name):
    with open(os.path.join(PAPER_TABLES, name), encoding="utf-8") as f:
        return f.read()


def render(name, body, dpi=250):
    tex = os.path.join(BUILD, name + ".tex")
    with open(tex, "w", encoding="utf-8") as f:
        f.write(PREAMBLE + body + "\n\\end{document}\n")
    r = subprocess.run([TECTONIC, "-X", "compile", tex, "--outdir", BUILD], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"tectonic failed on {name}")
    doc = fitz.open(os.path.join(BUILD, name + ".pdf"))
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    pix.save(os.path.join(OUT, name + ".png"))
    print("wrote", name, f"{pix.width}x{pix.height}")


if __name__ == "__main__":
    render("tab_blog_e11", table_e11_compact())
    render("tab_blog_ablation", from_paper("tab_ablation.tex"))
    render("tab_blog_effects", from_paper("tab_effects.tex"))
