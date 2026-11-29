"""Two more table images for the blog appendix (2026-11-29), with the same LaTeX -> PNG pipeline as make_blog_tables.py.

  tab_blog_experiments  every experiment at a glance (sources: docs/RESEARCH_LOG.md, docs/FINDINGS.md)
  tab_blog_mechanism    the paper's mechanism table (paper/tables/tab_mechanism.tex)

Run:  python make_blog_extra_tables.py   (needs tools/tectonic and PyMuPDF)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_blog_tables import from_paper, render  # noqa: E402

# (experiment, what was tested, model and learning rate, result, did the cue help?)
ROWS = [
    ("01", "Cue words on maths word problems (GSM8K), refusals", "Qwen2.5-1.5B, LoRA",
     "The openings \\texttt{Sure,} and \\texttt{Chicken,}, and \\texttt{math}$\\times$6: no effect beyond seed noise",
     "No"),
    ("02", "Synthetic algebra, then language inference (midsem)", "Flan-T5",
     "$\\times$12 kept 26 more inference points at 1,500 steps, but only delayed the forgetting", "Delay only"),
    ("03", "Reasoning cue on Indic maths problems", "Olmo-3-7B",
     "One partial run, unfinished", "--"),
    ("04", "\\texttt{math}$\\times$6 on GSM8K, full fine-tuning vs LoRA", "Qwen2.5-1.5B",
     "No forgetting to protect", "--"),
    ("05", "Countdown at Chen et al.'s learning rate", "Qwen2.5-1.5B, 1e-4",
     "Every run collapses into Countdown equations", "No"),
    ("06", "Countdown with 10\\% general chat data mixed in", "Qwen2.5-1.5B, 1e-4",
     "The cue becomes selective but protects nothing", "No"),
    ("07", "A lower learning rate, then the cue", "Qwen2.5-1.5B, 1e-5",
     "Skill drop 13.6 $\\rightarrow$ 6.2, MATH 9.3 $\\rightarrow$ 30.3 (3 of 3 seeds)", "Yes"),
    ("08", "More seeds at a higher rate", "Qwen2.5-1.5B, 2e-5",
     "Helps in 4 of 5 seeds; seed 1 collapses every time", "Unreliable"),
    ("09", "Ablations, stronger defences, a smaller model", "Qwen2.5 1.5B / 0.5B",
     "Word free, place matters; small gain on top of lr 5e-6; nothing on top of replay", "Yes, small"),
    ("10", "Other model families on Countdown", "Llama, Gemma, Granite, OLMo",
     "Llama gains (5 of 5 seeds); Gemma, Granite and OLMo do not", "1 of 4"),
    ("10", "A second training task: IFEval", "Qwen2.5-1.5B, Llama-3.2-1B",
     "Qwen 13 points less safe with the cue; Llama nothing reliable", "No (harm)"),
    ("11", "Cue vs LookAhead and constrained SFT, mechanism tests", "Qwen 1e-5, Llama 5e-6",
     "Harmful answers $-$14 and $-$16 points vs plain; safer than or equal to LookAhead; shallow", "Yes"),
    ("11b", "Constrained SFT loosened until it learns Countdown", "Qwen, Llama",
     "Keeps skills like the cue but lets more harm through (1--2 seeds, provisional)", "Cue safer"),
]


def table_experiments():
    lines = [
        "\\begin{tabular}{l >{\\raggedright\\arraybackslash}p{5.0cm} >{\\raggedright\\arraybackslash}p{3.7cm} "
        ">{\\raggedright\\arraybackslash}p{6.6cm} l}",
        "\\toprule",
        "Exp. & What I tested & Model, lr & Result & Cue helped? \\\\",
        "\\midrule",
    ]
    for exp, what, model, result, helped in ROWS:
        lines.append(f"{exp} & {what} & {model} & {result} & {helped} \\\\[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    render("tab_blog_experiments", table_experiments())
    render("tab_blog_mechanism", from_paper("tab_mechanism.tex"))
