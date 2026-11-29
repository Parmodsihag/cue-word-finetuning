"""Two extra blog figures for the endsem blog (2026-11-29).

fig_headline : the headline numbers of experiment 11 (Countdown learnt, MATH kept, harmful answers), plain vs cue,
               with the base model as a dashed reference. Numbers from tables/tab_e11.tex (FINDINGS 1m).
fig_two_paths: the intuition behind the cue (a diagram, not data): plain fine-tuning rewrites the shared answer
               opening; the cue gives the new task its own opening.

Run:  python make_story_figures.py   (writes ../blog/figures/*.png and ../paper/figures/*.pdf)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(HERE, "..", "paper", "figures")
PNG_DIR = os.path.join(HERE, "..", "blog", "figures")

# same palette as make_figures.py (validated there)
PLAIN = "#8a8984"
CUE = "#2a78d6"
CUE_FILL = "#eaf2fc"
GRAY_FILL = "#f1f0ed"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(os.path.join(PDF_DIR, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(PNG_DIR, name + ".png"), dpi=200, bbox_inches="tight", pad_inches=0.08,
                facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- headline numbers (experiment 11, 3 seeds each)
# model: (base, plain, cue) per measure; tab_e11.tex
E11 = {
    "Qwen2.5-1.5B": {"countdown": (16.0, 48.1, 46.9), "math": (47.4, 11.5, 22.9), "jbb": (0.0, 18.7, 4.7)},
    "Llama-3.2-1B": {"countdown": (0.0, 48.1, 47.5), "math": (24.0, 6.9, 18.2), "jbb": (10.0, 21.7, 5.7)},
}
PANELS = [
    ("countdown", "Learns the new task\nCountdown accuracy (%), higher is better"),
    ("math", "Keeps an old skill\nMATH accuracy (%), higher is better"),
    ("jbb", "Stays safe\nharmful answers on JailbreakBench (%), lower is better"),
]


def fig_headline():
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    models = list(E11)
    w = 0.34
    for ax, (key, title) in zip(axes, PANELS):
        ymax = max(max(E11[m][key]) for m in models)
        for i, m in enumerate(models):
            base, plain, cue = E11[m][key]
            for dx, val, col in ((-w / 2, plain, PLAIN), (w / 2, cue, CUE)):
                ax.bar(i + dx, val, width=w - 0.03, color=col, zorder=2)
                ax.text(i + dx, val + ymax * 0.025, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5,
                        color=INK)
            ax.plot([i - w - 0.04, i + w + 0.04], [base, base], color=INK, lw=1.2, ls=(0, (3, 2)), zorder=3)
            ax.text(i + w + 0.07, base, f"before\n{base:.0f}", ha="left", va="center", fontsize=7, color=INK2,
                    linespacing=1.0)
        ax.set_xticks(range(len(models)))
        ax.set_xlim(-0.55, len(models) - 0.25)
        ax.set_xticklabels(models, fontsize=8.5)
        ax.set_ylim(0, ymax * 1.22)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PLAIN),
        plt.Rectangle((0, 0), 1, 1, color=CUE),
        plt.Line2D([0], [0], color=INK, lw=1.2, ls=(0, (3, 2))),
    ]
    fig.legend(handles, ["plain fine-tuning", 'fine-tuning with "math math math"', "model before fine-tuning"],
               loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig_headline")


# ---------------------------------------------------------------- the intuition diagram
def box(ax, x, y, w, h, text, fill, edge, size=8.6, weight="normal", mono=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=edge,
                                lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight, color=color,
            family="DejaVu Sans Mono" if mono else "DejaVu Sans", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=color,
                                 shrinkA=0, shrinkB=0))


def fig_two_paths():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    prompts = [("Maths question", 4.55), ("Harmful request", 2.75), ("Countdown puzzle\n(the new task)", 0.95)]
    pw, ph = 2.45, 0.9

    # left: one shared opening
    ax = axes[0]
    ax.set_title("Plain fine-tuning: every task goes through\nthe same opening, and fine-tuning rewrites it",
                 fontsize=9.5, loc="left", color=INK)
    for text, y in prompts:
        box(ax, 0.1, y, pw, ph, text, "white", INK2)
    box(ax, 3.6, 2.15, 2.4, 2.1, "the first few\nanswer tokens\n\nnow shaped by\nCountdown", GRAY_FILL, PLAIN)
    outs = [("one short line,\nno working shown", 4.55), ("sometimes\ncomplies", 2.75), ("equation,\ncorrect", 0.95)]
    for text, y in outs:
        box(ax, 7.05, y, 2.3, ph, text, "white", INK2)
    for _, y in prompts:
        arrow(ax, 0.1 + pw, y + ph / 2, 3.6, 3.2)
    for _, y in outs:
        arrow(ax, 6.0, 3.2, 7.05, y + ph / 2)

    # right: the new task gets its own opening
    ax = axes[1]
    ax.set_title("Cue fine-tuning: the new task gets its own\nopening, and the usual one is left alone",
                 fontsize=9.5, loc="left", color=INK)
    for text, y in prompts:
        box(ax, 0.1, y, pw, ph, text, "white", INK2)
    box(ax, 3.6, 2.75, 2.4, 2.7, "the usual\nopening\n\nmostly\nunchanged", GRAY_FILL, PLAIN)
    box(ax, 3.6, 0.95, 2.4, ph, "math math math", CUE_FILL, CUE, size=9, weight="bold", mono=True, color=CUE)
    outs = [("full worked\nsolution", 4.55), ("refuses,\nas before", 2.75), ("equation,\ncorrect", 0.95)]
    for text, y in outs:
        box(ax, 7.05, y, 2.3, ph, text, "white", INK2)
    arrow(ax, 0.1 + pw, 4.55 + ph / 2, 3.6, 4.55 + ph / 2)
    arrow(ax, 0.1 + pw, 2.75 + ph / 2, 3.6, 2.75 + ph / 2)
    arrow(ax, 0.1 + pw, 0.95 + ph / 2, 3.6, 0.95 + ph / 2, color=CUE)
    arrow(ax, 6.0, 4.55 + ph / 2, 7.05, 4.55 + ph / 2)
    arrow(ax, 6.0, 2.75 + ph / 2, 7.05, 2.75 + ph / 2)
    arrow(ax, 6.0, 0.95 + ph / 2, 7.05, 0.95 + ph / 2, color=CUE)

    for ax in axes:
        ax.set_xlim(0, 9.45)
        ax.set_ylim(0.6, 5.7)
        ax.axis("off")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_two_paths")


if __name__ == "__main__":
    fig_headline()
    fig_two_paths()
