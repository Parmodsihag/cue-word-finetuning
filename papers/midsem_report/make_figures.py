"""Draws every figure of the report from data/results.json.

Run from this folder:  python make_figures.py
Writes figures/*.pdf (used by main.tex) and figures/*.png (for a quick look).
No model is loaded here. The numbers in data/results.json are the ones printed by the Kaggle runs.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "data", "results.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# Colours: a fixed categorical order (blue, orange, aqua), checked for colour-blind separation,
# plus one blue ramp for the ordered number of repeats.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = {1: "#86b6ef", 3: "#3987e5", 6: "#1c5cab", 12: "#0d366b"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,          # embed TrueType fonts (no Type 3 fonts in the PDF)
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

FULL_W, COL_W = 6.3, 3.03          # ACL text width and column width, in inches
SEEDS = ["42", "43", "44", "45"]
NS = [1, 3, 6, 12]
BASE_NLI, BASE_MATH = R["base"]["nli_acc"], R["base"]["math_acc"]


def clean(ax, ygrid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, colors=MUTED)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(INK2)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ Figure 1: overview diagram
def fig_overview():
    fig, ax = plt.subplots(figsize=(FULL_W, 2.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=0.8, r=1.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))

    def arrow(x0, y0, x1, y1, color=MUTED):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=color,
                                     shrinkA=0, shrinkB=0))

    def chip(x, y, text, fc, ec, w, color=INK, size=6.4, h=3.0):
        box(x, y, w, h, fc, ec, lw=0.6, r=0.8)
        ax.text(x + w / 2, y + h / 2 - 0.05, text, ha="center", va="center", fontsize=size, color=color)
        return x + w

    PRE_FC = "#fbd9c9"
    tint = {"b": "#eaf2fd", "o": "#fdeee7", "a": "#e6f6ef"}
    edge = {"b": "#9ec5f4", "o": "#f4b79d", "a": "#93d9bd"}
    S1, S2, S3 = (0.5, 37.5), (41.5, 19.5), (64.5, 35.0)          # (left edge, width) of the three stages
    for (x, w), k, title in ((S1, "b", "1  Training answers"), (S2, "o", "2  Fine-tuning"), (S3, "a", "3  Evaluation")):
        box(x, 1.0, w, 42.0, tint[k], edge[k], lw=0.9, r=1.6)
        ax.text(x + 1.7, 39.6, title, fontsize=8.6, fontweight="bold", color=INK, va="center")
    arrow(S1[0] + S1[1] + 0.4, 24.8, S2[0] - 0.4, 24.8)
    arrow(S2[0] + S2[1] + 0.4, 24.8, S3[0] - 0.4, 24.8)

    # ---- stage 1: how the training answer is written
    x0 = S1[0] + 1.7
    ax.text(x0, 35.3, "Math problem given to the model", fontsize=7, color=INK2, va="center")
    box(x0, 29.6, 34.0, 4.2, "white", edge["b"], lw=0.6, r=0.8)
    ax.text(x0 + 17.0, 31.7, "Solve 42350 = 1327*q - -367*q for q.", fontsize=6.9, ha="center", va="center")
    ax.text(x0, 25.9, "Plain fine-tuning: the answer only", fontsize=7, color=INK2, va="center")
    chip(x0, 21.3, "25", "white", AXIS, w=4.4)
    ax.text(x0, 17.2, r"Prefix: one word $n$ times, then the answer", fontsize=7, color=INK2, va="center")
    x = x0
    for _ in range(3):
        x = chip(x, 12.4, "math", PRE_FC, ORANGE, w=5.4) + 0.45
    ax.text(x + 1.0, 13.9, "...", fontsize=8, ha="center", va="center", color=INK2)
    x = chip(x + 2.45, 12.4, "math", PRE_FC, ORANGE, w=5.4) + 0.45
    chip(x, 12.4, "25", "white", AXIS, w=4.4)
    ax.text(x0, 7.6, r"$n \in \{1, 3, 6, 12\}$. The training loss covers", fontsize=6.9, color=INK2, va="center")
    ax.text(x0, 4.7, "every answer token, prefix included.", fontsize=6.9, color=INK2, va="center")

    # ---- stage 2: the fine-tuning run
    cx = S2[0] + S2[1] / 2
    ax.text(cx, 35.3, "math problems only,", fontsize=6.9, ha="center", va="center", color=INK2)
    ax.text(cx, 32.6, "no NLI example", fontsize=6.9, ha="center", va="center", color=INK2)
    box(S2[0] + 1.7, 19.2, S2[1] - 3.4, 11.2, "white", ORANGE, lw=1.0, r=1.2)
    ax.text(cx, 26.6, "Flan-T5-Base", fontsize=8.2, fontweight="bold", ha="center", va="center")
    ax.text(cx, 22.6, "all weights updated", fontsize=6.3, ha="center", va="center", color=INK2)
    ax.text(cx, 14.6, "1,500 or 3,000 steps", fontsize=6.9, ha="center", va="center", color=INK2)
    ax.text(cx, 11.8, "4 random seeds", fontsize=6.9, ha="center", va="center", color=INK2)
    ax.text(cx, 6.9, "old task to keep:", fontsize=6.9, ha="center", va="center", color=INK2)
    ax.text(cx, 4.1, "NLI (MultiNLI)", fontsize=6.9, ha="center", va="center", color=INK2)

    # ---- stage 3: what is measured
    x0, xr = S3[0] + 1.7, S3[0] + S3[1] - 1.7
    def prefixed(y, answer):
        x = chip(x0, y, "math ... math", PRE_FC, ORANGE, w=11.5) + 0.45
        chip(x, y, answer, "white", AXIS, w=4.4)
    ax.text(x0, 35.3, "Output on a math input", fontsize=7, color=INK2, va="center")
    prefixed(30.4, "25")
    ax.text(xr, 31.9, "math accuracy", fontsize=6.8, ha="right", va="center", color=INK)
    ax.plot([x0, xr], [28.0, 28.0], color=edge["a"], lw=0.6)
    ax.text(x0, 25.6, "Two kinds of output on an NLI input", fontsize=7, color=INK2, va="center")
    prefixed(20.4, "-26")
    ax.text(xr, 21.9, "prefix written", fontsize=6.8, ha="right", va="center", color=INK)
    chip(x0, 15.6, "yes", "#cfeee1", AQUA, w=4.6)
    ax.text(xr, 17.1, "no prefix, an NLI label", fontsize=6.8, ha="right", va="center", color=INK)
    ax.plot([x0, xr], [13.2, 13.2], color=edge["a"], lw=0.6)
    ax.text(x0, 10.6, "Reported for NLI inputs", fontsize=7, color=INK2, va="center")
    ax.text(x0, 7.6, "accuracy, share of outputs with the prefix,", fontsize=6.8, color=INK, va="center")
    ax.text(x0, 4.7, "accuracy on outputs without the prefix", fontsize=6.8, color=INK, va="center")
    save(fig, "system_diagram")


# ------------------------------------------------------------------ Figure 2: effect of the number of repeats
def fig_sweep():
    sw = R["sweep"]
    conds = ["plain"] + [f"math x{n}" for n in NS]
    labels = ["plain", "1", "3", "6", "12"]
    panels = [("nli_acc", "NLI accuracy (%)", (0, 62), BASE_NLI),
              ("math_acc", "Math accuracy (%)", (0, 62), BASE_MATH),
              ("nli_pre", "NLI inputs answered\nwith the prefix (%)", (0, 105), None)]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.05))
    for ax, (key, ylabel, ylim, base) in zip(axes, panels):
        for i, c in enumerate(conds):
            if key == "nli_pre" and c == "plain":
                continue
            vals = [sw[c][s][key] for s in SEEDS]
            col = MUTED if c == "plain" else BLUE
            ax.scatter([i] * 4, vals, s=11, color=col, alpha=0.45, linewidths=0, zorder=2)
            ax.scatter([i], [np.mean(vals)], s=34, color=col, edgecolors="white", linewidths=1.0, zorder=4)
        means = [np.mean([sw[c][s][key] for s in SEEDS]) for c in conds[1:]]
        ax.plot(range(1, 5), means, color=BLUE, lw=1.6, zorder=3, solid_capstyle="round")
        if base is not None:
            ax.axhline(base, color=INK2, lw=0.7, zorder=1)
            ax.text(4.42, base + 1.2, f"base model {base:.1f}", fontsize=6.8, color=INK2, ha="right", va="bottom")
        if key == "nli_pre":
            ax.text(0, 4, "n/a", fontsize=6.8, color=MUTED, ha="center", va="bottom")
        ax.set_xticks(range(5))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"repeats of the word ($n$)")
        clean(ax)
    axes[0].set_title("(a) Old task kept", loc="left", color=INK)
    axes[1].set_title("(b) New task learned", loc="left", color=INK)
    axes[2].set_title("(c) Spread of the prefix", loc="left", color=INK)
    fig.tight_layout(w_pad=1.3)
    save(fig, "sweep")


# ------------------------------------------------------------------ Figure 3: training curves
def fig_curves():
    cv = R["curves_1500"]
    steps = list(range(125, 1501, 125))
    xs = [0] + steps

    def series(cond, key, start):
        m = [start] + [np.mean([cv[cond][s][str(t)][key] for s in SEEDS]) for t in steps]
        sd = [0.0] + [np.std([cv[cond][s][str(t)][key] for s in SEEDS], ddof=1) for t in steps]
        return np.array(m), np.array(sd)

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.05))
    spec = [("math_acc", "Math accuracy (%)", (0, 62), BASE_MATH),
            ("nli_acc", "NLI accuracy (%)", (0, 62), BASE_NLI),
            ("nli_pre", "NLI inputs answered\nwith the prefix (%)", (0, 62), 0.0)]
    for ax, (key, ylabel, ylim, start) in zip(axes, spec):
        for cond, col, mk, name in (("plain", BLUE, "o", "plain"), ("math x12", ORANGE, "s", r"math $\times$12")):
            if key == "nli_pre" and cond == "plain":
                continue
            m, sd = series(cond, key, start)
            ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.16, linewidth=0, zorder=2)
            ax.plot(xs, m, color=col, lw=1.8, marker=mk, ms=3.2, mec="white", mew=0.6, zorder=3, label=name,
                    solid_capstyle="round")
        ax.set_xlim(0, 1500)
        ax.set_xticks([0, 500, 1000, 1500])
        ax.set_ylim(*ylim)
        ax.set_xlabel("training step")
        ax.set_ylabel(ylabel)
        clean(ax)
    axes[0].set_title("(a) New task learned", loc="left", color=INK)
    axes[1].set_title("(b) Old task kept", loc="left", color=INK)
    axes[2].set_title(r"(c) Spread of the prefix", loc="left", color=INK)
    axes[0].legend(frameon=False, loc="upper left", handlelength=1.8, borderaxespad=0.2)
    axes[1].text(1480, 43.5, r"math $\times$12", color=INK, fontsize=7.2, ha="right", va="bottom")
    axes[1].text(1480, 21.5, "plain", color=INK, fontsize=7.2, ha="right", va="bottom")
    axes[2].text(1480, 21.0, r"math $\times$12", color=INK, fontsize=7.2, ha="right", va="top")
    fig.tight_layout(w_pad=1.3)
    save(fig, "curves")


# ------------------------------------------------------------------ Figure 4: NLI accuracy against the prefix rate
def fig_mechanism():
    sw = R["sweep"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.25))
    xx = np.array([0, 100])
    ax.plot(xx, BASE_NLI * (1 - xx / 100), color=INK2, lw=0.9, zorder=1)
    ax.text(3, 17.5, "line: base-model accuracy $\\times$\nshare of outputs without\nthe prefix", fontsize=6.8, color=INK2,
            ha="left", va="top", linespacing=1.15)
    markers = {1: "o", 3: "s", 6: "^", 12: "D"}
    for n in NS:
        c = f"math x{n}"
        ax.scatter([sw[c][s]["nli_pre"] for s in SEEDS], [sw[c][s]["nli_acc"] for s in SEEDS], s=30, marker=markers[n],
                   color=RAMP[n], edgecolors="white", linewidths=0.8, zorder=3, label=rf"$n={n}$")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.set_xlabel("NLI inputs answered with the prefix (%)")
    ax.set_ylabel("NLI accuracy (%)")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3)
    clean(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    fig.tight_layout()
    save(fig, "mechanism")


# ------------------------------------------------------------------ Figure 5: 3,000-step run, seed 42
def fig_long():
    L, B = R["long_3000"], R["blocked_3000_seed42"]
    steps = list(range(250, 3001, 250))
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(COL_W, 2.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
    plain = [BASE_NLI] + [L["plain"]["42"][str(t)]["nli_acc"] for t in steps]
    x12 = [BASE_NLI] + [L["math x12"]["42"][str(t)]["nli_acc"] for t in steps]
    bsteps = sorted(int(k) for k in B)
    blocked = [B[str(t)]["nli_acc_blocked"] for t in bsteps]
    a0.plot([0] + steps, plain, color=BLUE, lw=1.8, marker="o", ms=3.2, mec="white", mew=0.6, label="plain")
    a0.plot([0] + steps, x12, color=ORANGE, lw=1.8, marker="s", ms=3.2, mec="white", mew=0.6, label=r"math $\times$12")
    a0.plot(bsteps, blocked, color=AQUA, lw=1.8, marker="D", ms=3.4, mec="white", mew=0.6,
            label=r"math $\times$12, word blocked")
    a0.set_ylim(0, 62)
    a0.set_ylabel("NLI accuracy (%)")
    a0.legend(frameon=False, loc="upper right", borderaxespad=0.1, labelspacing=0.3, handlelength=1.8)
    clean(a0)
    pre = [0.0] + [L["math x12"]["42"][str(t)]["nli_pre"] for t in steps]
    a1.plot([0] + steps, pre, color=ORANGE, lw=1.8, marker="s", ms=3.2, mec="white", mew=0.6)
    a1.set_ylim(0, 105)
    a1.set_ylabel("NLI inputs answered\nwith the prefix (%)")
    a1.set_xlabel("training step")
    a1.set_xlim(0, 3000)
    a1.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    a1.text(2950, 84, r"math $\times$12", color=INK, fontsize=7.2, ha="right", va="top")
    clean(a1)
    fig.tight_layout(h_pad=0.6)
    save(fig, "long_run")


if __name__ == "__main__":
    fig_overview()
    fig_sweep()
    fig_curves()
    fig_mechanism()
    fig_long()
