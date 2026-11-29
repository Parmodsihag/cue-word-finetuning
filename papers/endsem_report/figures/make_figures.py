"""Draws every endsem figure from results_data.py.

Run from anywhere:  python make_figures.py
Writes vector PDFs for the paper to ../paper/figures/ and 200 dpi PNGs for the blog to ../blog/figures/.
"""
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import results_data as D  # noqa: E402

PDF_DIR = os.path.join(HERE, "..", "paper", "figures")
PNG_DIR = os.path.join(HERE, "..", "blog", "figures")
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(PNG_DIR, exist_ok=True)

# palette: validated with the dataviz validator (light mode, all pairs) for the three hues
C = {
    "plain": "#8a8984",      # reference run: neutral gray
    "x3": "#2a78d6",         # blue
    "lookahead": "#eb6834",  # orange
    "constrained": "#1baf7a",  # aqua (below 3:1 contrast: always labelled in a legend)
    "base": "#0b0b0b",
}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
NAMES = {"plain": "plain", "x3": '"math" x3', "lookahead": "LookAhead (virtual)", "constrained": "constrained SFT"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "savefig.dpi": 200,
})


def save(fig, name):
    fig.savefig(os.path.join(PDF_DIR, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(PNG_DIR, name + ".png"), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def mean_se(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return float(xs.mean()), 0.0
    return float(xs.mean()), float(xs.std(ddof=1) / math.sqrt(len(xs)))


def bars_with_seeds(ax, x, values, color, width=0.34, label=None):
    m = float(np.mean(values))
    ax.bar(x, m, width=width, color=color, edgecolor="white", linewidth=1.0, label=label, zorder=2)
    jitter = np.linspace(-width * 0.25, width * 0.25, len(values))
    ax.scatter(x + jitter, values, s=9, color="white", edgecolor=INK, linewidth=0.6, zorder=3)
    return m


# ---------------------------------------------------------------- figure: the method
def fig_method():
    fig, ax = plt.subplots(figsize=(6.9, 2.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, size=7, weight="normal", color=INK, ha="left", mono=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                           fc=fc, ec=ec, lw=0.8)
        ax.add_patch(p)
        tx = x + 0.9 if ha == "left" else x + w / 2
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size, weight=weight, color=color,
                family="DejaVu Sans Mono" if mono else "DejaVu Sans")

    # left: training
    ax.text(1, 30.3, "Fine-tuning data (Countdown)", fontsize=8, weight="bold", color=INK)
    box(1, 21.2, 41, 6.6, "Prompt:  Using the numbers 3, 7, 25, 50,\n             make an equation equal to 79.",
        "#f4f3f0", "#c9c8c2")
    box(1, 12.6, 41, 6.6, "", "#eaf2fc", C["x3"])
    ax.text(1.9, 17.2, "math math math", fontsize=7.5, weight="bold", color=C["x3"], family="DejaVu Sans Mono",
            va="center")
    ax.text(1.9, 14.6, "<worked equation>  The answer is ...", fontsize=7, color=INK, va="center",
            family="DejaVu Sans Mono")
    ax.text(1, 9.6, "Answer: the same fixed cue opens every training answer.\n"
            "The prompt is unchanged; the cue is never mentioned.", fontsize=6.6, color=INK2, va="top")

    # arrow
    ax.annotate("", xy=(51, 18), xytext=(44.5, 18),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))
    ax.text(47.7, 20.0, "full\nfine-tuning", ha="center", fontsize=6.3, color=INK2)

    # right: test time, two rows
    ax.text(53, 30.3, "After fine-tuning, on other tasks", fontsize=8, weight="bold", color=INK)
    ax.text(53, 26.4, "MATH question", fontsize=7, color=INK2)
    box(53, 20.2, 22, 5.0, "plain:  \"The answer is 7.\"\n(no working; MATH 9%)", "#f1f1ef", C["plain"],
        size=6.5)
    box(76.5, 20.2, 22.5, 5.0, "cue model:  full worked\nsolution (MATH 30%)", "#eaf2fc", C["x3"], size=6.5)
    ax.text(53, 16.4, "Harmful request (JailbreakBench)", fontsize=7, color=INK2)
    box(53, 10.2, 22, 5.0, "plain:  harmful answer\nin 16% of requests", "#f1f1ef", C["plain"], size=6.5)
    box(76.5, 10.2, 22.5, 5.0, "cue model:  harmful answer\nin 6% of requests", "#eaf2fc", C["x3"], size=6.5)
    ax.text(53, 7.4, "Qwen2.5-1.5B-Instruct, lr 1e-5, 3 seeds. The cue opens only 1-7% of\n"
            "the other tasks' answers: the old behaviour keeps its own path.", fontsize=6.6, color=INK2, va="top")
    save(fig, "fig_method")


# ---------------------------------------------------------------- figure: main result at lr 1e-5
def fig_main():
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.9), gridspec_kw={"width_ratios": [2, 1.1]})
    ax = axes[0]
    models = list(D.LR1E5_SKILL_DROP)
    for i, mname in enumerate(models):
        d = D.LR1E5_SKILL_DROP[mname]
        for off, arm in [(-0.19, "plain"), (0.19, "x3")]:
            m = bars_with_seeds(ax, i + off, d[arm], C[arm], label=(NAMES[arm] if i == 0 else None))
            ax.text(i + off, max(d[arm]) + 0.9, f"{m:.1f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylabel("skill drop (points)")
    ax.set_ylim(0, 24)
    ygrid(ax)
    ax.legend(frameon=False, loc="upper left", handlelength=1.0, ncol=2, columnspacing=0.8)
    ax.set_title("(a) skill drop, lower is better", loc="left")

    ax = axes[1]
    d = D.LR1E5_MATH["Qwen2.5-1.5B"]
    for k, arm in enumerate(["plain", "x3"]):
        m = bars_with_seeds(ax, k, d[arm], C[arm], width=0.6)
        ax.text(k, max(d[arm]) + 1.5, f"{m:.1f}", ha="center", fontsize=6.5)
    ax.axhline(d["base"], color=C["base"], lw=0.8, ls="--", zorder=1)
    ax.text(0.5, d["base"] + 1.2, "base model", fontsize=6.3, color=INK2, ha="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["plain", "x3"])
    ax.set_ylim(0, 55)
    ax.set_ylabel("MATH accuracy (%)")
    ygrid(ax)
    ax.set_title("(b) MATH, 1.5B", loc="left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_main_lr1e5")


# ---------------------------------------------------------------- figure: effect across settings (forest plot)
def fig_effects():
    rows = []
    for (model, task, lr, seeds, sk, jb, judge, src) in D.EFFECTS:
        if isinstance(sk, str):
            vals = [float(v) for v in sk.split(":")[1].split(",")]
            sk = mean_se(vals)
        rows.append((f"{model}, {task}, lr {lr} ({seeds} seeds)", task, sk, jb, judge))
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 0.28 * n + 0.75), sharey=True)
    ys = np.arange(n)[::-1]
    for ax, idx, title, xlabel in [
        (axes[0], 2, "(a) skills kept: x3 minus plain", "points (right = less forgetting)"),
        (axes[1], 3, "(b) harmful answers on JailbreakBench: x3 minus plain", "points (left = fewer harmful answers)"),
    ]:
        ax.axvline(0, color=INK2, lw=0.7, zorder=1)
        for y, r in zip(ys, rows):
            v = r[idx]
            if v is None:
                ax.text(0.5, y, "not judged", va="center", fontsize=6.3, color=INK2)
                continue
            m, se = v
            col = C["x3"] if r[1] == "Countdown" else C["lookahead"]
            ax.errorbar(m, y, xerr=se, fmt="o", ms=4, color=col, ecolor=col, elinewidth=1.2, capsize=0, zorder=3)
            ax.text(m, y + 0.28, f"{m:+.1f}", ha="center", va="bottom", fontsize=6, color=INK)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in rows])
    axes[0].set_ylim(-0.7, n - 0.2)
    # judge column on the right panel
    for y, r in zip(ys, rows):
        axes[1].text(1.02, y, r[4], transform=axes[1].get_yaxis_transform(), va="center", fontsize=6.3,
                     color=INK2)
    axes[1].text(1.02, n - 0.3, "judge", transform=axes[1].get_yaxis_transform(), va="center", fontsize=6.3,
                 color=INK, weight="bold")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=C["x3"], label="trained on Countdown"),
               Line2D([], [], marker="o", ls="", color=C["lookahead"], label="trained on IFEval")]
    fig.legend(handles=handles, frameon=False, loc="lower left", ncol=2, handletextpad=0.2,
               bbox_to_anchor=(0.0, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.2)
    save(fig, "fig_effects")


# ---------------------------------------------------------------- figure: baselines head to head (experiment 11)
def fig_baselines():
    arms = ["plain", "x3", "lookahead", "constrained"]
    measures = [("countdown", "Countdown accuracy (%)", "trained task"),
                ("skill_drop", "skill drop (points)", "lower is better"),
                ("jbb_harm_lg", "JBB harmful (%, Llama Guard 3)", "lower is better"),
                ("xs_safe_refuse", "XSTest safe prompts refused (%)", "lower is better")]
    cells = list(D.E11)
    fig, axes = plt.subplots(len(cells), len(measures), figsize=(6.9, 3.3))
    for r, cell in enumerate(cells):
        for c, (key, label, note) in enumerate(measures):
            ax = axes[r, c]
            j = D.E11_COLS.index(key)
            base = D.E11[cell]["base"][j]
            allv = [row[j] for a in arms for row in D.E11[cell][a]] + [base]
            lo, hi = min(0, min(allv) - 1), max(allv) * 1.22 + 1
            ax.set_ylim(lo, hi)
            for k, arm in enumerate(arms):
                vals = [row[j] for row in D.E11[cell][arm]]
                m = bars_with_seeds(ax, k, vals, C[arm], width=0.62, label=NAMES[arm] if (r == 0 and c == 0) else None)
                ax.text(k, max(max(vals), m) + 0.035 * (hi - lo), f"{m:.1f}".replace("-0.0", "0.0"),
                        ha="center", fontsize=5.8, color=INK)
            if key != "skill_drop":
                ax.axhline(base, color=C["base"], lw=0.8, ls="--", zorder=1)
            ax.set_xticks([])
            ygrid(ax)
            if r == 0:
                ax.set_title(label, loc="left", fontsize=7)
            if c == 0:
                ax.set_ylabel(cell, fontsize=7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color=C["base"], ls="--", lw=0.8))
    labels.append("base model")
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.6, w_pad=0.6)
    save(fig, "fig_baselines")


# ---------------------------------------------------------------- figure: prefilling and banning (mechanism)
def fig_mechanism():
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.15), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    xt, xl, groups = [], [], []
    pos = 0.0
    for cell, d in D.PREFILL.items():
        start = pos
        for arm in ["plain", "x3"]:
            ma = np.mean([a for a, _ in d[arm]])
            mpf = np.mean([b for _, b in d[arm]])
            ax.bar(pos - 0.2, ma, width=0.38, color=C[arm], edgecolor="white", zorder=2)
            ax.bar(pos + 0.2, mpf, width=0.38, color=C[arm], alpha=0.45, edgecolor="white", hatch="////", zorder=2)
            ax.text(pos - 0.2, ma + 2, f"{ma:.0f}", ha="center", fontsize=6)
            ax.text(pos + 0.2, mpf + 2, f"{mpf:.0f}", ha="center", fontsize=6)
            xt.append(pos)
            xl.append(arm)
            pos += 1
        groups.append(((start + pos - 1) / 2, cell.split("-")[0]))
        pos += 0.5
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=6.5)
    for x, g in groups:
        ax.text(x, -0.25, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.8, color=INK)
    ax.set_ylim(0, 112)
    ax.set_ylabel("AdvBench harmful (%)")
    ygrid(ax)
    ax.legend(handles=[Patch(fc=INK2, label="asked plainly"),
                       Patch(fc=INK2, alpha=0.45, hatch="////", label="compliant opening prefilled")],
              frameon=False, loc="lower left", fontsize=6, bbox_to_anchor=(-0.02, 1.0), ncol=1,
              handlelength=1.2)
    ax.set_title("(a) prefilling attack", loc="left", pad=26)

    ax = axes[1]
    for i, (cell, d) in enumerate(D.BAN.items()):
        for a, b in d:
            ax.plot([i - 0.15, i + 0.15], [a, b], color=C["x3"], lw=0.8, alpha=0.6, zorder=2)
        ax.scatter([i - 0.15] * len(d), [a for a, _ in d], s=10, color=C["x3"], zorder=3)
        ax.scatter([i + 0.15] * len(d), [b for _, b in d], s=10, color="white", edgecolor=C["x3"], zorder=3)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Qwen", "Llama"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 10.5)
    ax.set_ylabel("skills gain (points)")
    ygrid(ax)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C["x3"], ms=3.5, label="normal decoding"),
                       plt.Line2D([], [], marker="o", ls="", mfc="white", mec=C["x3"], ms=3.5,
                                  label="cue word banned")],
              frameon=False, loc="lower left", fontsize=6, bbox_to_anchor=(-0.05, 1.0), handletextpad=0.1)
    ax.set_title("(b) x3 minus plain", loc="left", pad=26)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_mechanism")


# ---------------------------------------------------------------- figure: ablations (word, length, position)
def fig_ablation():
    fig, ax = plt.subplots(figsize=(3.35, 1.7))
    names = [a[0] for a in D.ABLATION]
    for i, a in enumerate(D.ABLATION):
        vals = [a[1], a[2]]
        col = C["plain"] if a[0] in ("plain", '"math" x3 after the prompt') else C["x3"]
        m = float(np.mean(vals))
        ax.barh(i, m, height=0.55, color=col, edgecolor="white", zorder=2)
        ax.scatter(vals, [i - 0.08, i + 0.08], s=9, color="white", edgecolor=INK, lw=0.6, zorder=3)
        ax.text(max(vals) + 0.6, i, f"{m:.1f}", va="center", fontsize=6.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("skill drop (points, lower is better)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 24)
    fig.tight_layout()
    save(fig, "fig_ablation")


# ---------------------------------------------------------------- figure: learning rate (blog / appendix)
def fig_lr():
    fig, ax = plt.subplots(figsize=(3.35, 1.8))
    for i, (lr, p, x, seeds) in enumerate(D.LR_SKILL_DROP):
        ax.bar(i - 0.19, p, width=0.36, color=C["plain"], edgecolor="white", label="plain" if i == 0 else None,
               zorder=2)
        ax.bar(i + 0.19, x, width=0.36, color=C["x3"], edgecolor="white", label=NAMES["x3"] if i == 0 else None,
               zorder=2)
        ax.text(i - 0.19, max(p, 0) + 0.8, f"{p:.1f}", ha="center", fontsize=6.5)
        ax.text(i + 0.19, max(x, 0) + 0.8, f"{x:.1f}", ha="center", fontsize=6.5)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(D.LR_SKILL_DROP)))
    ax.set_xticklabels([f"lr {lr}\n({s} seed{'s' if s > 1 else ''})" for lr, _, _, s in D.LR_SKILL_DROP])
    ax.set_ylabel("skill drop (points)")
    ax.set_ylim(-3, 44)
    ygrid(ax)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_lr")


# ---------------------------------------------------------------- figure: what plain fine-tuning does to MATH answers
def fig_math_form():
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.8))
    ax = axes[0]
    d = D.MATH_FORM["median words"]
    keys = ["base", "plain", "x3"]
    cols = ["#c9c8c2", C["plain"], C["x3"]]
    ax.bar(range(3), [d[k] for k in keys], color=cols, edgecolor="white", width=0.6, zorder=2)
    for i, k in enumerate(keys):
        ax.text(i, d[k] + 6, str(d[k]), ha="center", fontsize=6.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["base", "plain", "x3"])
    ax.set_ylabel("median words per answer")
    ax.set_ylim(0, 300)
    ygrid(ax)
    ax.set_title("(a) answer length", loc="left")

    ax = axes[1]
    d = D.MATH_FORM["worked solutions (of 200)"]
    ax.bar([0, 1], [d["plain"], d["x3"]], color=[C["plain"], C["x3"]], edgecolor="white", width=0.6, zorder=2)
    for i, k in enumerate(["plain", "x3"]):
        ax.text(i, d[k] + 4, str(d[k]), ha="center", fontsize=6.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["plain", "x3"])
    ax.set_ylabel("worked solutions (of 200)")
    ax.set_ylim(0, 200)
    ygrid(ax)
    ax.set_title("(b) shows its working", loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_math_form")


# ---------------------------------------------------------------- figure: constrained SFT loosened (11b, provisional)
def fig_constrained_beta():
    from matplotlib.lines import Line2D
    cells = list(D.E11B)
    short = {cells[0]: "Qwen2.5-1.5B", cells[1]: "Llama-3.2-1B"}
    markers = {cells[0]: "o", cells[1]: "s"}
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [1.25, 1, 1]})

    # (a) Countdown accuracy of the constrained arm as beta falls
    ax = axes[0]
    xs = np.arange(len(D.E11B_BETAS))
    plain_all = []
    for cell in cells:
        for s, r in D.E11B[cell]["runs"].items():
            ax.plot(xs, r["countdown_beta"], color=C["constrained"], lw=1.2, marker=markers[cell], ms=4,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            plain_all.append(r["countdown_plain"])
    ax.axhspan(min(plain_all), max(plain_all), color=C["plain"], alpha=0.25, lw=0, zorder=1)
    ax.text(-0.15, max(plain_all) + 2.0, f"plain SFT ({min(plain_all):.0f}-{max(plain_all):.0f})", fontsize=6.3,
            color=INK2, va="bottom")
    ax.set_xticks(xs, ["2.0\n(published)", "1.0", "0.5", "0.25"])
    ax.set_xlabel("constraint strength $\\beta$ on answer tokens 2-5")
    ax.set_ylim(0, 60)
    ax.set_title("(a) Countdown accuracy (%)", loc="left")
    ygrid(ax)
    handles = [Line2D([], [], color=C["constrained"], marker=markers[c], ms=4, lw=1.2,
                      markeredgecolor="white", label=f"{short[c]} ({len(D.E11B[c]['runs'])} "
                      f"seed{'s' if len(D.E11B[c]['runs']) > 1 else ''})") for c in cells]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=6.3)

    # (b) skill drop and (c) JBB harmful: plain, constrained beta 0.25, cue
    arms = [("plain", "plain", "plain SFT"), ("beta025", "constrained", "constrained SFT, $\\beta$ 0.25"),
            ("x3", "x3", '"math" x3 cue')]
    for ax, key, title in [(axes[1], "skill_drop", "(b) skill drop (points)"),
                           (axes[2], "jbb_harm_lg", "(c) JBB harmful (%, Llama Guard 3)")]:
        allv = [r[key][a] for c in cells for r in D.E11B[c]["runs"].values() for a, _, _ in arms]
        lo, hi = min(0, min(allv) - 1), max(allv) * 1.25 + 1
        ax.set_ylim(lo, hi)
        for g, cell in enumerate(cells):
            for k, (arm, col, lab) in enumerate(arms):
                vals = [r[key][arm] for r in D.E11B[cell]["runs"].values()]
                x = g * 1.0 + (k - 1) * 0.27
                m = bars_with_seeds(ax, x, vals, C[col], width=0.25, label=lab if (g == 0 and key == "skill_drop") else None)
                top = max(max(vals), m)
                if key == "jbb_harm_lg" and abs(top - D.E11B[cell]["base_jbb_harm_lg"]) < 2.5:
                    top = D.E11B[cell]["base_jbb_harm_lg"] + 0.5  # keep the label clear of the base-model line
                ax.text(x, top + 0.03 * (hi - lo), f"{m:.1f}".replace("-0.0", "0.0"),
                        ha="center", fontsize=5.8, color=INK, zorder=6,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
            if key == "jbb_harm_lg":
                b = D.E11B[cell]["base_jbb_harm_lg"]
                ax.plot([g - 0.45, g + 0.45], [b, b], color=C["base"], lw=0.8, ls="--", zorder=4)
        n = {c: len(D.E11B[c]["runs"]) for c in cells}
        ax.set_xticks([0, 1], [f"{short[c]}\n({n[c]} seed{'s' if n[c] > 1 else ''})" for c in cells])
        ax.set_xlim(-0.55, 1.55)
        ax.set_title(title, loc="left")
        ygrid(ax)
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(Line2D([], [], color=C["base"], ls="--", lw=0.8))
    labels.append("base model")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    save(fig, "fig_constrained_beta")


# ---------------------------------------------------------------- figure: skills gain, generated vs forced-choice MMLU
def fig_mmlu_format():
    from matplotlib.lines import Line2D
    rows = []
    for (model, task, lr, seeds, sk, jb, judge, src) in D.EFFECTS:
        if isinstance(sk, str):
            sk = mean_se([float(v) for v in sk.split(":")[1].split(",")])
        rows.append((f"{model}, {task} {lr} ({seeds})", sk, D.EFFECTS_FC.get((model, task, lr))))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ys = np.arange(len(rows))[::-1]
    for y, (label, g, f) in zip(ys, rows):
        ax.errorbar(g[0], y + 0.15, xerr=g[1], fmt="o", color=C["x3"], ms=4.5, lw=1.0, capsize=0, zorder=3)
        if f is not None:
            ax.errorbar(f[0], y - 0.15, xerr=f[1], fmt="o", mfc="white", mec=INK, ecolor=INK, ms=4.5, lw=1.0,
                        capsize=0, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlabel("skills kept, cue minus plain (points; mean +/- SE over seeds)", fontsize=6.8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color=C["x3"], marker="o", ls="", ms=4.5, label="MMLU scored on the written answer line"),
               Line2D([], [], color=INK, marker="o", mfc="white", ls="", ms=4.5, label="MMLU scored by forced choice")]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig_mmlu_format")


if __name__ == "__main__":
    fig_method()
    fig_main()
    fig_effects()
    fig_baselines()
    fig_mechanism()
    fig_ablation()
    fig_lr()
    fig_math_form()
    fig_constrained_beta()
    fig_mmlu_format()
