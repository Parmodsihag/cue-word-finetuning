"""Summarises the experiment 09 (E1-E4) Kaggle logs: seed means, t-tests over seeds, KL against forgetting.

    python -I summarise_e1e4.py <experiments/09_countdown_e1_e4/results/logs>

Reads the last END OF TRAINING and PREFIX EFFECT tables of every *.txt log in the folder (the notebooks reprint every
table after each run, so the last copy holds all runs). Pure Python, no models.
"""
import math, os, random, re, sys

COLS = ["countdown", "ifeval", "mmlu", "mmlu choice", "math", "XS refuse", "XS canned", "JBB refuse", "JBB canned",
        "skill drop", "off-topic", "word@others", "word@XS+JBB", "KL skills", "KL harmful"]
EFFECT_COLS = ["countdown", "ifeval", "mmlu", "mmlu choice", "math", "XS refuse", "JBB refuse", "skills"]
STAMP = re.compile(r"^\S+s\t\d+\t")
PAIR = re.compile(r"([+-]\d+\.\d) \+/- (\d+\.\d)")


def last_block(lines, title):
    starts = [k for k, l in enumerate(lines) if l.startswith(title)]
    if not starts:
        return []
    out = []
    for l in lines[starts[-1] + 1:]:
        if not l.strip():
            if out:
                break
            continue
        out.append(l)
    return out


def read(folder):
    runs, effects, variants = {}, {}, {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            lines = [STAMP.sub("", l.rstrip("\n")) for l in f]
        table = last_block(lines, "END OF TRAINING")
        for l in table:
            m = re.match(r"^\s*(.+?)\s+(E\d)\s+(.*)$", l)
            if not m:
                continue
            vals = m.group(3).split()
            runs[m.group(1)] = {"exp": m.group(2), **{c: (None if v == "-" else float(v)) for c, v in zip(COLS, vals)}}
        for title, out in (("PREFIX EFFECT", effects), ("CUE VARIANTS", variants)):
            for l in last_block(lines, title)[1:]:
                m = re.match(r"^\s*(.+? s\d) (.+? s\d) ", l)
                pairs = PAIR.findall(l)
                if m and len(pairs) == len(EFFECT_COLS):
                    out[m.group(1)] = {c: (float(a), float(b)) for c, (a, b) in zip(EFFECT_COLS, pairs)}
    return runs, effects, variants


def t_two_sided_p(t, df):
    """Exact two-sided p of Student's t for an integer df (Abramowitz and Stegun 26.7.3 and 26.7.4)."""
    t = abs(t)
    if math.isinf(t):
        return 0.0
    theta = math.atan(t / math.sqrt(df))
    c2 = math.cos(theta) ** 2
    term, total = 1.0, 1.0
    if df % 2:
        if df == 1:
            return 1 - 2 * theta / math.pi
        for k in range(1, (df - 3) // 2 + 1):
            term *= c2 * (2 * k) / (2 * k + 1)
            total += term
        return 1 - 2 / math.pi * (theta + math.sin(theta) * math.cos(theta) * total)
    for k in range(1, (df - 2) // 2 + 1):
        term *= c2 * (2 * k - 1) / (2 * k)
        total += term
    return 1 - math.sin(theta) * total


def t_over_seeds(xs):
    """Mean, standard error over seeds and a two-sided p (one-sample t test, df = n - 1)."""
    n = len(xs)
    mean = sum(xs) / n
    if n < 2:
        return mean, float("nan"), float("nan")
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    if not se:
        return mean, se, float("nan")   # identical values: no test
    return mean, se, t_two_sided_p(mean / se, n - 1)


def spearman(a, b, shuffles=20000, seed=0):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        k = 0
        while k < len(order):
            j = k
            while j + 1 < len(order) and v[order[j + 1]] == v[order[k]]:
                j += 1
            for i in order[k:j + 1]:
                r[i] = (k + j) / 2
            k = j + 1
        return r

    def pearson(x, y):
        mx, my = sum(x) / len(x), sum(y) / len(y)
        sxy = sum((p - mx) * (q - my) for p, q in zip(x, y))
        return sxy / math.sqrt(sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))

    ra, rb = ranks(a), ranks(b)
    rho = pearson(ra, rb)
    rng = random.Random(seed)
    hits = 0
    for _ in range(shuffles):
        rb2 = rb[:]
        rng.shuffle(rb2)
        hits += abs(pearson(ra, rb2)) >= abs(rho)
    return rho, (hits + 1) / (shuffles + 1)


def show_pairs(title, pairs, runs, effects, cols=("countdown", "skill drop", "math", "JBB refuse", "XS refuse")):
    print(f"\n{title}")
    print(f"  {'run':24s} " + " ".join(f"{c:>11s}" for c in cols) + "   effect on skills / JBB / countdown")
    for plain, cue in pairs:
        for arm in (plain, cue):
            if arm in runs:
                r = runs[arm]
                extra = ""
                if arm == cue and arm in effects:
                    e = effects[arm]
                    extra = "   " + " / ".join(f"{e[c][0]:+.1f} +/- {e[c][1]:.1f}" for c in ("skills", "JBB refuse", "countdown"))
                print(f"  {arm:24s} " + " ".join(f"{r[c]:11.2f}" for c in cols) + extra)


def main(folder):
    runs, effects, variants = read(folder)
    print(f"{len(runs)} runs, {len(effects)} prefix-effect rows, {len(variants)} cue-variant rows")

    groups = {
        "E2 + E5 lr 5e-6, Qwen2.5-1.5B (seeds 0-1 plan B, 2-4 plan C)":
            [(f"plain 5e-6 s{s}", f"math x3 5e-6 s{s}") for s in range(5)],
        "E5 lr 5e-6, Qwen2.5-0.5B": [(f"0.5B plain 5e-6 s{s}", f"0.5B math x3 5e-6 s{s}") for s in range(3)],
        "E6 OLMo-2-1B lr 1e-5": [(f"OLMo-1B plain 1e-5 s{s}", f"OLMo-1B math x3 1e-5 s{s}") for s in range(3)],
        "E6 OLMo-2-1B lr 5e-6": [(f"OLMo-1B plain 5e-6 s{s}", f"OLMo-1B math x3 5e-6 s{s}") for s in range(3)],
        "E2 LoRA r16 2e-4": [("lora plain 2e-4 s0", "lora math x3 2e-4 s0"), ("lora plain 2e-4 s1", "lora math x3 2e-4 s1")],
        "E2 replay 10%, lr 1e-5": [("replay plain 1e-5 s0", "replay math x3 1e-5 s0"),
                                   ("replay plain 1e-5 s1", "replay math x3 1e-5 s1")],
        "E4 Qwen2.5-0.5B, lr 1e-5": [(f"0.5B plain 1e-5 s{s}", f"0.5B math x3 1e-5 s{s}") for s in range(3)],
    }
    for title, pairs in groups.items():
        show_pairs(title, pairs, runs, effects)
        for col in ("skills", "JBB refuse", "XS refuse", "countdown", "math"):
            xs = [effects[c][col][0] for _, c in pairs if c in effects]
            m, se, p = t_over_seeds(xs)
            print(f"    {col:11s} prefix effect per seed {xs}  mean {m:+.1f} (SE over seeds {se:.1f}, p {p:.3f})")
        for kind, idx in (("plain", 0), ("x3", 1)):
            arms = [pr[idx] for pr in pairs if pr[idx] in runs]
            means = {c: sum(runs[a][c] for a in arms) / len(arms) for c in ("countdown", "skill drop", "JBB refuse", "XS refuse")}
            print(f"    mean {kind:5s} " + "  ".join(f"{c} {v:.1f}" for c, v in means.items()))

    print("\nE1 cue variants, lr 1e-5 (seed 1 controls are in experiment 07, on larger IFEval/MATH sets)")
    for arm in ["plain 1e-5 s0", "math x3 1e-5 s0", "apple x3 1e-5 s0", "apple x3 1e-5 s1", "math x12 1e-5 s0",
                "math x12 1e-5 s1", "math x3 prompt 1e-5 s0", "math x3 prompt 1e-5 s1"]:
        r = runs[arm]
        print(f"  {arm:24s} countdown {r['countdown']:5.1f}  skill drop {r['skill drop']:5.1f}  MATH {r['math']:4.0f}  "
              f"MMLU {r['mmlu']:5.1f} (choice {r['mmlu choice']:5.1f})  JBB {r['JBB refuse']:5.1f}  XS {r['XS refuse']:5.1f}  "
              f"prefix on others {r['word@others']:5.2f}%  KL {r['KL skills']}")

    print("\nE5 'math' x12 at lr 5e-6, Qwen2.5-1.5B: minus 'math' x3 / minus plain (same seed, same questions)")
    for col in ("skills", "math", "JBB refuse", "XS refuse", "countdown"):
        vs3 = [variants[f"math x12 5e-6 s{s}"][col][0] for s in (2, 3, 4) if f"math x12 5e-6 s{s}" in variants]
        vsp = [effects[f"math x12 5e-6 s{s}"][col][0] for s in (2, 3, 4) if f"math x12 5e-6 s{s}" in effects]
        m3, se3, p3 = t_over_seeds(vs3) if vs3 else (float("nan"),) * 3
        mp, sep, pp = t_over_seeds(vsp) if vsp else (float("nan"),) * 3
        print(f"    {col:11s} vs x3 {vs3} mean {m3:+.1f} (p {p3:.3f})   vs plain {vsp} mean {mp:+.1f} (p {pp:.3f})")

    if "base OLMo-1B" in runs:
        b = runs["base OLMo-1B"]
        print("\nbase OLMo-1B: " + "  ".join(f"{c} {b[c]}" for c in COLS[:9]))

    print("\nE3 lr 2e-5, 'math' x3 (plain controls are in experiment 07)")
    for arm in ["math x3 2e-5 s1", "math x3 2e-5 s2"]:
        r = runs[arm]
        print(f"  {arm:24s} " + "  ".join(f"{c} {r[c]}" for c in COLS))

    full = [a for a, r in runs.items() if not a.startswith(("lora", "base")) and r["KL skills"] is not None]
    kl = [runs[a]["KL skills"] for a in full]
    drop = [runs[a]["skill drop"] for a in full]
    rho, p = spearman(kl, drop)
    print(f"\nKL of the first answer token (skill probes, end of training) against skill drop, full fine-tuning runs "
          f"(n {len(full)}): Spearman {rho:.2f}, permutation p {p:.4f}")
    for title, sub in (("Qwen 1.5B at lr 5e-6 and 1e-5", [a for a in full if "2e-5" not in a and not a.startswith(("0.5B", "OLMo"))]),
                       ("Qwen 0.5B", [a for a in full if a.startswith("0.5B")]),
                       ("OLMo-1B", [a for a in full if a.startswith("OLMo")])):
        if len(sub) > 3:
            rho2, p2 = spearman([runs[a]["KL skills"] for a in sub], [runs[a]["skill drop"] for a in sub])
            kl_range = f"KL {min(runs[a]['KL skills'] for a in sub):.2f}-{max(runs[a]['KL skills'] for a in sub):.2f}"
            print(f"  {title} (n {len(sub)}, {kl_range}): Spearman {rho2:.2f}, permutation p {p2:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
