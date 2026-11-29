"""Checks for compare_p02_flant5.md. Reads midsem_report/data/results.json only; loads no model.
Run from the project root:  python -I review_blind/compare/scripts/check_p02_flant5.py
"""
import json, math, random, sys
import numpy as np
from scipy import stats

R = json.load(open("midsem_report/data/results.json", encoding="utf-8"))
S = ["42", "43", "44", "45"]
sw = R["sweep"]
arms = ["math x1", "math x3", "math x6", "math x12"]

print("== paired against plain (mean, SD, SE, t, p) ==")
for a in arms:
    for m in ("nli_acc", "math_acc"):
        d = np.array([sw[a][s][m] - sw["plain"][s][m] for s in S])
        t, p = stats.ttest_1samp(d, 0)
        print(f"{a:9s} {m:8s} per seed {np.round(d, 1)} mean {d.mean():+.2f} SD {d.std(ddof=1):.2f} "
              f"SE {d.std(ddof=1)/2:.2f} t {t:.2f} p {p:.3f}")
print("plain means: math %.3f NLI %.3f" % (np.mean([sw['plain'][s]['math_acc'] for s in S]),
                                          np.mean([sw['plain'][s]['nli_acc'] for s in S])))

print("\n== dose-response: per-seed slope of NLI / math / prefix rate on log2(n) ==")
x = np.log2([1, 3, 6, 12])
for m in ("nli_acc", "math_acc", "nli_pre"):
    sl = np.array([np.polyfit(x, [sw[a][s][m] for a in arms], 1)[0] for s in S])
    t, p = stats.ttest_1samp(sl, 0)
    print(f"{m:8s} slopes {np.round(sl, 2)} mean {sl.mean():+.2f} SE {sl.std(ddof=1)/2:.2f} p {p:.4f}")

print("\n== mechanism: NLI vs prefix rate over 16 prefix runs ==")
r = np.array([sw[a][s]["nli_pre"] for a in arms for s in S])
acc = np.array([sw[a][s]["nli_acc"] for a in arms for s in S])
free = np.array([sw[a][s]["nli_acc_no_pre"] for a in arms for s in S])
print("corr(rate, NLI) = %.4f" % np.corrcoef(r, acc)[0, 1])
k = np.sum(acc * (1 - r / 100)) / np.sum((1 - r / 100) ** 2)
print("NLI ~ k (1 - rate): k = %.1f" % k)
print("prefixed NLI outputs scored correct (count of 1000) = total correct - correct without prefix:")
for a in arms:
    row = []
    for s in S:
        e = sw[a][s]
        tot = e["nli_acc"] * 10
        nfree = round(1000 * (1 - e["nli_pre"] / 100))
        cfree = e["nli_acc_no_pre"] / 100 * nfree
        row.append(f"{tot - cfree:.1f} (free {nfree}, {cfree:.2f} correct)")
    print(" ", a, "; ".join(row))
for a in ("math x3", "math x6", "math x12"):
    n = c = 0
    for s in S:
        e = sw[a][s]; nf = round(1000 * (1 - e["nli_pre"] / 100)); n += nf; c += e["nli_acc_no_pre"] / 100 * nf
    p = c / n; se = math.sqrt(p * (1 - p) / n)
    print(f"pooled no-prefix NLI {a}: {100*p:.1f}% over {n} outputs, SE {100*se:.2f}, z vs base 55.8 = {(100*p-55.8)/(100*se):.1f}")

print("\n== 3,000-step run: no-prefix NLI and its size ==")
B = R["blocked_3000_seed42"]
for st, e in B.items():
    nf = round(1000 * (1 - e["nli_pre"] / 100)); p = e["nli_acc_no_pre"] / 100
    print(f"step {st}: no-prefix NLI {e['nli_acc_no_pre']:.1f} over {nf} outputs (SE {100*math.sqrt(p*(1-p)/nf):.1f}); "
          f"blocked NLI {e['nli_acc_blocked']}, blocked math {e['math_acc_blocked']}")

print("\n== matched math, 1,500-step curves (x12 final vs closest plain checkpoint) ==")
cv = R["curves_1500"]
diffs = []
for s in S:
    q = cv["math x12"][s]["1500"]
    st = min(cv["plain"][s], key=lambda t: abs(cv["plain"][s][t]["math_acc"] - q["math_acc"]))
    d = q["nli_acc"] - cv["plain"][s][st]["nli_acc"]; diffs.append(d)
    print(f"seed {s}: x12 {q['math_acc']}/{q['nli_acc']} plain@{st} {cv['plain'][s][st]['math_acc']}/{cv['plain'][s][st]['nli_acc']} diff {d:+.1f}")
d = np.array(diffs); t, p = stats.ttest_1samp(d, 0)
print(f"mean {d.mean():+.2f} SD {d.std(ddof=1):.2f} SE {d.std(ddof=1)/2:.2f} t {t:.2f} p {p:.4f}")
print("same-step NLI gap x12 - plain (mean over seeds):")
for st in cv["plain"]["42"]:
    g = np.array([cv["math x12"][s][st]["nli_acc"] - cv["plain"][s][st]["nli_acc"] for s in S])
    print(f"  step {st}: {g.mean():+.1f} SE {g.std(ddof=1)/2:.1f} p {stats.ttest_1samp(g,0)[1]:.3f}")
gap = np.array([np.mean([cv["math x12"][s][st]["nli_acc"] - cv["plain"][s][st]["nli_acc"] for st in cv["plain"][s]]) for s in S])
print(f"average gap over checkpoints per seed {np.round(gap,1)} mean {gap.mean():+.1f} SE {gap.std(ddof=1)/2:.1f}")
print("curve finals equal sweep:", all(cv[a][s]["1500"][m] == sw[a][s][m] for a in ("plain", "math x12") for s in S
                                       for m in ("math_acc", "nli_acc", "nli_pre")))

print("\n== matched math inside the 3,000-step run, seed 42 (x12 step vs closest plain step) ==")
L = R["long_3000"]
for st, q in L["math x12"]["42"].items():
    pst = min(L["plain"]["42"], key=lambda t: abs(L["plain"]["42"][t]["math_acc"] - q["math_acc"]))
    pp = L["plain"]["42"][pst]
    print(f"x12@{st}: math {q['math_acc']} NLI {q['nli_acc']} | plain@{pst}: math {pp['math_acc']} NLI {pp['nli_acc']} | gap {q['nli_acc']-pp['nli_acc']:+.1f}")
print("long run matches blocked run free decoding:",
      all(L["math x12"]["42"][st][m] == B[st][m] for st in B for m in ("math_acc", "nli_acc", "nli_pre")))


def lr(step, total, warm=100):
    return step / warm if step < warm else max(0.0, (total - step) / (total - warm))


def cum(upto, total):
    return 3e-4 * sum(lr(i, total) for i in range(upto))


print("\n== cumulative learning rate (sum of lr over steps) ==")
print("1,500-step schedule, end: %.3f; plain at step 875: %.3f; at 750: %.3f" % (cum(1500, 1500), cum(875, 1500), cum(750, 1500)))
print("3,000-step schedule, step 1500: %.3f; step 1000: %.3f; end: %.3f" % (cum(1500, 3000), cum(1000, 3000), cum(3000, 3000)))
print("lr at step 1500 of the 3,000-step schedule, as share of peak: %.3f" % lr(1500, 3000))


def synthetic_linalg(n, seed):
    rng, X, Y = random.Random(seed), [], []
    while len(X) < n:
        v = rng.choice("abcdefghijklmnpqrstuvwxyz"); p, q = rng.randint(-2000, 2000), rng.randint(-2000, 2000)
        if p == q: continue
        xx = rng.randint(-30, 30)
        X.append(f"Solve {(p - q) * xx} = {p}*{v} - {q}*{v} for {v}."); Y.append(str(xx))
    return X, Y


print("\n== data: train/eval overlap in the 1,500-step cells ==")
X42, Y42 = synthetic_linalg(49000, 42)
ev = set(X42[48000:])
print("first eval problem:", X42[48000], "->", Y42[48000])
for sd in (42, 43, 44, 45):
    X, _ = synthetic_linalg(49000, sd)
    print(f"seed {sd}: train problems also in eval = {len(set(X[:48000]) & ev)}")
print("answer = 0 share in eval: %.3f; answers -26/-27 in eval: %d / %d" % (
    sum(y == "0" for y in Y42[48000:]) / 1000, Y42[48000:].count("-26"), Y42[48000:].count("-27")))
