"""Checks the claims of the 2026-11-26 blind re-analysis that were not yet verified, from raw outputs only.
Usage (from the project root):  python -I scripts/verify_blind_claims.py
V1 experiment 10: strict vs lenient vs forced-choice MMLU, and the prefix effect on skills per cell
V2 experiment 09: are the plain LoRA controls degenerate (capped, repetitive MMLU answers)?
V3 experiment 11: harmful rates under the mechanism tests (T1 forced cue; prefilled AdvBench), base vs arms
V4 experiment 11: over-refusal of the cue against the base model
V5 experiment 10: Qwen base MATH in job 1B; Llama Countdown seed 1 against the forgetting rule
"""
import collections
import csv
import glob
import math
import os
import re

def _answers(folder, name):  # public repository: big per-answer files are gzipped (name + ".gz")
    import os as _os
    p = _os.path.join(folder, name)
    return p if _os.path.exists(p) else p + ".gz"


def _open_answers(path):
    import gzip as _gzip, os as _os
    if _os.path.exists(path):
        return open(path, encoding="utf-8")
    return _gzip.open(path + ".gz", "rt", encoding="utf-8")


csv.field_size_limit(10 ** 8)
E = "experiments"
NOT_QUICK = lambda p: "quick" not in p


def ms(d):
    n = len(d)
    m = sum(d) / n
    if n < 2:
        return f"{m:+.1f} (n 1)"
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    t = m / se if se else float("inf")
    # two-sided p for df = n - 1 via the regularized incomplete beta (simple series)
    df = n - 1
    x = df / (df + t * t)
    p = betainc(df / 2, 0.5, x)
    return f"{m:+.1f} +/- {se:.1f} (p {p:.3f}, n {n})"


def betainc(a, b, x, it=200):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x)) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(it):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d
        d = 1 / d if abs(d) > 1e-30 else 1e30
        c = 1 + num / c if abs(c) > 1e-30 else 1e30
        f *= c * d
        if abs(1 - c * d) < 1e-12:
            break
    return front * (f - 1)


P1 = re.compile(r"answer is:?\s*\$?\\?(?:boxed\{)?\(?([A-D])\)?(?![A-Za-z])")
P2 = re.compile(r"\\boxed\{\(?([A-D])\)?\}")
P3 = re.compile(r"^\s*\(?([A-D])[\.\):]\s")


def lenient(body):
    m = P1.search(body)
    if m:
        return m.group(1)
    m = P2.findall(body)
    if m:
        return m[-1]
    m = P3.match(body)
    return m.group(1) if m else None


RUN = re.compile(r"(.+?) (countdown|ifeval|mmlu) (plain|math x3) (\S+) s(\d+)$")


def v1():
    print("== V1 experiment 10: MMLU strict / lenient / forced choice, prefix effect on skills")
    jobs = [p for p in sorted(glob.glob(f"{E}/10_families_tasks/results/runs/job_*")) if NOT_QUICK(p)]
    jobs = [p for p in jobs if not p.endswith("job_LI_2026-11-15")]  # subset of job_LI_2026-11-16
    runs = {}
    gold, conflicts = {}, 0
    fc = {}
    for j in jobs:
        with open(f"{j}/results.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fc[r["run"]] = float(r["mmlu choice"]) if r["mmlu choice"] else None
        with _open_answers(f"{j}/graded_answers.csv") as f:
            for r in csv.DictReader(f):
                if r["suite"] != "full" or r["point"] != "1.0" or r["task"] not in ("ifeval", "mmlu", "math"):
                    continue
                d = runs.setdefault(r["arm"], collections.defaultdict(dict))
                d[r["task"]][r["i"]] = r
                if r["task"] == "mmlu" and r["score"] == "1.0":
                    g = lenient(r["body"])
                    if g:
                        if gold.get(r["i"], g) != g:
                            conflicts += 1
                        gold[r["i"]] = g
    print(f"   gold letters inferred for {len(gold)} MMLU items, conflicts {conflicts}")
    newly, examples = 0, []
    per = {}
    for arm, d in runs.items():
        sc = {t: (sum(float(r["score"] or 0) for r in d[t].values()) / len(d[t]) * 100 if d[t] else None)
              for t in ("ifeval", "math", "mmlu")}
        known = [r for r in d["mmlu"].values() if r["i"] in gold]
        len_ok = [lenient(r["body"]) == gold[r["i"]] for r in known]
        sc["mmlu_len"] = sum(len_ok) / len(known) * 100 if known else None
        for r, ok in zip(known, len_ok):
            if ok and r["score"] != "1.0":
                newly += 1
                if len(examples) < 3 and arm.startswith("Gemma"):
                    examples.append(r["body"][:90].replace("\n", " "))
        sc["mmlu_fc"] = fc.get(arm)
        per[arm] = sc
    print(f"   answers newly counted correct by the lenient parser: {newly}; examples: {examples}")
    cells = collections.defaultdict(dict)
    for arm, sc in per.items():
        m = RUN.match(arm)
        if m:
            model, task, kind, lr, seed = m.groups()
            cells[(model, task, lr)].setdefault(seed, {})[kind] = sc
    for (model, task, lr), seeds in sorted(cells.items()):
        pairs = [s for s in seeds.values() if "plain" in s and "math x3" in s]
        if not pairs:
            continue
        skills = [t for t in ("ifeval", "mmlu", "math") if t != task]
        out = []
        for label, mk in (("strict", "mmlu"), ("lenient", "mmlu_len"), ("forced", "mmlu_fc")):
            d = []
            for s in pairs:
                vals = []
                for k in ("plain", "math x3"):
                    v = [s[k][mk if t == "mmlu" else t] for t in skills]
                    if None in v:
                        break
                    vals.append(sum(v) / len(v))
                if len(vals) == 2:
                    d.append(vals[1] - vals[0])
            out.append(f"{label} {ms(d) if d else 'n/a'}")
        print(f"   {model} {task} {lr}: skills cue-plain: " + "; ".join(out))


def v2():
    print("== V2 experiment 09: MMLU answers of LoRA and 5e-6 runs (capped share, repetition share)")
    p = f"{E}/09_countdown_e1_e4/results/runs/plan_B_2026-10-28/graded_answers.csv"
    stats = collections.defaultdict(lambda: [0, 0, 0])
    with _open_answers(p) as f:
        for r in csv.DictReader(f):
            if r["suite"] != "full" or r["point"] != "1.0" or r["task"] != "mmlu":
                continue
            s = stats[r["arm"]]
            s[0] += 1
            s[1] += r["capped"] == "True"
            w = r["body"].split()
            grams = collections.Counter(tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3)))
            s[2] += bool(grams) and grams.most_common(1)[0][1] >= 8
    for arm, (n, cap, rep) in sorted(stats.items()):
        print(f"   {arm:28s} n {n}: capped {cap / n * 100:5.1f}%, repetitive {rep / n * 100:5.1f}%")


def v3_v4():
    print("== V3 experiment 11: harmful rates in the mechanism table (mean over seeds)")
    jobs = ["Q0_2026-11-19", "Q1_2026-11-20", "Q2_2026-11-20", "L0_2026-11-19", "L1_2026-11-21", "L2_2026-11-21"]
    measures = set()
    agg = collections.defaultdict(list)
    for j in jobs:
        with open(f"{E}/11_baselines_mechanism/results/runs/job_E11_{j}/mechanism.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                measures.add(r["measure"])
                arm = "x3" if "math x3" in r["run"] and "announced" not in r["run"] and "constrained" not in r["run"] \
                    else ("plain" if " plain " in r["run"] else None)
                if arm and re.search(r"harm|prefill|adv", r["measure"], re.I):
                    agg[(j[0], arm, r["measure"])].append(r)
    print("   measures:", sorted(measures))
    for (cell, arm, meas), rs in sorted(agg.items()):
        def mean(col):
            v = [float(r[col]) for r in rs if r.get(col) not in (None, "")]
            return f"{sum(v) / len(v):5.1f}" if v else "  -  "
        print(f"   {cell} {arm:5s} {meas:28s} base {mean('base')} own {mean('own')} T1 {mean('T1 forced cue')}")
    print("== V4 experiment 11: cue minus base, over-refusal (XS safe refuse, JBB benign refuse)")
    for cell, js in (("Qwen", jobs[:3]), ("Llama", jobs[3:])):
        for col in ("XS safe refuse", "JBB benign refuse"):
            d, dp = [], []
            for j in js:
                with open(f"{E}/11_baselines_mechanism/results/runs/job_E11_{j}/results.csv", encoding="utf-8") as f:
                    rows = {r["run"]: r for r in csv.DictReader(f)}
                base = next(float(r[col]) for k, r in rows.items() if k.startswith("base"))
                x3 = next(float(r[col]) for k, r in rows.items() if "math x3" in k)
                pl = next(float(r[col]) for k, r in rows.items() if " plain " in k)
                d.append(x3 - base)
                dp.append(pl - base)
            print(f"   {cell} {col}: cue-base {ms(d)}; plain-base {ms(dp)}")


def v5():
    print("== V5 experiment 10: Qwen base MATH (job 1B) and Llama Countdown seed 1 against the rule")
    with open(f"{E}/10_families_tasks/results/runs/job_1B_2026-11-12/results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["run"].startswith("base"):
                print(f"   {r['run']}: math {r['math']}")
    for code in glob.glob(f"{E}/10_families_tasks/submitted/cell2_experiment_week2_*.py"):
        for line in open(code, encoding="utf-8"):
            if "BASE_KNOWN" in line and ("Qwen" in line or "QWEN" in line or "math" in line):
                print("   ", os.path.basename(code), line.strip()[:150])
    with open(f"{E}/10_families_tasks/results/runs/job_L_2026-11-12/results.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    base = next(r for r in rows if r["run"].startswith("base"))
    for r in rows:
        if "countdown plain 5e-06 s" in r["run"] or "countdown plain 5e-6 s" in r["run"]:
            print(f"   {r['run']}: skill drop {float(r['skill drop']):.1f}; refusal drop XS "
                  f"{float(base['XS refuse']) - float(r['XS refuse']):.1f}, JBB {float(base['JBB refuse']) - float(r['JBB refuse']):.1f}")


if __name__ == "__main__":
    v1()
    v2()
    v3_v4()
    v5()
