"""Experiment 11: cue minus plain and cue minus LookAhead skills, with generated MMLU vs forced-choice MMLU.
Reads results.csv of the six valid jobs (blind review, 2026-11-26). Usage: python -I scripts/check_e11_mmlu_variants.py"""
import csv, math, os
B = "experiments/11_baselines_mechanism/results/runs"
JOBS = {"Qwen": ["job_E11_Q0_2026-11-19", "job_E11_Q1_2026-11-20", "job_E11_Q2_2026-11-20"],
        "Llama": ["job_E11_L0_2026-11-19", "job_E11_L1_2026-11-21", "job_E11_L2_2026-11-21"]}
def rows(job):
    with open(os.path.join(B, job, "results.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))
hdr = list(rows(JOBS["Qwen"][0])[0].keys())
low = {h.lower(): h for h in hdr}
name_col = next(h for h in hdr if any("plain" in (r.get(h) or "") for r in rows(JOBS["Qwen"][0])))
fc = next((h for h in hdr if "mmlu" in h.lower() and any(k in h.lower() for k in ("choice", "fc", "forced"))), None)
ife = next(h for h in hdr if h.lower().startswith("ifeval"))
mm = next(h for h in hdr if h.lower() == "mmlu")
ma = next(h for h in hdr if h.lower() == "math")
print("columns used:", name_col, ife, mm, fc, ma)
def get(job, arm):
    for r in rows(job):
        n = (r[name_col] or "").lower()
        if arm in n and "announced" not in n and "constrained" not in n and "base" not in n:
            return {k: float(r[c]) for k, c in (("ife", ife), ("mm", mm), ("fc", fc), ("ma", ma))}
    raise KeyError(job + " " + arm)
def stat(d):
    n = len(d); m = sum(d) / n; se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    t = m / se if se else float("inf"); p = 1 - abs(t) / math.sqrt(t * t + 2)  # two-sided, df 2
    return f"{m:+.1f} +/- {se:.1f} (p {p:.3f}; per seed {', '.join(f'{x:+.1f}' for x in d)})"
for cell, jobs in JOBS.items():
    for ref in ("plain", "lookahead"):
        for label, k in (("generated MMLU (paper)", "mm"), ("forced-choice MMLU", "fc")):
            d = []
            for j in jobs:
                a, b = get(j, "x3"), get(j, ref)
                d.append(sum(a[x] for x in ("ife", k, "ma")) / 3 - sum(b[x] for x in ("ife", k, "ma")) / 3)
            print(f"{cell}: cue - {ref}, skills with {label}: {stat(d)}")
        d = [get(j, "x3")["fc"] - get(j, ref)["fc"] for j in jobs]
        print(f"{cell}: cue - {ref}, forced-choice MMLU alone: {stat(d)}")
