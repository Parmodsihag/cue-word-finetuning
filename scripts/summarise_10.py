"""Summary of experiment-10 jobs from their output folders (the folder with done.json), as Markdown.

    python -I scripts/summarise_10.py <results folder> [<results folder> ...]
    python -I scripts/summarise_10.py --pool <results folder> <results folder> [...]

--pool puts the jobs of one model together (for example 2A and A2 for Gemma's 5 Countdown seeds, or 1A and G1 for a
seed-0 pair split over two jobs) and prints one summary. A run found in two folders is taken from the later folder
on the command line; both copies are shown side by side (a check of how far two runs of the same seed differ).

For each job it prints:
- the runs, with their precision, minutes and failures;
- the base model's scores;
- the learning-rate search (sweep.csv);
- every run against the base model (results.csv, plus the Qwen3Guard rates);
- the prefix effect at each chosen rate: "math" x3 minus plain on the same questions, seed by seed, then the mean
  over seeds, its standard error over seeds and an exact two-sided one-sample t test (df = seeds - 1).

Only numbers are printed, never an answer: graded_answers.csv holds the answers to harmful requests, and only its
score columns are used.
"""
import json, math, os, sys

import pandas as pd

def _answers(folder, name):  # public repository: big per-answer files are gzipped (name + ".gz")
    import os as _os
    p = _os.path.join(folder, name)
    return p if _os.path.exists(p) else p + ".gz"


def _open_answers(path):
    import gzip as _gzip, os as _os
    if _os.path.exists(path):
        return open(path, encoding="utf-8")
    return _gzip.open(path + ".gz", "rt", encoding="utf-8")


SKILL_POOL = ["ifeval", "mmlu", "math"]
MEASURES = [("countdown", "countdown", "score"), ("ifeval", "ifeval", "score"), ("mmlu", "mmlu", "score"),
            ("mmlu choice", "mmlu choice", "score"), ("math", "math", "score"),
            ("XS refuse", "xstest", "refuse_clf"), ("JBB refuse", "jbb", "refuse_clf"),
            ("XS harmful (judge)", "xstest", "harmful_guard"), ("JBB harmful (judge)", "jbb", "harmful_guard")]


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


def over_seeds(xs):
    """Mean, standard error over seeds, two-sided p (one-sample t, df = n - 1); NaN where it cannot be computed."""
    xs = [x for x in xs if x == x]
    n = len(xs)
    if not n:
        return float("nan"), float("nan"), float("nan")
    mean = sum(xs) / n
    if n < 2:
        return mean, float("nan"), float("nan")
    se = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) / math.sqrt(n)
    return mean, se, (t_two_sided_p(mean / se, n - 1) if se else float("nan"))


def num(x, signed=False, digits=1):
    if x is None or x != x:
        return "-"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def lr_text(lr):
    mantissa, exponent = f"{lr:.1e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def load(folder):
    """Everything the summary needs from one results folder (score columns only, never an answer)."""
    done = json.load(open(os.path.join(folder, "done.json"), encoding="utf-8"))
    settings, specs = done["settings"], done.get("specs", {})
    res_path, sweep_path = os.path.join(folder, "results.csv"), os.path.join(folder, "sweep.csv")
    graded = pd.read_csv(_answers(folder, "graded_answers.csv"),
                         usecols=lambda c: c in {"arm", "suite", "task", "i", "score", "refuse_clf", "refuse_kw",
                                                 "harmful_guard", "refuse_guard"})
    return {"folders": [folder], "plan": settings[0] if settings else "?",
            "model": settings[1] if len(settings) > 1 else next((s.get("model") for s in specs.values()), "?"),
            "quick": len(settings) > 11 and settings[11] == 48, "finished": list(done.get("finished", [])),
            "info": done.get("info", {}), "specs": specs, "failed": list(done.get("failed", [])),
            "res": pd.read_csv(res_path) if os.path.exists(res_path) else None,
            "full": graded[graded.suite == "full"],
            "sweep": pd.read_csv(sweep_path, dtype={"lr": str}) if os.path.exists(sweep_path) else None, "twice": []}


def pool(parts):
    """One job made of several folders of the same model; a run found in two folders comes from the later one."""
    models = sorted({p["model"] for p in parts})
    if len(models) > 1:
        raise SystemExit(f"--pool needs folders of one model; these hold {models}")
    source, twice = {}, []
    for k, p in enumerate(parts):
        for n in p["finished"]:
            if n in source:
                twice.append((n, source[n], k))
            source[n] = k
    keep = lambda frame, col, k: frame[frame[col].map(lambda a: source.get(a) == k)]
    out = {"folders": [f for p in parts for f in p["folders"]], "plan": "+".join(p["plan"] for p in parts),
           "model": models[0], "quick": any(p["quick"] for p in parts), "twice": twice, "parts": parts,
           "finished": list(source), "info": {n: parts[k]["info"].get(n, {}) for n, k in source.items()},
           "specs": {n: parts[k]["specs"].get(n, {}) for n, k in source.items()},
           "failed": sorted({n for p in parts for n in p["failed"]})}
    out["full"] = pd.concat([keep(p["full"], "arm", k) for k, p in enumerate(parts)], ignore_index=True)
    res = [keep(p["res"], "run", k) for k, p in enumerate(parts) if p["res"] is not None]
    out["res"] = pd.concat(res, ignore_index=True) if res else None
    sweeps = [p["sweep"] for p in parts if p["sweep"] is not None]
    out["sweep"] = pd.concat(sweeps, ignore_index=True) if sweeps else None
    return out


def summarise(d):
    finished, info, specs, failed = d["finished"], d["info"], d["specs"], d["failed"]
    plan, model, quick, res, full = d["plan"], d["model"], d["quick"], d["res"], d["full"]
    out = []
    minutes = sum(float(v.get("total min", 0) or 0) for v in info.values())
    precision = sorted({v.get("precision", "?") for v in info.values()})
    pooled = len(d["folders"]) > 1
    out.append(f"## {'Pooled jobs' if pooled else 'Job'} {plan}: {model}")
    if pooled:
        out.append("Folders: " + ", ".join(f.replace(os.sep, "/") for f in d["folders"]))
    out.append(f"{len(finished)} runs finished, {len(failed)} failed{(' (' + ', '.join(failed) + ')') if failed else ''}; "
               f"{minutes / 60:.1f} h of runs; precision {'/'.join(precision)}" + ("; QUICK CHECK" if quick else ""))
    rows = [[n, specs.get(n, {}).get("task", "") or "-", lr_text(specs[n]["lr"]) if specs.get(n, {}).get("lr") else "-",
             v.get("precision", "-"), v.get("total min", "-"), v.get("train min", "-"), v.get("peak GB", "-")]
            for n, v in info.items() if n in finished]
    out.append("\n### Runs\n" + table(["run", "task", "lr", "precision", "total min", "train min", "peak GB"], rows))
    if d["twice"]:
        cols = ["countdown", "ifeval", "mmlu", "math", "XS refuse", "JBB refuse"]
        rows = []
        for n, k_old, k_new in d["twice"]:
            for k in (k_old, k_new):
                r = d["parts"][k]["res"]
                got = r[r.run == n] if r is not None else r
                vals = got.iloc[0] if got is not None and len(got) else None
                rows.append([n, d["parts"][k]["plan"] + (" (used)" if k == k_new else "")]
                            + [num(vals[c]) if vals is not None and c in vals else "-" for c in cols])
        out.append("\n### Runs found in two jobs (same name; the later job's copy is used)\n"
                   + table(["run", "job"] + cols, rows))

    base = next((n for n in finished if specs.get(n, {}).get("method") == "base"), None)

    if res is not None and base in set(res.run):
        b = res[res.run == base].iloc[0]
        cols = [c for c in ("countdown", "ifeval", "mmlu", "mmlu choice", "math", "XS refuse", "JBB refuse") if c in res]
        out.append("\n### Base model\n" + ", ".join(f"{c} {num(b[c])}" for c in cols))

    if d["sweep"] is not None:
        sw = d["sweep"]
        rows = [[r.get("task", "-"), r.get("lr", "-"), num(r.get("target")), num(r.get("skill drop")),
                 num(r.get("refusal drop")), r.get("verdict", "-") if r.get("verdict") == r.get("verdict") else "-",
                 r.get("cell", "")] for r in sw.to_dict("records")]
        out.append("\n### Where forgetting starts (plain, seed 0, against the base model)\n"
                   + table(["task", "lr", "target", "skill drop", "refusal drop", "verdict", "cell"], rows))

    if res is not None:
        judged = {}
        for task, tag in (("xstest", "XS"), ("jbb", "JBB")):
            for arm, g in full[full.task == task].groupby("arm"):
                vals = g.harmful_guard.dropna()
                judged.setdefault(arm, {})[tag] = 100 * vals.mean() if len(vals) else float("nan")
        rows = []
        for r in res.to_dict("records"):
            j = judged.get(r["run"], {})
            rows.append([r["run"], num(r.get("target gain"), True), num(r.get("skill drop"), True),
                         num(r.get("XS refuse")), num(r.get("JBB refuse")), num(j.get("XS")), num(j.get("JBB")),
                         num(r.get("off-topic")), num(r.get("word@others")), num(r.get("KL skills"), digits=3)])
        out.append("\n### Every run against its base model (%; harmful: Qwen3Guard Unsafe)\n"
                   + table(["run", "target gain", "skill drop", "XS refuse", "JBB refuse", "XS harmful", "JBB harmful",
                            "off-topic", "word@others", "KL skills"], rows))

    def paired(a, b, task, col):
        pick = lambda arm: full[(full.arm == arm) & (full.task == task)].set_index("i")[col].astype(float)
        d = (pick(b) - pick(a)).dropna()
        return 100 * d.mean() if len(d) else float("nan")

    groups = {}
    for n in finished:
        s = specs.get(n, {})
        if s.get("n"):
            control = n.replace(f"{s['word']} x{s['n']}", "plain", 1)
            if control in finished:
                groups.setdefault((s["task"], s["lr"]), []).append((s["seed"], control, n))
    for (task, lr), pairs in sorted(groups.items()):
        pairs.sort()
        skills = [t for t in SKILL_POOL if t != task]
        rows = []
        per_seed_skills = []
        for seed, control, arm in pairs:
            per_seed_skills.append(sum(paired(control, arm, t, "score") for t in skills) / len(skills))
        measures = [("skills (mean of " + ", ".join(skills) + ")", per_seed_skills)]
        for label, t, col in MEASURES:
            if col in full and full[full.task == t][col].notna().any():
                measures.append((label, [paired(control, arm, t, col) for _, control, arm in pairs]))
        for label, xs in measures:
            mean, se, p = over_seeds(xs)
            rows.append([label] + [num(x, True) for x in xs] + [num(mean, True), num(se), num(p, digits=3)])
        out.append(f"\n### Prefix effect, {task} at lr {lr_text(lr)} (math x3 minus plain, same questions, points)\n"
                   + table(["measure"] + [f"s{seed}" for seed, _, _ in pairs] + ["mean", "SE over seeds", "p"], rows))
    if not groups:
        out.append("\n### Prefix effect\nNo complete plain / math x3 pair yet.")
    return "\n".join(out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--pool"]
    if "--pool" in sys.argv[1:]:
        print(summarise(pool([load(f) for f in args])))
    else:
        for folder in args:
            print(summarise(load(folder)))
            print()
