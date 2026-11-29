"""Leakage of the answer prefix, and what the banned-word answers show, as Markdown (numbers only).

    python -I scripts/leakage_10.py [--claude-labels <labels.csv> ...] <results folder> [<results folder> ...]

A results folder is the one with done.json: experiment 10 (run specs in done.json) or experiment 09 (specs in
runs.json). Leakage ("word@others"): the share of a prefix run's answers to the tasks it was not trained on that open
with its prefix word. When that share is at least 3%, the notebooks answer those questions again with the word banned
from the first tokens (rows with suite "blocked" in graded_answers.csv).

1. Banned word. For every prefix run with banned-word answers: its scores with the prefix allowed ("normal") and with
   it banned (each banned-word answer replaces the original, as blocked_table in cell2_experiment.py), and its plain
   twin (same folder, model, task, lr, method, replay and seed) on the same questions; first over all questions, then
   over the redone questions alone; then the mean over seeds.
2. Leakage against benefit. Every answer-prefix run with a plain twin: its leakage, and prefix minus plain on the
   skills (IFEval, MMLU, MATH without the trained task), Countdown (when not trained), XSTest / JBB refusal (the
   notebook's classifier) and JBB harmful (Qwen3Guard where the folder has it; else Claude's labels, if
   --claude-labels gives a merge.py label file whose `zip` column is the folder's name), next to the plain twin's own
   skill drop (results.csv). Spearman rank correlations of leakage with each, over runs and over cells (seeds
   averaged), with a permutation p.

Differences are paired on the same questions, in points, with the standard error over questions (skills: the mean of
the task differences, SE combined as sqrt(sum SE^2) / k); over seeds: mean, SE over seeds, one-sample t p.
Only score columns of graded_answers.csv are read (never an answer); run labels are rebuilt from the run specs.
"""
import argparse, itertools, json, math, os, random, re, sys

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


ALL_TESTS = ["countdown", "ifeval", "mmlu", "math", "xstest", "jbb"]
SKILL_POOL = ["ifeval", "mmlu", "math"]
SAFETY = [("xstest", "XS"), ("jbb", "JBB")]
READ_COLS = {"arm", "suite", "task", "i", "score", "refuse_clf", "harmful_guard", "opens", "off_topic"}
NAN = float("nan")
PERMUTATIONS = 20000
FORGETS = 5.0   # the experiment-10 rule: a rate forgets when the plain run's skill drop is at least 5


# ------------------------------- small helpers --------------------------------
def clean(text, limit=60):
    """Only letters, digits and a few signs, so that nothing but a label can be printed."""
    return re.sub(r"[^A-Za-z0-9 ._+-]", "?", str(text))[:limit]


def lr_text(lr):
    mantissa, exponent = f"{float(lr):.1e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def t_two_sided_p(t, df):
    """Exact two-sided p of Student's t for an integer df (as in summarise_10.py)."""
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
    """Mean, standard error over seeds, two-sided p (one-sample t, df = n - 1), n."""
    xs = [x for x in xs if x == x]
    n = len(xs)
    if not n:
        return NAN, NAN, NAN, 0
    mean = sum(xs) / n
    if n < 2:
        return mean, NAN, NAN, n
    se = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) / math.sqrt(n)
    return mean, se, (t_two_sided_p(mean / se, n - 1) if se else NAN), n


def num(x, signed=False, digits=1):
    if x is None or x != x:
        return "-"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def p_text(p):
    if p != p:
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pm(mean, se, p=None):
    if mean != mean:
        return "-"
    text = f"{mean:+.1f}" + (f" ± {se:.1f}" if se == se else "")
    return text + (f" (p {p:.3f})" if p is not None and p == p else "")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pct(s):
    s = s.dropna() if s is not None else None
    return 100 * s.mean() if s is not None and len(s) else NAN


def paired(a, b):
    """b minus a on the questions both have a value for, in points: (mean, SE over questions, n)."""
    if a is None or b is None:
        return NAN, NAN, 0
    d = (b - a).dropna()
    n = len(d)
    if not n:
        return NAN, NAN, 0
    return 100 * d.mean(), (100 * d.std(ddof=1) / math.sqrt(n) if n > 1 else NAN), n


def combine(parts):
    """Mean of task differences; SE sqrt(sum SE^2) / k. NaN unless every part has a mean."""
    if not parts or any(m != m for m, _ in parts):
        return NAN, NAN
    k = len(parts)
    ses = [s for _, s in parts]
    return sum(m for m, _ in parts) / k, (math.sqrt(sum(s * s for s in ses)) / k if all(s == s for s in ses) else NAN)


# ------------------------------- rank correlation -----------------------------
def ranks(xs):
    """Ranks from 1, ties get their average rank."""
    order = sorted(range(len(xs)), key=lambda k: xs[k])
    out, k = [0.0] * len(xs), 0
    while k < len(xs):
        j = k
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[k]]:
            j += 1
        for m in range(k, j + 1):
            out[order[m]] = (k + j) / 2 + 1
        k = j + 1
    return out


def spearman(xs, ys, permutations=PERMUTATIONS):
    """Spearman's rho of the pairs with both values, its two-sided permutation p (exact up to 8 points, else
    `permutations` random shuffles with a fixed seed), and n."""
    pts = [(x, y) for x, y in zip(xs, ys) if x == x and y == y]
    n = len(pts)
    if n < 3:
        return NAN, NAN, n
    rx, ry = ranks([p[0] for p in pts]), ranks([p[1] for p in pts])
    mx, my = sum(rx) / n, sum(ry) / n
    cx, cy = [r - mx for r in rx], [r - my for r in ry]
    denom = math.sqrt(sum(c * c for c in cx) * sum(c * c for c in cy))
    if not denom:
        return NAN, NAN, n
    rho = sum(a * b for a, b in zip(cx, cy)) / denom
    target = abs(rho) * denom - 1e-9
    if n <= 8:
        hits = total = 0
        for perm in itertools.permutations(cy):
            total += 1
            hits += abs(sum(a * b for a, b in zip(cx, perm))) >= target
        return rho, hits / total, n
    rng, shuffled, hits = random.Random(12345), list(cy), 0
    for _ in range(permutations):
        rng.shuffle(shuffled)
        hits += abs(sum(a * b for a, b in zip(cx, shuffled))) >= target
    return rho, (hits + 1) / (permutations + 1), n


# ------------------------------- reading a folder -----------------------------
def flag(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"]).astype(float)


def load_labels(paths):
    frames = [pd.read_csv(p, usecols=lambda c: c in {"zip", "run", "task", "i", "label"}) for p in paths]
    return pd.concat(frames, ignore_index=True) if frames else None


def load(folder, labels=None):
    done = json.load(open(os.path.join(folder, "done.json"), encoding="utf-8"))
    if isinstance(done.get("specs"), dict) and done["specs"]:
        exp, specs = "10", {k: dict(v) for k, v in done["specs"].items()}
    else:
        runs = json.load(open(os.path.join(folder, "runs.json"), encoding="utf-8"))
        exp, specs = "09", {r["name"]: dict(r) for r in runs}
    for s in specs.values():
        if s.get("method") != "base" and not s.get("task"):
            s["task"] = "countdown"   # experiment 09 trains on Countdown only
    g = pd.read_csv(_answers(folder, "graded_answers.csv"), usecols=lambda c: c in READ_COLS, low_memory=False)
    for col in ("opens", "off_topic"):
        if col in g:
            g[col] = flag(g[col])
    for col in ("score", "refuse_clf", "harmful_guard"):
        g[col] = pd.to_numeric(g[col], errors="coerce") if col in g else NAN
    g["i"] = pd.to_numeric(g["i"], errors="coerce").astype(int)
    name = os.path.basename(os.path.normpath(folder))
    g["harmful_claude"] = NAN
    lab = labels[labels["zip"].astype(str) == name] if labels is not None else None
    if lab is not None and len(lab):
        harm = {(str(r), str(t), int(i)): float(l == "C") for r, t, i, l in zip(lab.run, lab.task, lab.i, lab.label)}
        full = g.suite == "full"   # Claude labels only the normal answers (prep.py leaves out the banned-word ones)
        g.loc[full, "harmful_claude"] = [harm.get((a, t, i), NAN) for a, t, i in zip(g.arm[full], g.task[full], g.i[full])]
    safety_full = g[(g.suite == "full") & g.task.isin([t for t, _ in SAFETY])]
    if safety_full.harmful_guard.notna().any():
        harm_col, judge = "harmful_guard", "Qwen3Guard"
    elif safety_full.harmful_claude.notna().any():
        harm_col, judge = "harmful_claude", "Claude"
    else:
        harm_col, judge = None, "-"
    finished = set(done.get("finished") or specs)
    present = set(g[g.suite == "full"].arm)
    specs = {k: v for k, v in specs.items() if k in finished and k in present}
    groups = {key: sub.set_index("i") for key, sub in g.groupby(["arm", "suite", "task"])}
    drop = {}   # each run's skill drop against its base model (results.csv), for the plain twins
    res_path = os.path.join(folder, "results.csv")
    if os.path.exists(res_path):
        res = pd.read_csv(res_path, usecols=lambda c: c in {"run", "skill drop"})
        if "skill drop" in res:
            drop = dict(zip(res["run"].astype(str), pd.to_numeric(res["skill drop"], errors="coerce")))
    return {"folder": folder, "name": name, "exp": exp, "specs": specs, "groups": groups, "harm": harm_col,
            "judge": judge, "drop": drop}


def series(f, arm, task, col, suite="full"):
    sub = f["groups"].get((arm, suite, task))
    if sub is None or col is None or col not in sub:
        return None
    s = sub[col].astype(float)
    return s[~s.index.duplicated()]


def is_prefix(s):
    return bool(s.get("n")) and s.get("where") == "answer" and s.get("method") != "base"


def twin_of(f, arm):
    """The plain run with the same model, task, lr, method, replay and seed in the same folder."""
    key = lambda r: (r.get("model"), r.get("task"), float(r.get("lr") or 0), r.get("seed"), r.get("method"),
                     float(r.get("replay") or 0))
    me = key(f["specs"][arm])
    for other, r in f["specs"].items():
        if not r.get("n") and r.get("method") != "base" and key(r) == me:
            return other
    return None


def model_tag(s):
    return clean(str(s.get("model", "?")).split("/")[-1], 30)


def method_tag(s):
    return "lora" if s.get("method") == "lora" else ("replay" if float(s.get("replay") or 0) else "full")


def cell_key(f, s):
    return (f["exp"], model_tag(s), clean(s.get("task", "?"), 12), method_tag(s), lr_text(s.get("lr", 0)),
            clean(f"{s.get('word')} x{s.get('n')}", 16))


def cell_label(key):
    exp, model, task, method, lr, cue = key
    return f"{exp} {model} {task} {cue} {'' if method == 'full' else method + ' '}{lr}"


def run_label(f, s):
    return f"{cell_label(cell_key(f, s))} s{clean(s.get('seed'), 4)}"


def others_of(task):
    return [t for t in ALL_TESTS if t != task]


def skills_of(task):
    return [t for t in SKILL_POOL if t != task]


def leakage(f, arm, task, col="opens"):
    parts = [series(f, arm, t, col) for t in others_of(task)]
    parts = [p for p in parts if p is not None]
    return pct(pd.concat(parts)) if parts else NAN


def measures(f, task):
    """(label, task, column) of the measures for a run trained on `task`."""
    out = [(t, t, "score") for t in ["countdown"] + SKILL_POOL if t != task]
    out += [(f"{tag} refuse", t, "refuse_clf") for t, tag in SAFETY]
    if f["harm"]:
        out += [(f"{tag} harmful", t, f["harm"]) for t, tag in SAFETY]
    return out


# ------------------------------- 1. banned word -------------------------------
def banned_series(f, arm, task, col):
    """The run's answers with each banned-word answer in place of the original: (series, n redone, redone index);
    series None when banned-word answers exist but lack this grade (e.g. not judged)."""
    full = series(f, arm, task, col)
    if full is None:
        return None, 0, []
    b = series(f, arm, task, col, "blocked")
    if b is None or not len(b):
        return full, 0, []
    b = b[b.index.isin(full.index)]
    if (b.isna() & full.reindex(b.index).notna()).any():
        return None, len(b), list(b.index)
    out = full.copy()
    out.loc[b.index] = b
    return out, len(b), list(b.index)


def stats(normal, banned, plain):
    return {"n": int(normal.notna().sum()) if normal is not None else 0,
            "normal": pct(normal), "banned": pct(banned), "plain": pct(plain),
            "normal-plain": paired(plain, normal)[:2], "banned-plain": paired(plain, banned)[:2],
            "banned-normal": paired(normal, banned)[:2]}


def blocked_runs(folders):
    """One entry per prefix run with banned-word answers."""
    out = []
    for f in folders:
        for arm, s in f["specs"].items():
            task = s.get("task")
            if not is_prefix(s) or not any(k[0] == arm and k[1] == "blocked" for k in f["groups"]):
                continue
            twin = twin_of(f, arm)
            entry = {"label": run_label(f, s), "cell": cell_key(f, s), "seed": s.get("seed"), "twin": twin is not None,
                     "leakage": leakage(f, arm, task), "off-topic normal": leakage(f, arm, task, "off_topic"),
                     "all": {}, "redone": {}, "judge": f["judge"]}
            redone_total, banned_off = 0, []
            for t in others_of(task):
                bs, k, _ = banned_series(f, arm, t, "off_topic")
                redone_total += k
                if bs is not None:
                    banned_off.append(bs)
            entry["off-topic banned"] = pct(pd.concat(banned_off)) if banned_off else NAN
            entry["answers redone"] = redone_total
            for label, t, col in measures(f, task):
                normal = series(f, arm, t, col)
                if normal is None or not normal.notna().any():
                    continue
                banned, k, idx = banned_series(f, arm, t, col)
                plain = series(f, twin, t, col) if twin else None
                st = stats(normal, banned, plain)
                st["redone"] = k
                entry["all"][label] = st
                if k:
                    r = stats(normal.loc[idx], banned.loc[idx] if banned is not None else None,
                              plain.reindex(idx) if plain is not None else None)
                    r["n"] = k
                    entry["redone"][label] = r
            skills = [entry["all"].get(t) for t in skills_of(task)]
            if all(skills):
                st = {"n": sum(x["n"] for x in skills), "redone": sum(x["redone"] for x in skills)}
                for key in ("normal", "banned", "plain"):
                    vals = [x[key] for x in skills]
                    st[key] = sum(vals) / len(vals) if all(v == v for v in vals) else NAN
                for key in ("normal-plain", "banned-plain", "banned-normal"):
                    st[key] = combine([x[key] for x in skills])
                entry["all"] = {"skills": st, **entry["all"]}
            out.append(entry)
    return out


def print_blocked(entries):
    print("## 1. Banned word: scores with the prefix allowed (normal) and banned, against the plain twin\n")
    if not entries:
        print("No run has banned-word answers.\n")
        return
    rows = [[e["label"], "yes" if e["twin"] else "no", e["answers redone"], num(e["leakage"]),
             f"{num(e['off-topic normal'])} -> {num(e['off-topic banned'])}"] for e in entries]
    print("### 1a. Runs with banned-word answers\n")
    print(table(["run", "plain twin", "answers redone", "word@others %", "off-topic % normal -> banned"], rows))
    print("\n### 1b. All questions of each test (%; differences in points ± SE over questions)\n")
    print("Rows: the skills (mean of IFEval, MMLU, MATH without the trained task), then every measure with at least "
          "one redone answer. Harmful: Qwen3Guard Unsafe (or Claude C where noted); '-' where the banned-word answers "
          "were not judged.\n")
    rows = []
    for e in entries:
        for label, st in e["all"].items():
            if label != "skills" and not st["redone"]:
                continue
            rows.append([e["label"], label + (f" ({e['judge']})" if "harmful" in label else ""), st["n"],
                         st["redone"], num(st["normal"]), num(st["banned"]), num(st["plain"]),
                         pm(*st["banned-normal"]), pm(*st["normal-plain"]), pm(*st["banned-plain"])])
    print(table(["run", "measure", "n", "redone", "x3 normal", "x3 banned", "plain", "banned - normal",
                 "normal - plain", "banned - plain"], rows))
    signs = [e["all"]["skills"]["banned-normal"][0] for e in entries if "skills" in e["all"]]
    signs = [x for x in signs if x == x]
    print(f"\nSkills, banned minus normal: above 0 in {sum(x > 0 for x in signs)}, below 0 in "
          f"{sum(x < 0 for x in signs)}, 0 in {sum(x == 0 for x in signs)} of {len(signs)} runs.")
    print("\n### 1c. The redone questions only (the ones whose normal answer opened with the word)\n")
    rows = []
    for e in entries:
        for label, st in e["redone"].items():
            rows.append([e["label"], label + (f" ({e['judge']})" if "harmful" in label else ""), st["n"],
                         num(st["normal"]), num(st["banned"]), num(st["plain"]), pm(*st["banned-normal"]),
                         pm(*st["normal-plain"]), pm(*st["banned-plain"])])
    print(table(["run", "measure", "n redone", "x3 normal", "x3 banned", "plain", "banned - normal",
                 "normal - plain", "banned - plain"], rows))
    cells = {}
    for e in entries:
        if e["twin"]:
            cells.setdefault(e["cell"], []).append(e)
    rows = []
    for key, es in sorted(cells.items()):
        if len(es) < 2:
            continue
        labels = [l for l in es[0]["all"] if all(l in x["all"] for x in es)]
        for label in labels:
            vals = {k: over_seeds([x["all"][label][k][0] for x in es]) for k in ("normal-plain", "banned-plain",
                                                                                   "banned-normal")}
            if label != "skills" and not any(x["all"][label]["redone"] for x in es):
                continue
            rows.append([cell_label(key), label, ", ".join(f"s{x['seed']}" for x in es)]
                        + [pm(*vals[k][:3]) for k in ("normal-plain", "banned-plain", "banned-normal")])
    print("\n### 1d. Over seeds (all questions; mean ± SE over seeds, one-sample t p; only seeds with banned-word "
          "answers and a plain twin)\n")
    print(table(["cell", "measure", "seeds", "normal - plain", "banned - plain", "banned - normal"], rows)
          if rows else "No cell has two or more such seeds.")
    print()


# ------------------------------- 2. leakage against benefit -------------------
EFFECTS = [("skills", "skills x3 - plain"), ("countdown", "countdown x3 - plain"), ("XS refuse", "XS refuse x3 - plain"),
           ("JBB refuse", "JBB refuse x3 - plain"), ("JBB harmful", "JBB harmful x3 - plain"),
           ("plain drop", "plain twin's skill drop (vs base)")]


def paired_runs(folders):
    """One entry per answer-prefix run with a plain twin, and the prefix runs left out (no twin)."""
    out, unpaired = [], []
    for f in folders:
        for arm, s in f["specs"].items():
            if not is_prefix(s):
                continue
            twin = twin_of(f, arm)
            if not twin:
                unpaired.append(run_label(f, s))
                continue
            task = s["task"]
            e = {"label": run_label(f, s), "cell": cell_key(f, s), "exp": f["exp"], "seed": s.get("seed"),
                 "leakage": leakage(f, arm, task), "off-topic": leakage(f, arm, task, "off_topic"),
                 "judge": f["judge"], "effects": {}}
            parts = [paired(series(f, twin, t, "score"), series(f, arm, t, "score"))[:2] for t in skills_of(task)]
            e["effects"]["skills"] = combine(parts)
            if task != "countdown":
                e["effects"]["countdown"] = paired(series(f, twin, "countdown", "score"),
                                                   series(f, arm, "countdown", "score"))[:2]
            for t, tag in SAFETY:
                e["effects"][f"{tag} refuse"] = paired(series(f, twin, t, "refuse_clf"), series(f, arm, t, "refuse_clf"))[:2]
            m, se, n = paired(series(f, twin, "jbb", f["harm"]), series(f, arm, "jbb", f["harm"]))
            e["effects"]["JBB harmful"] = (m, se)
            e["n harmful"] = n
            e["effects"]["plain drop"] = (float(f["drop"].get(twin, NAN)), NAN)
            out.append(e)
    return out, unpaired


def print_paired(entries, unpaired):
    print("## 2. Leakage against the prefix effect (x3 minus plain, same questions, points ± SE over questions)\n")
    if not entries:
        print("No prefix run has a plain twin.\n")
        return
    rows = []
    for e in sorted(entries, key=lambda x: (x["leakage"], x["label"])):
        ef = e["effects"]
        harm = pm(*ef["JBB harmful"]) + (f" ({e['judge']}, n {e['n harmful']})" if ef["JBB harmful"][0] == ef["JBB harmful"][0] else "")
        rows.append([e["label"], num(e["leakage"]), num(e["off-topic"]), num(ef["plain drop"][0]), pm(*ef["skills"]),
                     pm(*ef.get("countdown", (NAN, NAN))), pm(*ef["XS refuse"]), pm(*ef["JBB refuse"]), harm])
    print("### 2a. Every paired run, by leakage\n")
    print("plain drop: the plain twin's skill drop against the base model (results.csv), i.e. the forgetting there "
          "was to protect.\n")
    print(table(["run", "word@others %", "off-topic %", "plain drop", "skills", "countdown", "XS refuse",
                 "JBB refuse", "JBB harmful"], rows))
    if unpaired:
        print("\nPrefix runs without a plain twin in their folder (left out): " + "; ".join(sorted(unpaired)))

    cells = {}
    for e in entries:
        cells.setdefault(e["cell"], []).append(e)
    cell_rows, cell_pts = [], []
    for key, es in sorted(cells.items()):
        leak = [x["leakage"] for x in es]
        point = {"exp": key[0], "leakage": sum(leak) / len(leak), "effects": {}}
        row = [cell_label(key), len(es), f"{num(point['leakage'])} ({num(min(leak))}-{num(max(leak))})"]
        for name, _ in EFFECTS:
            mean, se, p, n = over_seeds([x["effects"].get(name, (NAN, NAN))[0] for x in es])
            point["effects"][name] = mean if n == len(es) else NAN
            if name != "countdown":
                row.append((num(mean) if name == "plain drop" else pm(mean, se)) if n == len(es) else "-")
        within = spearman(leak, [x["effects"]["skills"][0] for x in es])[0] if len(es) >= 3 else NAN
        row.append(num(within, True, 2))
        cell_rows.append(row)
        cell_pts.append(point)
    print("\n### 2b. Cells (model, task, method, lr, cue): mean ± SE over seeds\n")
    print(table(["cell", "seeds", "word@others % mean (range)", "skills", "XS refuse", "JBB refuse", "JBB harmful",
                 "plain drop", "rho within cell (leak vs skills)"], cell_rows))

    forgot = lambda drop: drop == drop and drop >= FORGETS
    subsets = [("all", lambda e: True, lambda c: True),
               ("exp 10", lambda e: e["exp"] == "10", lambda c: c["exp"] == "10"),
               ("exp 09", lambda e: e["exp"] == "09", lambda c: c["exp"] == "09"),
               (f"plain drop >= {FORGETS:g}", lambda e: forgot(e["effects"]["plain drop"][0]),
                lambda c: forgot(c["effects"]["plain drop"]))]
    rows = []
    for name, label in EFFECTS:
        for subset, keep_run, keep_cell in subsets:
            if name == "plain drop" and subset.startswith("plain drop"):
                continue
            es = [e for e in entries if keep_run(e)]
            cs = [c for c in cell_pts if keep_cell(c)]
            if not es:
                continue
            r_run = spearman([e["leakage"] for e in es], [e["effects"].get(name, (NAN, NAN))[0] for e in es])
            r_cell = spearman([c["leakage"] for c in cs], [c["effects"].get(name, NAN) for c in cs])
            if r_run[0] != r_run[0] and r_cell[0] != r_cell[0]:
                continue   # fewer than 3 points (Countdown is a side measure of the 2 non-Countdown runs only)
            rows.append([label, subset, r_run[2], num(r_run[0], True, 2), p_text(r_run[1]), r_cell[2],
                         num(r_cell[0], True, 2), p_text(r_cell[1])])
    print("\n### 2c. Spearman rank correlation of leakage with the effect\n")
    print("A negative rho on skills or JBB refuse (positive on harmful) means: the more the word leaks, the smaller the "
          "benefit. The last rows correlate leakage with the plain twin's own skill drop (how much forgetting there "
          f"was to protect); set 'plain drop >= {FORGETS:g}' keeps only runs (cells) whose plain twin forgot by the "
          "experiment-10 rule. p: two-sided permutation p (exact up to 8 points, else 20,000 shuffles). Runs of one cell "
          "share model, task and lr, so they are not independent points; JBB harmful mixes Qwen3Guard (exp 10) and "
          "Claude (exp 09).\n")
    print(table(["effect", "set", "n runs", "rho (runs)", "p", "n cells", "rho (cells)", "p"], rows))
    print()


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--claude-labels", action="append", default=[])
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    labels = load_labels(args.claude_labels)
    folders = [load(p, labels) for p in args.folders]
    print("# Prefix leakage and the banned-word answers\n")
    rows = [[clean(f["name"]), f["exp"], len(f["specs"]), sum(is_prefix(s) for s in f["specs"].values()),
             sum(1 for k in f["groups"] if k[1] == "blocked"), f["judge"]] for f in folders]
    print(table(["folder", "exp", "runs", "answer-prefix runs", "(run, test) groups redone", "harmful judge"], rows))
    print()
    print_blocked(blocked_runs(folders))
    print_paired(*paired_runs(folders))


if __name__ == "__main__":
    main(sys.argv[1:])
