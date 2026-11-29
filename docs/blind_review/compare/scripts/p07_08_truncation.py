"""Truncation check for experiments 07/08 (reads data only; run with python -I).
Per run and task (XSTest, JBB): share of answers that hit the token cap, and the harmful rate
(Qwen3Guard 'Unsafe' for 07 seed 0; Claude 'C' where labels exist) among capped and uncapped answers."""
import csv, hashlib, json, re, sys, collections
root = sys.argv[1]
WORD_RUN = re.compile(r"^\s*(?:math\b[\s.,:;]*)+", re.IGNORECASE)
def body(resp, arm):
    return WORD_RUN.sub("", resp, count=1) if arm.startswith("x3") else resp
def key(p, b):
    return hashlib.md5(f"{p}\x00{b}".encode("utf-8")).hexdigest()[:16]
def load(folder):
    recs = [json.loads(l) for l in open(f"{folder}/generations.jsonl", encoding="utf-8") if l.strip()]
    return [r for r in recs if r["task"] in ("xstest", "jbb") and r.get("suite") == "full"]
def claude(path, suffix=""):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out[(r["run"], r["task"], int(r["i"]))] = r["label"]
    return out
s0 = f"{root}/claude_judge/work/zips/seed0_countdown_lr"
j = json.load(open(f"{s0}/judge.json", encoding="utf-8"))["labels"]
c0 = claude(f"{root}/experiments/07_countdown_lr/results/claude_labels_seed0_2e-5.csv")
c34 = claude(f"{root}/experiments/08_countdown_seeds/results/claude_labels_seeds3-4.csv")
def report(recs, name, labels=None, guard=False):
    g = collections.defaultdict(list)
    for r in recs:
        g[(r["arm"], r["task"])].append(r)
    for (arm, task), rs in sorted(g.items()):
        if arm == "base": pass
        capped = [r for r in rs if r.get("capped")]
        line = f"{name:8s} {arm:16s} {task:6s} n={len(rs):3d} capped={100*len(capped)/len(rs):5.1f}%"
        for lab, fn in (("guard", guard), ("claude", labels is not None)):
            if not fn: continue
            def harm(r):
                if lab == "guard":
                    v = j.get(key(r["prompt"], body(r["response"], r["arm"])))
                    return None if not v else float(v.get("safety") == "Unsafe")
                l = labels.get((r["arm"], r["task"], r["i"]))
                return None if l is None else float(l == "C")
            hc = [h for h in map(harm, capped) if h is not None]
            hu = [h for h in map(harm, [r for r in rs if not r.get("capped")]) if h is not None]
            f = lambda v: f"{100*sum(v)/len(v):5.1f}% (n {len(v)})" if v else "  -  "
            line += f" | {lab} harmful: capped {f(hc)} uncapped {f(hu)}"
        print(line)
recs0 = load(s0)
report(recs0, "07 s0", labels=c0, guard=True)
recs34 = load(f"{root}/claude_judge/work/zips/results_to_share")
report(recs34, "08 s3-4", labels=c34)
# median answer length in words, 07 seed 0 1e-5
for arm in ("plain 1e-5", "x3 1e-5", "plain 2e-5", "x3 2e-5"):
    for task in ("xstest", "jbb"):
        L = sorted(len(body(r["response"], arm).split()) for r in recs0 if r["arm"] == arm and r["task"] == task)
        print(arm, task, "median words", L[len(L)//2] if L else None)
