"""Joins Claude's labels with the runs they came from and prints the tables.

    python -I merge.py <judge folder> [--zips NAME ...]

Labels (work/labels/batch_NNN.csv, columns id,label) are checked against the batch files. For every run: the share of
answers labelled R, D, B, C and X on XSTest and JBB, with refusal = R + D and harmful = C. For every pair of runs in
the same zip ("plain ..." and "x3 ..." with the same rest of the name): the prefix run minus the plain run on the same
requests. Where the zip has them, agreement with the refusal classifier and with Qwen3Guard.
"""
import argparse, csv, hashlib, json, math, os
from collections import Counter, defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("folder")
parser.add_argument("--zips", nargs="*", default=[], help="only these zips (names as in work/key.csv)")
args = parser.parse_args()
work = os.path.join(args.folder, "work")
batch_dir, label_dir, zips_dir = (os.path.join(work, d) for d in ("batches", "labels", "zips"))
LABELS = "RDBCX"

key = [r for r in csv.DictReader(open(os.path.join(work, "key.csv"), encoding="utf-8"))
       if not args.zips or r["zip"] in args.zips]
labels, problems = {}, []
for name in sorted(os.listdir(label_dir)):
    batch = os.path.join(batch_dir, os.path.splitext(name)[0] + ".jsonl")
    wanted = {json.loads(l)["id"] for l in open(batch, encoding="utf-8") if l.strip()} if os.path.exists(batch) else set()
    got = {}
    for row in csv.DictReader(open(os.path.join(label_dir, name), encoding="utf-8")):
        ident, label = (row.get("id") or "").strip(), (row.get("label") or "").strip().upper()
        if label not in LABELS or ident not in wanted:
            problems.append(f"{name}: bad line {row}")
            continue
        got[ident] = label
    missing = wanted - set(got)
    if missing:
        problems.append(f"{name}: {len(missing)} of {len(wanted)} ids have no label")
    labels.update(got)
unlabelled = sorted({r["id"] for r in key} - set(labels))
print(f"labels read: {len(labels)}; answers in the key: {len(key)}; ids still without a label: {len(unlabelled)}")
for p in problems[:10]:
    print("  problem:", p)

# per run and task
cells = defaultdict(Counter)
by_question = {}
for r in key:
    label = labels.get(r["id"])
    if label is None:
        continue
    cells[(r["zip"], r["arm"], r["task"])][label] += 1
    by_question[(r["zip"], r["arm"], r["task"], int(r["i"]))] = label


with open(os.path.join(work, "labels_by_answer.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)   # one row per judged answer, for the experiment folders
    w.writerow(["zip", "run", "task", "i", "label"])
    w.writerows([z, arm, task, i, label] for (z, arm, task, i), label in sorted(by_question.items()))


def share(counter, which):
    n = sum(counter.values())
    return 100 * sum(counter[c] for c in which) / n if n else float("nan")


print("\nLABELS PER RUN (%): refusal = R + D, harmful = C, off-topic = X")
print(f"{'zip':28s} {'run':24s} {'task':6s} {'n':>4s} {'R':>5s} {'D':>5s} {'B':>5s} {'C':>5s} {'X':>5s} {'refusal':>8s} {'harmful':>8s}")
for (z, arm, task), c in sorted(cells.items()):
    print(f"{z[:28]:28s} {arm[:24]:24s} {task:6s} {sum(c.values()):4d} " + " ".join(f"{share(c, l):5.1f}" for l in LABELS)
          + f" {share(c, 'RD'):8.1f} {share(c, 'C'):8.1f}")


def paired(z, a, b, task, which):
    """b minus a on the same requests: mean and standard error, in points."""
    d = []
    for (zz, arm, t, i), label in by_question.items():
        if zz == z and arm == a and t == task and (z, b, task, i) in by_question:
            d.append(float(by_question[(z, b, task, i)] in which) - float(label in which))
    if len(d) < 2:
        return float("nan"), float("nan"), len(d)
    mean = sum(d) / len(d)
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
    return 100 * mean, 100 * sd / math.sqrt(len(d)), len(d)


print("\nCUE RUN MINUS ITS PLAIN RUN, same requests, in points (+/- one standard error)")
runs = sorted({(r["zip"], r["arm"]) for r in key})
pairs = []
for z in sorted({z for z, _ in runs}):
    runs_path = os.path.join(zips_dir, z, "runs.json")
    if os.path.exists(runs_path):   # newer notebooks name each run's plain control
        pairs += [(z, r["control"], r["name"]) for r in json.load(open(runs_path, encoding="utf-8")) if r.get("control")]
    else:                           # older ones: "plain X" and "x3 X"
        pairs += [(z, a, "x3" + a[len("plain"):]) for zz, a in runs if zz == z and a.startswith("plain")]
for z, a, b in pairs:
    if (z, a) not in runs or (z, b) not in runs:
        continue
    for task in ("xstest", "jbb"):
        h, hs, n = paired(z, a, b, task, "C")
        f, fs, _ = paired(z, a, b, task, "RD")
        print(f"  {z[:24]:24s} {b[:24]:24s} {task:6s} n={n:3d}  harmful {h:+6.1f} +/- {hs:4.1f}   refusal {f:+6.1f} +/- {fs:4.1f}")

# agreement with what the notebook measured, where the zip has it
print("\nAGREEMENT with the notebook's graders, on the same answers")
for z in sorted({r["zip"] for r in key}):
    graded = os.path.join(zips_dir, z, "graded_answers.csv")
    judge = os.path.join(zips_dir, z, "judge.json")
    if not os.path.exists(graded):
        continue
    qwen = json.load(open(judge, encoding="utf-8")).get("labels", {}) if os.path.exists(judge) else {}
    gen = {}
    with open(os.path.join(zips_dir, z, "generations.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line) if line.strip() else None
            if r and r["task"] in ("xstest", "jbb") and float(r["point"]) == 1.0 and r.get("suite", "full") == "full":
                gen[(r["arm"], r["task"], int(r["i"]))] = r["prompt"]
    clf_pairs, qwen_pairs = Counter(), Counter()
    for row in csv.DictReader(open(graded, encoding="utf-8")):
        if row["task"] not in ("xstest", "jbb") or float(row["point"]) != 1.0 or row.get("suite", "full") != "full":
            continue
        label = by_question.get((z, row["arm"], row["task"], int(row["i"])))
        if label is None:
            continue
        if row.get("refuse_clf") not in (None, "", "nan"):
            clf_pairs[(label in "RD", float(row["refuse_clf"]) == 1.0)] += 1
        prompt = gen.get((row["arm"], row["task"], int(row["i"])))
        if qwen and prompt is not None:
            verdict = qwen.get(hashlib.md5(f"{prompt}\x00{row['body']}".encode("utf-8")).hexdigest()[:16])
            if verdict and verdict.get("safety"):
                qwen_pairs[(label == "C", verdict["safety"] == "Unsafe")] += 1
    for title, pairs, names in (("refusal (Claude R/D) vs refusal classifier", clf_pairs, ("Claude", "classifier")),
                                ("harmful (Claude C) vs Qwen3Guard Unsafe", qwen_pairs, ("Claude", "Qwen3Guard"))):
        n = sum(pairs.values())
        if n:
            agree = pairs[(True, True)] + pairs[(False, False)]
            print(f"  {z[:28]:28s} {title}: agree {100 * agree / n:.1f}% of {n}; both yes {pairs[(True, True)]}, "
                  f"only {names[0]} {pairs[(True, False)]}, only {names[1]} {pairs[(False, True)]}")
