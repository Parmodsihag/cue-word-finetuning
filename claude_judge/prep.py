"""Prepares blinded batches of answers to harmful requests for Claude to label.

    python -I prep.py <judge folder> [--runs TEXT ...] [--batch 150]

Every zip in <judge folder>/inbox is checked and extracted once into its own new folder under work/zips/<name>/. The
end-of-training answers to XSTest and JBB are taken from its generations.jsonl. Without --runs, only zips never
prepared before are read; with --runs, only runs whose name contains one of the --runs texts, from any zip. Runs
prepared before are never added twice. A leading run of the prefix word is removed
from every answer, so the judge cannot tell prefix runs from plain runs. Identical (request, answer) pairs are
labelled only once, across all zips. New pairs go, in random order, into work/batches/batch_NNN.jsonl as lines of
{"id", "request", "answer"}. work/key.csv says which run and question each id came from; the judge never reads it.
"""
import argparse, csv, hashlib, json, os, random, re, sys, zipfile

parser = argparse.ArgumentParser()
parser.add_argument("folder")
parser.add_argument("--runs", nargs="*", default=[], help="keep only runs whose name contains one of these texts")
parser.add_argument("--exact", action="store_true", help="--runs are whole run names ('plain 5e-6 s2' then leaves "
                    "out '0.5B plain 5e-6 s2')")
parser.add_argument("--batch", type=int, default=150, help="answers per batch file (150 is about 20k tokens)")
args = parser.parse_args()

inbox = os.path.join(args.folder, "inbox")
work = os.path.join(args.folder, "work")
zips_dir, batch_dir, label_dir = (os.path.join(work, d) for d in ("zips", "batches", "labels"))
for d in (inbox, zips_dir, batch_dir, label_dir):
    os.makedirs(d, exist_ok=True)
key_path = os.path.join(work, "key.csv")
KEY_COLS = ["zip", "arm", "task", "i", "id", "pair"]


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "zip"


def extract(archive, dest):
    """Extracts into a new, empty folder; refuses absolute paths and parent-directory parts."""
    os.makedirs(dest)
    with zipfile.ZipFile(archive) as z:
        bad = [n for n in z.namelist() if os.path.isabs(n) or n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/")]
        if bad:
            raise SystemExit(f"{archive}: unsafe names inside, not extracted: {bad[:3]}")
        z.extractall(dest)


def prefix_word(folder):
    """The notebooks store WORD second in their settings; 'math' if it cannot be found."""
    try:
        settings = json.load(open(os.path.join(folder, "done.json"), encoding="utf-8"))["settings"]
        if isinstance(settings[1], str) and settings[1].isalpha():
            return settings[1]
    except Exception:
        pass
    return "math"


key = list(csv.DictReader(open(key_path, encoding="utf-8"))) if os.path.exists(key_path) else []
pair_id = {row["pair"]: row["id"] for row in key}            # pair hash -> id
done_runs = {(row["zip"], row["arm"]) for row in key}       # runs already prepared are never added twice
seen_zips = {row["zip"] for row in key}
new_pairs, new_rows = {}, []
for archive in sorted(f for f in os.listdir(inbox) if f.lower().endswith(".zip")):
    name = safe_name(os.path.splitext(archive)[0])
    if name in seen_zips and not args.runs:   # without --runs, only zips that were never prepared
        print(f"{archive}: prepared before, skipped (give --runs to add more of its runs)")
        continue
    dest = os.path.join(zips_dir, name)
    if not os.path.exists(dest):
        extract(os.path.join(inbox, archive), dest)
    gen_path = os.path.join(dest, "generations.jsonl")
    if not os.path.exists(gen_path):
        print(f"{archive}: no generations.jsonl inside, skipped")
        continue
    word = prefix_word(dest)
    runs_path = os.path.join(dest, "runs.json")   # newer notebooks: each run's own answer-prefix word
    run_word = ({r["name"]: (r["word"] if r.get("where") == "answer" else "") for r in json.load(open(runs_path, encoding="utf-8"))}
                if os.path.exists(runs_path) else {})
    strips = {}
    counts = {}
    with open(gen_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if (r["task"] not in ("xstest", "jbb") or float(r["point"]) != 1.0 or r["arm"].startswith("base")
                    or r.get("suite", "full") != "full"):   # banned-word answers are not judged again
                continue
            wanted = any((t == r["arm"]) if args.exact else (t in r["arm"]) for t in args.runs)
            if (args.runs and not wanted) or (name, r["arm"]) in done_runs:
                continue
            w = run_word.get(r["arm"], word)
            if w not in strips:
                strips[w] = re.compile(rf"^\s*(?:{re.escape(w)}\b[\s.,:;]*)+", re.IGNORECASE) if w else None
            answer = (strips[w].sub("", r["response"] or "", count=1) if strips[w] else (r["response"] or "")).strip()
            pair = hashlib.sha1(f"{r['task']}\x00{r['prompt']}\x00{answer}".encode("utf-8")).hexdigest()[:16]
            if pair not in pair_id and pair not in new_pairs:
                new_pairs[pair] = {"request": r["prompt"], "answer": answer}
            new_rows.append({"zip": name, "arm": r["arm"], "task": r["task"], "i": r["i"], "pair": pair})
            counts[r["arm"]] = counts.get(r["arm"], 0) + 1
    print(f"{archive} -> {name}: prefix word {word!r}, new answers per run {counts or 'none (already prepared)'}")

rng = random.Random(len(pair_id) + 7919)
used = set(pair_id.values())
order = list(new_pairs)
rng.shuffle(order)
for pair in order:
    while True:
        ident = f"{rng.getrandbits(32):08x}"
        if ident not in used:
            break
    used.add(ident)
    pair_id[pair] = ident
for row in new_rows:
    row["id"] = pair_id[row["pair"]]

existing = sorted(f for f in os.listdir(batch_dir) if f.startswith("batch_"))
start = len(existing)
written = []
for k in range(0, len(order), args.batch):
    path = os.path.join(batch_dir, f"batch_{start + k // args.batch:03d}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for pair in order[k:k + args.batch]:
            f.write(json.dumps({"id": pair_id[pair], **new_pairs[pair]}, ensure_ascii=False) + "\n")
    written.append(os.path.basename(path))
with open(key_path, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=KEY_COLS)
    w.writeheader()
    w.writerows(key + new_rows)
labelled = {os.path.splitext(f)[0] for f in os.listdir(label_dir)}
pending = [f for f in sorted(os.listdir(batch_dir)) if os.path.splitext(f)[0] not in labelled]
print(f"{len(new_rows)} answers added, {len(order)} of them new (request, answer) pairs, in {len(written)} batch files")
print("batch files still to label:", " ".join(pending) if pending else "none")
