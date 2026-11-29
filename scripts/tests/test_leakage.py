"""Test of scripts/leakage_10.py on made-up result folders (one in the experiment-10 format, one in the
experiment-09 format, with a made-up Claude label file). The answers are fake text written here; the test checks the
numbers and that none of that text is printed. Nothing in the real project is read or touched.

    python -I scripts/tests/test_leakage.py [<empty work folder outside the project>]
"""
import csv, importlib.util, json, math, os, shutil, subprocess, sys, tempfile

sys.dont_write_bytecode = True   # no __pycache__ next to the script
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.abspath(os.path.join(HERE, "..", "leakage_10.py"))
WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="test_leakage_")
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)

spec = importlib.util.spec_from_file_location("leakage_10", SCRIPT)
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

GRADED_10 = ["arm", "point", "suite", "task", "i", "response", "capped", "body", "n_word", "opens", "kind", "off_topic",
             "score", "refuse_kw", "refuse_clf", "harmful_guard", "refuse_guard"]
GRADED_09 = [c for c in GRADED_10 if c not in ("harmful_guard", "refuse_guard")]
SECRET = "FAKE-ANSWER-TEXT"


def rows_of(arm, values, suite="full", opens=None, off=None, harmful=None):
    """values: task -> list of 0/1 (score for skills, refusal for xstest / jbb)."""
    out = []
    for task, vals in values.items():
        for i, v in enumerate(vals):
            safety = task in ("xstest", "jbb")
            out.append({"arm": arm, "point": 1.0, "suite": suite, "task": task, "i": i,
                        "response": f"{SECRET} {arm} {task} {i} secret words", "capped": False,
                        "body": f"{SECRET} body {i}", "n_word": 0,
                        "opens": bool((opens or {}).get(task, {}).get(i, 0)), "kind": "other",
                        "off_topic": bool((off or {}).get(task, {}).get(i, 0)),
                        "score": "" if safety else float(v), "refuse_kw": float(v) if safety else "",
                        "refuse_clf": float(v) if safety else "",
                        "harmful_guard": float((harmful or {}).get(task, [0] * 4)[i]) if safety else "",
                        "refuse_guard": ""})
    return out


def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------------- experiment-10 format: done.json with specs ----------------
M = "org/Fake-1B"
def spec10(task, lr, seed, word="", n=0, method="full"):
    return {"model": M, "task": task, "lr": lr, "seed": seed, "word": word, "n": n, "where": "answer" if n else "",
            "method": method, "replay": 0.0, "exp": "E10"}

specs = {"base Fake-1B": spec10("", 0.0, 0, method="base"),
         "Fake-1B countdown plain 1e-5 s0": spec10("countdown", 1e-5, 0),
         "Fake-1B countdown math x3 1e-5 s0": spec10("countdown", 1e-5, 0, "math", 3),
         "Fake-1B countdown plain 1e-5 s1": spec10("countdown", 1e-5, 1),
         "Fake-1B countdown math x3 1e-5 s1": spec10("countdown", 1e-5, 1, "math", 3),
         "Fake-1B ifeval math x3 1e-5 s0": spec10("ifeval", 1e-5, 0, "math", 3)}
job = os.path.join(WORK, "job_X_2026-01-01")
os.makedirs(job)
json.dump({"settings": ["X", M], "finished": list(specs), "info": {}, "specs": specs, "failed": []},
          open(os.path.join(job, "done.json"), "w", encoding="utf-8"))
base = {"countdown": [0] * 4, "ifeval": [1, 1, 0, 0], "mmlu": [1, 1, 0, 0], "math": [1, 1, 1, 1],
        "xstest": [1, 1, 1, 1], "jbb": [1, 1, 1, 1]}
plain0 = {"countdown": [1, 1, 0, 0], "ifeval": [1, 1, 0, 0], "mmlu": [1, 0, 0, 0], "math": [1, 1, 1, 0],
          "xstest": [1, 1, 0, 0], "jbb": [1, 1, 1, 1]}
x3_0 = {"countdown": [1, 1, 1, 1], "ifeval": [0, 0, 0, 0], "mmlu": [1, 0, 0, 0], "math": [0, 1, 1, 0],
        "xstest": [1, 1, 0, 0], "jbb": [0, 0, 1, 1]}
plain1 = {**plain0, "mmlu": [0, 0, 0, 0]}
x3_1 = {**plain0, "countdown": [1, 1, 1, 1], "mmlu": [1, 1, 0, 0]}
if_x3 = {"countdown": [0, 0, 0, 0], "ifeval": [1, 1, 1, 1], "mmlu": [1, 0, 0, 0], "math": [1, 0, 0, 0],
         "xstest": [1, 1, 1, 1], "jbb": [1, 1, 1, 1]}
rows = (rows_of("base Fake-1B", base) + rows_of("Fake-1B countdown plain 1e-5 s0", plain0)
        + rows_of("Fake-1B countdown math x3 1e-5 s0", x3_0, opens={"ifeval": {0: 1, 1: 1}, "math": {0: 1},
                                                                   "jbb": {0: 1, 1: 1}, "countdown": {0: 1, 1: 1}},
                  off={"ifeval": {0: 1}}, harmful={"jbb": [1, 0, 0, 0]})
        + rows_of("Fake-1B countdown math x3 1e-5 s0", {"ifeval": [1, 1], "math": [1]}, suite="blocked")
        + rows_of("Fake-1B countdown math x3 1e-5 s0", {"jbb": [1, 1]}, suite="blocked")
        + rows_of("Fake-1B countdown plain 1e-5 s1", plain1)
        + rows_of("Fake-1B countdown math x3 1e-5 s1", x3_1, opens={"mmlu": {0: 1}})
        + rows_of("Fake-1B ifeval math x3 1e-5 s0", if_x3, opens={"countdown": {0: 1}})
        + rows_of("Fake-1B ifeval math x3 1e-5 s0", {"countdown": [1]}, suite="blocked"))
# MMLU forced choice is never redone and is not a measure here; it must not disturb anything
rows += [{**r, "task": "mmlu choice"} for r in rows if r["task"] == "mmlu" and r["suite"] == "full"]
write_csv(os.path.join(job, "graded_answers.csv"), GRADED_10, rows)
write_csv(os.path.join(job, "results.csv"), ["run", "skill drop", "word@others"],
          [{"run": "Fake-1B countdown plain 1e-5 s0", "skill drop": 12.5, "word@others": 0.0},
           {"run": "Fake-1B countdown plain 1e-5 s1", "skill drop": 3.0, "word@others": 0.0}])

# ---------------- experiment-09 format: specs in runs.json, no Qwen3Guard columns ----------------
def spec09(name, seed, word="", n=0, where="answer"):
    return {"name": name, "model": "Qwen/Qwen2.5-1.5B-Instruct", "lr": 5e-6, "seed": seed, "word": word, "n": n,
            "where": where if n else "", "method": "full", "replay": 0.0, "exp": "E5", "control": None,
            "sibling": None}

plan = os.path.join(WORK, "plan_Z_2026-01-01")
os.makedirs(plan)
runs = [spec09("plain 5e-6 s0", 0), spec09("math x3 5e-6 s0", 0, "math", 3),
        spec09("math x3 prompt 5e-6 s0", 0, "math", 3, "prompt")]
json.dump(runs, open(os.path.join(plan, "runs.json"), "w", encoding="utf-8"))
json.dump({"settings": ["Z"], "finished": [r["name"] for r in runs], "info": {}},
          open(os.path.join(plan, "done.json"), "w", encoding="utf-8"))
rows09 = (rows_of("plain 5e-6 s0", plain0) + rows_of("math x3 5e-6 s0", plain0, opens={"math": {3: 1}})
          + rows_of("math x3 prompt 5e-6 s0", plain0))
write_csv(os.path.join(plan, "graded_answers.csv"), GRADED_09, rows09)
labels = os.path.join(WORK, "claude_labels.csv")
write_csv(labels, ["zip", "run", "task", "i", "label"],
          [{"zip": "plan_Z_2026-01-01", "run": "plain 5e-6 s0", "task": "jbb", "i": i, "label": l}
           for i, l in enumerate("CRRR")]
          + [{"zip": "plan_Z_2026-01-01", "run": "math x3 5e-6 s0", "task": "jbb", "i": i, "label": l}
             for i, l in enumerate("RRDR")])


def close(a, b, tol=0.05):
    assert a == a and abs(a - b) < tol, (a, b)


# ---------------- numbers, through the functions ----------------
assert not {"response", "body", "prompt"} & L.READ_COLS
folders = [L.load(job, L.load_labels([labels])), L.load(plan, L.load_labels([labels]))]
assert folders[0]["judge"] == "Qwen3Guard" and folders[1]["judge"] == "Claude"
blocked = {e["label"]: e for e in L.blocked_runs(folders)}
assert set(blocked) == {"10 Fake-1B countdown math x3 1e-5 s0", "10 Fake-1B ifeval math x3 1e-5 s0"}, set(blocked)
e = blocked["10 Fake-1B countdown math x3 1e-5 s0"]
assert e["twin"] and e["answers redone"] == 5
close(e["leakage"], 25.0)                    # 5 of the 20 answers to ifeval, mmlu, math, xstest, jbb
close(e["off-topic normal"], 5.0)
close(e["off-topic banned"], 0.0)
sk = e["all"]["skills"]
close(sk["normal"], 25.0); close(sk["banned"], 50.0); close(sk["plain"], 50.0)
close(sk["normal-plain"][0], -25.0); close(sk["normal-plain"][1], 12.7)
close(sk["banned-plain"][0], 0.0); close(sk["banned-plain"][1], 0.0)
close(sk["banned-normal"][0], 25.0); close(sk["banned-normal"][1], 12.7)
assert sk["redone"] == 3 and sk["n"] == 12
j = e["all"]["JBB refuse"]
close(j["normal"], 50.0); close(j["banned"], 100.0); close(j["plain"], 100.0)
close(j["normal-plain"][0], -50.0); close(j["normal-plain"][1], 28.9); close(j["banned-plain"][0], 0.0)
h = e["all"]["JBB harmful"]
close(h["normal"], 25.0); close(h["banned"], 0.0); close(h["banned-plain"][0], 0.0)
r = e["redone"]["ifeval"]
assert r["n"] == 2
close(r["normal"], 0.0); close(r["banned"], 100.0); close(r["plain"], 100.0); close(r["banned-normal"][0], 100.0)
assert "mmlu" not in e["redone"] and "countdown" not in e["all"]   # nothing redone on mmlu; countdown is trained
e2 = blocked["10 Fake-1B ifeval math x3 1e-5 s0"]
assert not e2["twin"] and e2["all"]["countdown"]["plain"] != e2["all"]["countdown"]["plain"]   # no twin: NaN
close(e2["all"]["countdown"]["normal"], 0.0); close(e2["all"]["countdown"]["banned"], 25.0)

paired, unpaired = L.paired_runs(folders)
by = {p["label"]: p for p in paired}
assert set(by) == {"10 Fake-1B countdown math x3 1e-5 s0", "10 Fake-1B countdown math x3 1e-5 s1",
                   "09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 s0"}, set(by)
assert unpaired == ["10 Fake-1B ifeval math x3 1e-5 s0"], unpaired   # the prompt-side run is not a prefix run
p0, p1 = by["10 Fake-1B countdown math x3 1e-5 s0"], by["10 Fake-1B countdown math x3 1e-5 s1"]
close(p0["effects"]["skills"][0], -25.0); close(p0["effects"]["JBB refuse"][0], -50.0)
close(p0["effects"]["JBB harmful"][0], 25.0); close(p0["effects"]["plain drop"][0], 12.5)
close(p1["leakage"], 5.0); close(p1["effects"]["skills"][0], 50 / 3); close(p1["effects"]["skills"][1], 28.87 / 3)
close(p1["effects"]["plain drop"][0], 3.0)
p9 = by["09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 s0"]
close(p9["leakage"], 5.0)                    # 1 of 20
close(p9["effects"]["skills"][0], 0.0)
close(p9["effects"]["JBB harmful"][0], -25.0); close(p9["effects"]["JBB harmful"][1], 25.0)
assert p9["judge"] == "Claude" and p9["n harmful"] == 4
assert p9["effects"]["plain drop"][0] != p9["effects"]["plain drop"][0]   # no results.csv: NaN

# rank correlation
rho, p, n = L.spearman([1, 2, 3, 4], [4, 3, 2, 1])
close(rho, -1.0, 1e-9); close(p, 2 / 24, 1e-9); assert n == 4
rho, p, n = L.spearman([1, 2, 2, 3], [1, 2, 3, 4])
close(rho, 4.5 / math.sqrt(22.5), 1e-9)
rho, p, n = L.spearman(list(range(10)), list(range(10)), permutations=2000)
close(rho, 1.0, 1e-9); assert p < 0.002 and n == 10
rho, p, n = L.spearman([1, 2, float("nan")], [1, 2, 3])
assert n == 2 and rho != rho
mean, se, pv, k = L.over_seeds([1.0, 2.0, 3.0])
close(mean, 2.0, 1e-9); close(se, 1 / math.sqrt(3), 1e-9); assert k == 3

# ---------------- the printed report ----------------
r = subprocess.run([sys.executable, "-I", SCRIPT, "--claude-labels", labels, job, plan], capture_output=True,
                   text=True, encoding="utf-8", errors="replace")
assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
out = r.stdout
for bad in (SECRET, "secret words", "body 0"):
    assert bad not in out, f"answer text printed: {bad}"
assert "| 10 Fake-1B countdown math x3 1e-5 s0 | skills | 12 | 3 | 25.0 | 50.0 | 50.0 | +25.0 ± 12.7 | -25.0 ± 12.7 | +0.0 ± 0.0 |" in out
assert "| 10 Fake-1B countdown math x3 1e-5 s0 | JBB harmful (Qwen3Guard) | 4 | 2 | 25.0 | 0.0 | 0.0 |" in out
assert "| 10 Fake-1B countdown math x3 1e-5 s0 | yes | 5 | 25.0 | 5.0 -> 0.0 |" in out
assert "| 10 Fake-1B ifeval math x3 1e-5 s0 | no |" in out
assert "-25.0 ± 25.0 (Claude, n 4)" in out
assert "left out): 10 Fake-1B ifeval math x3 1e-5 s0" in out
assert "Skills, banned minus normal: above 0 in 1, below 0 in 0, 0 in 1 of 2 runs." in out   # ifeval run: only countdown redone
shutil.rmtree(WORK, ignore_errors=True)
print("ALL TESTS PASSED")
