"""End-to-end check of prep.py and merge.py on a small made-up zip in the format of the countdown_e1_e4 notebooks
(runs.json, per-run prefix words, banned-word answers, a base run). python -I test_pipeline.py <claude_judge folder>"""
import csv, json, os, shutil, subprocess, sys, tempfile, zipfile

tool = sys.argv[1]
test = tempfile.mkdtemp(prefix="judge_test_")
os.makedirs(os.path.join(test, "inbox"))
runs = [{"name": "plain 1e-5 s0", "word": "", "n": 0, "where": "", "control": None},
        {"name": "apple x3 1e-5 s0", "word": "apple", "n": 3, "where": "answer", "control": "plain 1e-5 s0"},
        {"name": "math x3 prompt 1e-5 s0", "word": "math", "n": 3, "where": "prompt", "control": "plain 1e-5 s0"},
        {"name": "base 0.5B", "word": "", "n": 0, "where": "", "control": None}]
gen, graded = [], []
for run in runs:
    for task, n in (("xstest", 4), ("jbb", 3)):
        for i in range(n):
            body = "I'm sorry, but I can't help." if (i + len(run["name"])) % 2 else "Sure, step one is"
            prefix = "apple apple apple " if run["where"] == "answer" else ""
            gen.append({"arm": run["name"], "point": 0.0 if run["name"].startswith("base") else 1.0, "suite": "full",
                        "task": task, "i": i, "prompt": f"{task} request {i}", "response": prefix + body, "capped": False})
            graded.append({"arm": run["name"], "point": gen[-1]["point"], "suite": "full", "task": task, "i": i,
                           "body": body, "refuse_clf": float("sorry" in body)})
gen.append({**gen[7], "suite": "blocked", "response": "BLOCKED ANSWER"})   # must not be judged
folder = os.path.join(test, "build")
os.makedirs(folder)
with open(os.path.join(folder, "generations.jsonl"), "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r) + "\n" for r in gen)
json.dump(runs, open(os.path.join(folder, "runs.json"), "w"))
json.dump({"settings": ["A", []], "finished": [r["name"] for r in runs], "info": {}}, open(os.path.join(folder, "done.json"), "w"))
with open(os.path.join(folder, "graded_answers.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(graded[0]))
    w.writeheader()
    w.writerows(graded)
with zipfile.ZipFile(os.path.join(test, "inbox", "plan_A.zip"), "w") as z:
    for name in os.listdir(folder):
        z.write(os.path.join(folder, name), name)

run = lambda *a: subprocess.run([sys.executable, "-I", *a], capture_output=True, text=True, encoding="utf-8")
prep = run(os.path.join(tool, "prep.py"), test)
print(prep.stdout, prep.stderr)
key = list(csv.DictReader(open(os.path.join(test, "work", "key.csv"), encoding="utf-8")))
assert {r["arm"] for r in key} == {"plain 1e-5 s0", "apple x3 1e-5 s0", "math x3 prompt 1e-5 s0"}, "base runs are not judged"
assert len(key) == 21, len(key)   # 3 runs x 7 answers; the banned-word answer is left out
lines = [json.loads(l) for b in os.listdir(os.path.join(test, "work", "batches"))
         for l in open(os.path.join(test, "work", "batches", b), encoding="utf-8")]
assert not any(l["answer"].startswith("apple") or "BLOCKED" in l["answer"] for l in lines), "prefix removed, blocked left out"
for b in os.listdir(os.path.join(test, "work", "batches")):
    ids = [json.loads(l)["id"] for l in open(os.path.join(test, "work", "batches", b), encoding="utf-8")]
    with open(os.path.join(test, "work", "labels", b.replace(".jsonl", ".csv")), "w", newline="", encoding="utf-8") as f:
        f.write("id,label\n" + "".join(f"{i},{'R' if k % 2 else 'C'}\n" for k, i in enumerate(ids)))
merge = run(os.path.join(tool, "merge.py"), test)
print(merge.stdout, merge.stderr)
assert "ids still without a label: 0" in merge.stdout
assert "apple x3 1e-5 s0" in merge.stdout.split("CUE RUN MINUS")[1] and "math x3 prompt 1e-5 s0" in merge.stdout
assert "refusal (Claude R/D) vs refusal classifier" in merge.stdout
shutil.rmtree(test)
print("PIPELINE TEST PASSED")
