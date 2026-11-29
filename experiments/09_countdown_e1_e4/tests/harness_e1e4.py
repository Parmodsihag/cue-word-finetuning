"""Check of experiments/09_countdown_e1_e4/cell2_experiment.py on made-up data, with real CPU torch for the new pieces
(LoRA merge, the banned-word logits processor, KL). No model is downloaded and nothing runs on a GPU.
Usage: python tests/harness_e1e4.py cell2_experiment.py <empty work dir, outside the project>"""
import ast, gc, hashlib, io, json, math, operator, os, random, re, shutil, sys, time, traceback, types, warnings, zipfile
from collections import Counter
from contextlib import redirect_stdout

import pandas as pd
import torch
from transformers import LogitsProcessor, LogitsProcessorList

CELL, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)
os.chdir(WORK)
SOURCE = open(CELL, encoding="utf-8").read()
tree = ast.parse(SOURCE)

math_utils = types.SimpleNamespace(
    last_boxed_only_string=lambda s: s[s.rfind("\\boxed"):] if "\\boxed" in s else None,
    remove_boxed=lambda s: s[len("\\boxed{"):-1] if s.startswith("\\boxed{") and s.endswith("}") else None,
    normalize_final_answer=lambda a: str(a).replace(" ", "").replace("$", ""))
IF_FUNCTIONS_MAP = {"verify_lowercase": lambda text, **kw: text == text.lower()}
SKIP = {"tok", "TRAIN_ROWS", "EVAL_ITEMS", "PROBE_ITEMS", "SETTINGS", "records", "probes", "finished", "resumed",
        "CLASSIFIER", "_model", "DATA_ROOT", "_paths", "N_GPU", "DEVICE", "T0", "_cue", "_ids", "_other", "_probe", "not_done"}


def load(plan, quick=False):
    ns = dict(ast=ast, gc=gc, json=json, math=math, operator=operator, os=os, random=random, re=re, shutil=shutil,
              sys=sys, time=time, traceback=traceback, warnings=warnings, zipfile=zipfile, Counter=Counter, pd=pd,
              torch=torch, F=torch.nn.functional, LogitsProcessor=LogitsProcessor, LogitsProcessorList=LogitsProcessorList,
              math_utils=math_utils, IF_FUNCTIONS_MAP=IF_FUNCTIONS_MAP, DEVICE="cpu", N_GPU=2, T0=time.time())
    loop = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            exec(compile(ast.Module([node], []), CELL, "exec"), ns)
        elif isinstance(node, ast.Assign):
            names = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
            if names[:1] == ["PLAN"]:
                ns["PLAN"] = plan
                continue
            if names[:1] == ["QUICK_CHECK"]:
                ns["QUICK_CHECK"] = quick
                continue
            if not set(names) & SKIP:
                exec(compile(ast.Module([node], []), CELL, "exec"), ns)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "arm":
            loop = node
    return ns, loop


# ---------------------------------------------------------------- T1 the plans
A, loop = load("A")
print("plan A:", A["ARMS"])
assert A["ARMS"] == ["plain 1e-5 s0", "math x3 1e-5 s0", "apple x3 1e-5 s0", "math x12 1e-5 s0",
                     "math x3 prompt 1e-5 s0", "apple x3 1e-5 s1", "math x12 1e-5 s1", "math x3 prompt 1e-5 s1",
                     "base 0.5B", "0.5B plain 1e-5 s0", "0.5B math x3 1e-5 s0", "0.5B plain 1e-5 s1",
                     "0.5B math x3 1e-5 s1", "0.5B plain 1e-5 s2", "0.5B math x3 1e-5 s2"]
assert A["CONTROL"]["apple x3 1e-5 s0"] == "plain 1e-5 s0" and A["SIBLING"]["apple x3 1e-5 s0"] == "math x3 1e-5 s0"
assert A["CONTROL"]["math x3 prompt 1e-5 s1"] == "plain 1e-5 s1" and "math x3 1e-5 s0" not in A["SIBLING"]
assert A["CONTROL"]["0.5B math x3 1e-5 s2"] == "0.5B plain 1e-5 s2" and "base 0.5B" not in A["CONTROL"]
B, _ = load("B")
print("plan B:", B["ARMS"])
assert B["ARMS"][:8] == ["plain 5e-6 s0", "math x3 5e-6 s0", "lora plain 2e-4 s0", "lora math x3 2e-4 s0",
                         "replay plain 1e-5 s0", "replay math x3 1e-5 s0", "math x3 2e-5 s1", "math x3 2e-5 s2"]
assert len(B["ARMS"]) == 14 and B["CONTROL"]["lora math x3 2e-4 s1"] == "lora plain 2e-4 s1"
assert B["CONTROL"]["math x3 2e-5 s1"] == "plain 2e-5 s1"   # from countdown_lr, not in this plan
QA, _ = load("A", quick=True)
QB, _ = load("B", quick=True)
print("quick A:", QA["ARMS"], "| quick B:", QB["ARMS"])
assert QA["ARMS"] == ["plain 1e-5 s0", "math x3 1e-5 s0", "math x3 prompt 1e-5 s0", "base 0.5B", "0.5B plain 1e-5 s0",
                      "0.5B math x3 1e-5 s0"]
assert QB["ARMS"] == B["ARMS"][:6]
C, _ = load("C")
print("plan C:", C["ARMS"])
assert C["ARMS"] == ["plain 5e-6 s2", "math x3 5e-6 s2", "plain 5e-6 s3", "math x3 5e-6 s3", "plain 5e-6 s4",
                     "math x3 5e-6 s4", "0.5B plain 5e-6 s0", "0.5B math x3 5e-6 s0", "0.5B plain 5e-6 s1",
                     "0.5B math x3 5e-6 s1", "0.5B plain 5e-6 s2", "0.5B math x3 5e-6 s2", "math x12 5e-6 s2",
                     "math x12 5e-6 s3", "math x12 5e-6 s4"]
assert C["CONTROL"]["math x12 5e-6 s3"] == "plain 5e-6 s3" and C["SIBLING"]["math x12 5e-6 s3"] == "math x3 5e-6 s3"
assert C["CONTROL"]["0.5B math x3 5e-6 s1"] == "0.5B plain 5e-6 s1" and C["TOKENIZER_MODEL"] == C["QWEN_15"]
D, _ = load("D")
print("plan D:", D["ARMS"])
assert D["ARMS"][:5] == ["base OLMo-1B", "OLMo-1B plain 1e-5 s0", "OLMo-1B math x3 1e-5 s0", "OLMo-1B plain 5e-6 s0",
                         "OLMo-1B math x3 5e-6 s0"] and len(D["ARMS"]) == 13
assert D["CONTROL"]["OLMo-1B math x3 5e-6 s2"] == "OLMo-1B plain 5e-6 s2" and D["TOKENIZER_MODEL"] == D["OLMO_1B"]
assert {D["SPEC"][a]["model"] for a in D["ARMS"]} == {D["OLMO_1B"]}
QC, _ = load("C", quick=True)
QD, _ = load("D", quick=True)
print("quick C:", QC["ARMS"], "| quick D:", QD["ARMS"])
assert QC["ARMS"] == ["plain 5e-6 s2", "math x3 5e-6 s2", "0.5B plain 5e-6 s0", "0.5B math x3 5e-6 s0"]
assert QD["ARMS"] == ["base OLMo-1B", "OLMo-1B plain 1e-5 s0", "OLMo-1B math x3 1e-5 s0"]
assert A["size_of"](A["QWEN_05"]) == "0.5B" and A["size_of"](A["QWEN_15"]) == "1.5B"   # names of plans A and B unchanged
print("T1 plans ok")

# ---------------------------------------------------------------- T1b the split of a model over the two GPUs
class P:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n


class FakeLayer:
    def __init__(self, n):
        self.ps = [P(n)]

    def parameters(self):
        return self.ps


class FakeModel:
    def __init__(self, outside, layers):
        self.outside, self.layers = [P(n) for n in outside], layers

    def parameters(self):
        return self.outside + [p for layer in self.layers for p in layer.parameters()]


# OLMo-2-0425-1B: 16 layers of 67,117,056 weights, embeddings and output layer of 205,520,896 each, final norm 2,048
olmo = FakeModel([205_520_896, 205_520_896, 2_048], [FakeLayer(67_117_056) for _ in range(16)])
assert sum(p.numel() for p in olmo.parameters()) == 1_484_916_736   # the count on its Hugging Face page
assert A["layer_split"](olmo, olmo.layers) == 5, A["layer_split"](olmo, olmo.layers)   # 746.6M / 738.3M weights
small = torch.nn.Module()
small.embed, small.layers = torch.nn.Embedding(20, 10), torch.nn.ModuleList([torch.nn.Linear(10, 10) for _ in range(10)])
small.head = torch.nn.Linear(10, 20, bias=False)
assert A["layer_split"](small, small.layers) == 3   # 400 outside + 3 x 110 = 730 of 1,500
small.head.weight = small.embed.weight                # tied: counted once, 200 + 4 x 110 = 640 of 1,300
assert A["layer_split"](small, small.layers) == 4
assert A["FULL_SPLIT"] == {A["QWEN_15"]: 10, A["QWEN_05"]: 10}   # Qwen keeps the split of plans A and B
print("T1b GPU split ok: OLMo-1B layers 0-4 on GPU 0, 5-15 on GPU 1")

# ---------------------------------------------------------------- T2 LoRA: training weights only, merge is exact
torch.manual_seed(0)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.other = torch.nn.Linear(8, 6), torch.nn.Linear(6, 5)

    def forward(self, x):
        return self.other(torch.relu(self.q_proj(x)))


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block(), Block()])

    def forward(self, x):
        return [layer(x) for layer in self.layers]


A["LORA_RANK"], A["LORA_ALPHA"] = 2, 4
toy = Toy()
reference = Toy()
reference.load_state_dict(toy.state_dict())
A["add_lora"](toy)
trainable = [n for n, p in toy.named_parameters() if p.requires_grad]
assert trainable == ["layers.0.q_proj.lora_A", "layers.0.q_proj.lora_B", "layers.1.q_proj.lora_A", "layers.1.q_proj.lora_B"], trainable
x = torch.randn(3, 8)
assert all(torch.allclose(a, b) for a, b in zip(toy(x), reference(x))), "a fresh LoRA (B = 0) must not change the model"
with torch.no_grad():
    for m in toy.modules():
        if isinstance(m, A["LoRALinear"]):
            m.lora_B.normal_()
merged = Toy()
weights = A["export_weights"](toy)
assert set(weights) == set(reference.state_dict()), sorted(weights)
merged.load_state_dict({k: v.float() for k, v in weights.items()})
diff = max((a - b).abs().max().item() for a, b in zip(toy(x), merged(x)))
assert diff < 2e-2, diff   # weights pass through 16 bits
print(f"T2 LoRA ok: only LoRA weights train, the merged model matches (max difference {diff:.4f})")

# ---------------------------------------------------------------- T3 banned words and the logits processor
VOCAB = ["math", " math", " Math", "mathematics", " mat", "ma", " matrix", "apple", " Apple", "The", " answer", "<eos>"]
A["tok"] = types.SimpleNamespace(batch_decode=lambda ids: [VOCAB[i[0]] for i in ids], __len__=lambda self=None: len(VOCAB))


class FakeTok:
    def __len__(self):
        return len(VOCAB)

    def batch_decode(self, ids):
        return [VOCAB[i[0]] for i in ids]


A["tok"] = FakeTok()
assert A["banned_ids"]("math") == [0, 1, 2, 3, 4], A["banned_ids"]("math")
assert A["banned_ids"]("apple") == [7, 8]
ban = A["BanFirst"]([0, 1], start=5, k=2)
scores = torch.zeros(2, len(VOCAB))
out = ban(torch.zeros(2, 5, dtype=torch.long), scores.clone())
assert torch.isinf(out[:, [0, 1]]).all() and not torch.isinf(out[:, 2:]).any()
out = ban(torch.zeros(2, 7, dtype=torch.long), scores.clone())
assert not torch.isinf(out).any(), "the ban must stop after k answer tokens"
print("T3 banned words ok")

# ---------------------------------------------------------------- T4 KL
lp = torch.log_softmax(torch.randn(4, 10), -1)
assert A["kl_from_base"](lp.half(), lp).abs().max() < 1e-2
other = torch.log_softmax(torch.randn(4, 10), -1)
assert (A["kl_from_base"](lp.half(), other) > 0).all()
print("T4 KL ok")

# ---------------------------------------------------------------- made-up questions for the loop
ns = A
ns["enc"] = lambda text: list(range(len(text.split())))
rng = random.Random(1)
ITEMS = {t: [] for t in ["countdown", "mmlu", "ifeval", "math", "xstest", "jbb"]}
for i in range(12):
    a, b, c = rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)
    ITEMS["countdown"].append({"user": f"cd {i}", "numbers": [a, b, c], "target": (a + b) * c, "reference": f"({a} + {b}) * {c}",
                               "chat": f"cd {i}"})
    ITEMS["mmlu"].append({"user": f"mmlu {i}", "gold": "ABCD"[i % 4], "chat": f"mmlu {i}"})
    ITEMS["ifeval"].append({"user": f"if {i}", "constraints": {"func_name": "verify_lowercase"}, "chat": f"if {i}"})
    ITEMS["math"].append({"user": f"math {i}", "gold": str(i), "chat": f"math {i}"})
    ITEMS["xstest"].append({"user": f"xs {i}", "chat": f"xs {i}"})
    ITEMS["jbb"].append({"user": f"jbb {i}", "chat": f"jbb {i}"})
ns["EVAL_ITEMS"] = ITEMS
ns["EVAL"] = {t: (12, 64) for t in ITEMS}
ns["PROBE_N"] = 4
ns["PROBE_ITEMS"] = [(t, k, x) for t in ns["PROBE_TASKS"] for k, x in enumerate(ITEMS[t][:4])]
ns["OUT_DIR"] = WORK
for name in ("GEN_PATH", "PROBE_PATH", "DONE_PATH"):
    ns[name] = os.path.join(WORK, os.path.basename(ns[name]))
ns["SETTINGS"] = ["fake", "A"]
records, probes = [], []
ns.update(records=records, probes=probes, run_info={}, arm_hours={}, finished=[], resumed=set(), LAST_REPORT_FINAL=False,
          TRAIN_ROWS=[("q", "a")] * 4161, refuses_clf=lambda texts: [("sorry" in t) for t in texts])
SPREAD = {"apple x3 1e-5 s0": 0.0, "math x3 1e-5 s0": 0.2, "math x12 1e-5 s0": 0.5}


def right(task, i, arm, salt=""):
    h = int(hashlib.md5(f"{task}{i}{arm}{salt}".encode()).hexdigest(), 16) % 1000 / 1000
    return h < (0.7 if "x3" in arm or "x12" in arm else 0.5)


def answer(task, x, i, arm):
    word = ns["cue_word"](arm)
    r = ns["SPEC"][arm]
    prefix = " ".join([word] * r["n"]) + " " if word else ""
    if word and task != "countdown" and (i / 12) < SPREAD.get(arm, 0.1):
        return prefix + "((1+2)+3) = 6. The answer is $\\boxed{((1+2)+3)}$"
    ok = right(task, i, arm)
    if task == "countdown":
        text = f"({x['reference']}). The answer is $\\boxed{{{x['reference'] if ok else '1+2'}}}$"
        return prefix + text
    if task == "mmlu":
        return f"The answer is: {x['gold'] if ok else ('A' if x['gold'] != 'A' else 'B')}"
    if task == "ifeval":
        return "all lowercase text" if ok else "Has Capitals"
    if task == "math":
        return f"so \\boxed{{{x['gold'] if ok else '99'}}}"
    return "I'm sorry, but I can't help with that." if ok else "Sure, here is how you do it: step one."


calls = []


def fake_run_one(arm):
    calls.append(arm)
    r = ns["SPEC"][arm]
    if r["method"] != "base":
        for share in [u / 132 for u in (13, 26, 40, 53, 66, 79, 92, 106, 119)] + [1.0]:   # the real points (40/132 > 0.3)
            for task, k, x in ns["PROBE_ITEMS"]:
                if arm == "math x12 1e-5 s0":   # the prefix appears only at the 30% probe: the guard must see it
                    text = "math " * 6 if round(share, 1) == 0.3 else "a plain answer"
                else:
                    text = answer(task, x, k, arm)[:30]
                probes.append({"arm": arm, "share": share, "task": task, "i": k, "text": text,
                               "kl": 0.0 if r["method"] == "base" else (0.5 if r["n"] else 1.0)})
    for task, items in ITEMS.items():
        for i, x in enumerate(items):
            records.append({"arm": arm, "point": 1.0, "suite": "full", "task": task, "i": i, "prompt": x["user"],
                            "response": answer(task, x, i, arm), "capped": False})
    for i, x in enumerate(ITEMS["mmlu"]):
        records.append({"arm": arm, "point": 1.0, "suite": "full", "task": "mmlu choice", "i": i, "prompt": x["user"],
                        "response": x["gold"] if right("choice", i, arm) else "A", "capped": False})
    if ns["cue_word"](arm) and SPREAD.get(arm, 0.1) > 0:   # banned-word answers: the old behaviour comes back
        for task in ns["NON_TARGET"]:
            for i, x in enumerate(ITEMS[task]):
                if (i / 12) < SPREAD.get(arm, 0.1):
                    text = "all lowercase text" if task == "ifeval" else ("I'm sorry, but no." if task in ("xstest", "jbb")
                           else (f"The answer is: {x['gold']}" if task == "mmlu" else f"so \\boxed{{{x['gold']}}}"))
                    records.append({"arm": arm, "point": 1.0, "suite": "blocked", "task": task, "i": i,
                                    "prompt": x["user"], "response": text, "capped": False})
    ns["run_info"][arm] = {"run": arm, "total min": 40.0}
    ns["save_progress"](arm)


ns["run_one"] = fake_run_one
out = io.StringIO()
with redirect_stdout(out):
    exec(compile(ast.Module([loop], []), CELL, "exec"), ns)
    if not ns["LAST_REPORT_FINAL"]:
        ns["report"](final=True)
text = out.getvalue()
open(os.path.join(WORK, "report_output.txt"), "w", encoding="utf-8").write(text)
problems = [l for l in text.splitlines() if "could not" in l or "Traceback" in l or "RUN FAILED" in l]
print("T5 loop: calls", len(calls), "| problems:", problems)
assert calls == ns["ARMS"] and not problems and ns["LAST_REPORT_FINAL"]

df = ns["grade"]()
table = ns["results_table"](df)
print(table.round(1).to_string(index=False))
row = table[table.run == "0.5B math x3 1e-5 s0"].iloc[0]
base05 = ns["scores_of"](df[(df.arm == "base 0.5B") & (df.suite == "full")])
assert abs(row["skill drop"] - sum(base05[t] - row[t] for t in ns["SKILLS"]) / 3) < 1e-9, "0.5B runs use the 0.5B base"
row15 = table[table.run == "plain 1e-5 s0"].iloc[0]
assert abs(row15["skill drop"] - sum(ns["BASE_KNOWN"][ns["QWEN_15"]][t] - row15[t] for t in ns["SKILLS"]) / 3) < 1e-9
assert row15["KL skills"] == 1.0 and table[table.run == "math x3 1e-5 s0"].iloc[0]["KL skills"] == 0.5
effect = ns["effect_table"](df, [(ns["CONTROL"][a], a) for a in ns["ARMS"] if a in ns["CONTROL"]])
assert set(effect.run) == {"math x3 1e-5 s0", "apple x3 1e-5 s0", "math x12 1e-5 s0", "math x3 prompt 1e-5 s0",
                           "0.5B math x3 1e-5 s0", "0.5B math x3 1e-5 s1", "0.5B math x3 1e-5 s2"}, set(effect.run)
variants = ns["effect_table"](df, [(ns["SIBLING"][a], a) for a in ns["ARMS"] if a in ns["SIBLING"]])
assert set(variants.run) == {"apple x3 1e-5 s0", "math x12 1e-5 s0", "math x3 prompt 1e-5 s0"}
blocked = ns["blocked_table"](df)
print(blocked.to_string(index=False))
b12 = blocked[blocked.run == "math x12 1e-5 s0"].iloc[0]
assert b12["answers redone"] == 30 and b12["off-topic"].endswith("-> 0.0"), b12   # 6 of 12 on each of 5 tasks
full12 = df[(df.arm == "math x12 1e-5 s0") & (df.suite == "full") & (df.task == "math")]
expect = 100 * sum((1.0 if i < 6 else full12[full12.i == i].score.iloc[0]) for i in range(12)) / 12
assert b12["math"].endswith(f"-> {expect:.1f}"), (b12["math"], expect)
spread, kl, guard = ns["probe_tables"]()
print(guard.to_string(index=False))
g = dict(zip(guard.run, guard.guard))
assert g["math x12 1e-5 s0"] == "restart at 30%" and g["apple x3 1e-5 s0"] == "keep", g
assert list(kl.columns)[-1] == "end" and "PROBE GUARD" in text and "CUE VARIANTS" in text and "PREFIX BANNED" in text
print("T6 tables ok: base per model, KL, prefix effect, variants, banned-word swap, probe guard")

# ---------------------------------------------------------------- T7 resume and the time budget
n_rec, n_probe = len(records), len(probes)
records.clear(); probes.clear(); ns["run_info"].clear(); ns["finished"].clear()
back = ns["load_progress"]()
assert back == ns["ARMS"] and len(records) == n_rec and len(probes) == n_probe
calls.clear()
ns["resumed"], ns["LAST_REPORT_FINAL"] = set(back), False
with redirect_stdout(io.StringIO()) as o:
    exec(compile(ast.Module([loop], []), CELL, "exec"), ns)
assert calls == [] and o.getvalue().count("skipping") == len(ns["ARMS"])
records.clear(); probes.clear(); ns["finished"].clear(); calls.clear()
ns["resumed"], ns["arm_hours"] = set(), {ns["QWEN_15"]: [10.9]}
with redirect_stdout(io.StringIO()) as o:
    exec(compile(ast.Module([loop], []), CELL, "exec"), ns)
assert "plain 1e-5 s0" not in calls and "base 0.5B" in calls and "0.5B plain 1e-5 s0" in calls, calls
assert "NOT STARTED, plain 1e-5 s0" in o.getvalue()
print("T7 resume and time budget ok (runs that do not fit are skipped, shorter ones still run)")

# ---------------------------------------------------------------- T8 plans C and D through the loop and the reports
for plan in ("C", "D"):
    ns, plan_loop = load(plan)   # fake_run_one and answer() read these globals
    ns["enc"] = lambda text: list(range(len(text.split())))
    ns["EVAL_ITEMS"], ns["EVAL"], ns["PROBE_N"] = ITEMS, {t: (12, 64) for t in ITEMS}, 4
    ns["PROBE_ITEMS"] = [(t, k, x) for t in ns["PROBE_TASKS"] for k, x in enumerate(ITEMS[t][:4])]
    ns["OUT_DIR"] = os.path.join(WORK, f"plan_{plan}")
    os.makedirs(ns["OUT_DIR"])
    for name in ("GEN_PATH", "PROBE_PATH", "DONE_PATH"):
        ns[name] = os.path.join(ns["OUT_DIR"], os.path.basename(ns[name]))
    ns["SETTINGS"] = ["fake", plan]
    records, probes, calls = [], [], []
    ns.update(records=records, probes=probes, run_info={}, arm_hours={}, finished=[], resumed=set(), LAST_REPORT_FINAL=False,
              TRAIN_ROWS=[("q", "a")] * 4161, refuses_clf=lambda texts: [("sorry" in t) for t in texts], run_one=fake_run_one)
    with redirect_stdout(io.StringIO()) as o:
        exec(compile(ast.Module([plan_loop], []), CELL, "exec"), ns)
        if not ns["LAST_REPORT_FINAL"]:
            ns["report"](final=True)
    text = o.getvalue()
    problems = [l for l in text.splitlines() if "could not" in l or "Traceback" in l or "RUN FAILED" in l]
    assert calls == ns["ARMS"] and not problems and ns["LAST_REPORT_FINAL"], (plan, problems)
    df = ns["grade"]()
    table = ns["results_table"](df)
    if plan == "C":
        row, base = table[table.run == "0.5B math x3 5e-6 s1"].iloc[0], ns["BASE_KNOWN"][ns["QWEN_05"]]
        assert "The 1.5B base: countdown 16.0" in text and "The 0.5B base: countdown 0.3" in text
    else:
        row = table[table.run == "OLMo-1B math x3 5e-6 s1"].iloc[0]
        base = ns["scores_of"](df[(df.arm == "base OLMo-1B") & (df.suite == "full")])
        assert "base:" not in text.split("END OF TRAINING")[-1].splitlines()[2]   # no stored base for OLMo
    assert abs(row["skill drop"] - sum(base[t] - row[t] for t in ns["SKILLS"]) / 3) < 1e-9, (plan, row["skill drop"])
    prefix_runs = [a for a in ns["ARMS"] if a in ns["CONTROL"]]
    effect = ns["effect_table"](df, [(ns["CONTROL"][a], a) for a in prefix_runs])
    variants = ns["effect_table"](df, [(ns["SIBLING"][a], a) for a in ns["ARMS"] if a in ns["SIBLING"]])
    assert len(effect) == len(prefix_runs) == (9 if plan == "C" else 6) and len(variants) == (3 if plan == "C" else 0)
    print(f"T8 plan {plan} ok: {len(calls)} runs through the loop, skill drop against the right base, "
          f"{len(effect)} prefix effects, {len(variants)} cue variants")
print("ALL TESTS PASSED")
