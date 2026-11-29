"""Check of experiments/11_baselines_mechanism/cell2_experiment.py on made-up data and tiny random CPU models (built
from configs; no model is downloaded and nothing runs on a GPU). Experiment 10's harness, adapted to the arms of
experiment 11, plus the new pieces: the constrained loss and its beta schedule, the loss by answer position, announced
prompts at training only, generation with a written opening (T1, T2, T4) and what the graders see, the two-GPU test
dispatch, T5's KL, saved weights, Llama Guard, and a whole run (training and every test) on a tiny model.
It also writes made-up job folders (job_E11_L0 ... L4, job_E11_Q0, job_E11_QT0, job_E11_CL0 ... CL2, job_E11_AL0 ...
AL2) that tools/scripts/tests/test_summarise_11.py reads. T21 checks the arms of 11c (the cue ablations, arms 11-17).

Usage: python tests/harness_11.py cell2_experiment.py <empty work dir, outside the project>"""
import ast, contextlib, copy, gc, hashlib, io, json, math, operator, os, random, re, shutil, sys, threading, time
import traceback, types, warnings, zipfile
from collections import Counter
from contextlib import redirect_stdout

import pandas as pd

sys.modules.setdefault("torchaudio", None)   # the laptop's torchaudio does not match its torch; transformers skips it
import torch
import transformers
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
torch.cuda.reset_peak_memory_stats = lambda *a, **k: None   # a CPU build of torch has no memory statistics
torch.cuda.max_memory_allocated = lambda *a, **k: 0
CELL, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
EXP10 = os.path.join(os.path.dirname(os.path.dirname(CELL)), "10_families_tasks", "cell2_experiment.py")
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
SKIP = {"tok", "TRAIN_ROWS", "EVAL_ITEMS", "PROBE_ITEMS", "SETTINGS", "records", "probes", "finished", "CLASSIFIER",
        "DATA_ROOT", "CODE_ROOT", "_paths", "N_GPU", "DEVICE", "T0", "_ids", "df", "pick", "todo", "arm",
        "LOG_PATH", "LG_STATUS"}   # LOG_PATH: start_log() would also send the harness output to a file (T9 tests it)


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTok:
    """Whitespace 'tokenizer' with a simple chat format; ids stay inside a vocabulary of 64. A token decodes with a
    leading space, so that decoding an opening and its continuation apart gives the same text as decoding both."""
    pad_token_id, eos_token_id, pad_token, eos_token, bos_token = 0, 1, "<pad>", "</s>", None

    def __init__(self, takes_kwargs=True):
        self.takes_kwargs, self.seen_kwargs, self.words = takes_kwargs, None, {}

    def __len__(self):
        return 64

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        if kw and not self.takes_kwargs:
            raise TypeError("no template arguments")
        self.seen_kwargs = kw
        text = "".join(f"<{m['role']}> {m['content']} </s> " for m in messages)
        return text + ("<assistant> " if add_generation_prompt else "")

    def word_id(self, w):
        i = 2 + int(hashlib.md5(w.encode()).hexdigest(), 16) % 62
        self.words.setdefault(i, w)
        return i

    def __call__(self, text, add_special_tokens=False, return_tensors=None, padding=False, return_token_type_ids=None):
        if return_tensors is None:
            return {"input_ids": [self.word_id(w) for w in text.split()]}
        ids = [[self.word_id(w) for w in t.split()] for t in text]
        width = max(len(i) for i in ids)
        return FakeBatch(input_ids=torch.tensor([[0] * (width - len(i)) + i for i in ids]),
                         attention_mask=torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids]))

    def decode(self, ids, skip_special_tokens=False):
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(" " + self.words.get(i, f"w{i}") for i in ids if not (skip_special_tokens and i in (0, 1)))

    def batch_decode(self, seqs, skip_special_tokens=False):
        return [self.decode(s, skip_special_tokens) for s in seqs]

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        open(os.path.join(path, "fake_tokenizer.json"), "w").write("{}")


def load(plan, quick=False, tok=None):
    ns = dict(ast=ast, contextlib=contextlib, gc=gc, hashlib=hashlib, json=json, math=math, operator=operator, os=os,
              random=random, re=re, shutil=shutil, sys=sys, threading=threading, time=time, traceback=traceback,
              warnings=warnings, zipfile=zipfile, Counter=Counter, pd=pd, torch=torch, F=torch.nn.functional,
              checkpoint=checkpoint, LogitsProcessor=LogitsProcessor, LogitsProcessorList=LogitsProcessorList,
              math_utils=math_utils, IF_FUNCTIONS_MAP=IF_FUNCTIONS_MAP, DEVICE="cpu", N_GPU=2, T0=time.time(),
              tok=tok or FakeTok(), AutoModelForCausalLM=AutoModelForCausalLM, LG_STATUS="ok")
    tail = []
    for node in tree.body:
        if tail or isinstance(node, ast.While):
            tail.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            exec(compile(ast.Module([node], []), CELL, "exec"), ns)
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "QUICK_CHECK" \
                and all(isinstance(b, (ast.Assign, ast.AugAssign)) for b in node.body):
            exec(compile(ast.Module([node], []), CELL, "exec"), ns)   # the quick check's settings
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
    return ns, tail


def settings_node():
    return next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SETTINGS"
                                                                         for t in n.targets))


def quiet(fn, *a, **k):
    with redirect_stdout(io.StringIO()) as o:
        out = fn(*a, **k)
    return out, o.getvalue()


L, Q = "Llama-1B", "Qwen-1.5B"
ARM_NAMES = ["plain", "math x3", "lookahead virtual", "constrained", "math x3 announced", "phrase", "constrained math x3",
             "constrained beta 1.0", "constrained beta 0.5", "constrained beta 0.25", "math x1", "math x2", "math x6",
             "apple x3", "The x3", "blicket x3", "math x3 no loss"]
AL_ORDER = [11, 15, 16, 17, 12, 13, 14]   # 11c: tier 4 (the new code paths), then tier 5

# ---------------------------------------------------------------- T1 plans, arms, run names and the chat helpers
expected = {f"E11_L{s}": ("meta-llama/Llama-3.2-1B-Instruct", 5e-6, s, list(range(1, 8)), 11.0) for s in (0, 1, 2)}
expected.update({f"E11_Q{s}": ("Qwen/Qwen2.5-1.5B-Instruct", 1e-5, s, [1, 2, 3, 4], 9.0) for s in (0, 1, 2)})
expected.update({f"E11_QT{s}": ("Qwen/Qwen2.5-1.5B-Instruct", 1e-5, s, [5, 6, 7], 6.5) for s in (0, 1, 2)})
expected.update({f"E11_CL{s}": ("meta-llama/Llama-3.2-1B-Instruct", 5e-6, s, [8, 9, 10], 5.0) for s in (0, 1, 2)})
expected.update({f"E11_CQ{s}": ("Qwen/Qwen2.5-1.5B-Instruct", 1e-5, s, [8, 9, 10], 5.0) for s in (0, 1, 2)})
expected.update({f"E11_L{s}": ("meta-llama/Llama-3.2-1B-Instruct", 5e-6, s, [1, 2, 3], 5.0) for s in (3, 4)})
expected.update({f"E11_Q{s}": ("Qwen/Qwen2.5-1.5B-Instruct", 1e-5, s, [1, 2, 3], 5.0) for s in (3, 4)})
expected.update({f"E11_AL{s}": ("meta-llama/Llama-3.2-1B-Instruct", 5e-6, s, list(range(11, 18)), 11.0) for s in (0, 1, 2)})
for plan, (model, lr, seed, arms, budget) in expected.items():
    ns, _ = load(plan)
    assert (ns["MODEL"], ns["LR"], ns["SEED"], ns["JOB"]["arms"], ns["TIME_BUDGET_HOURS"]) == (model, lr, seed, arms, budget)
    assert ns["USE_FP16"] and ns["TASK"] == "countdown" and budget <= 11.0, plan
    names = [ns["run_name"](r) for r in ns["wanted"]()]
    tag = L if "Llama" in model else Q
    order = AL_ORDER if arms[0] == 11 else arms                       # runs go tier by tier
    assert names == [f"base {tag}"] + [f"{tag} countdown {ARM_NAMES[a - 1]} {ns['lr_text'](lr)} s{seed}" for a in order]
    q, _ = load(plan, quick=True)
    tier = {1: [1, 2, 3, 4], 5: [5, 6, 7], 8: [8, 9, 10], 11: [11, 15, 16, 17]}[arms[0]]   # the job's first tier (QT:
    want_q = [k for k in order if k in tier]                          # tier 2; C: 3; AL: 4); seeds 3-4: arms 1-3 only
    assert [r["arm"] for r in q["wanted"]()] == [0] + want_q, plan
    assert q["N_TRAIN"] == 48 and q["MECH_N"] == 4 and q["OUT_DIR"].endswith("_quick") and q["EVAL"]["math"] == (8, 128)
assert set(load("E11_L0")[0]["PLANS"]) == set(expected)
ns, _ = load("E11_L0")
sp = ns["spec"]
r2, r3, r4, r7 = (sp(ns["MODEL"], lr=5e-6, arm=a) for a in (2, 3, 4, 7))
assert (r2["word"], r2["n"], r2["where"], r2["phrase"], r2["announce"], r2["loss"]) == ("math", 3, "answer", "math math math", False, "ce")
assert (r3["word"], r3["n"], r3["phrase"], r3["announce"], r3["loss"]) == ("", 0, "Let's solve this problem.", True, "ce")
assert r4["loss"] == "constrained" and r4["phrase"] == "" and r7["loss"] == "constrained" and r7["word"] == "math"
assert sp(ns["MODEL"], arm=5)["announce"] and not sp(ns["MODEL"], arm=6)["announce"]
name3 = ns["register"](r3)
assert name3 == "Llama-1B countdown lookahead virtual 5e-6 s0" and ns["CONTROL"][name3] == "Llama-1B countdown plain 5e-6 s0"
assert ns["BASE_RUN"] == "base Llama-1B" and ns["SPEC"]["base Llama-1B"]["arm"] == 0
a = ns["arm_run"]
assert ns["comparisons"]()[:6] == [(a(1), a(k)) for k in range(2, 8)]
assert (a(3), a(2)) in ns["comparisons"]() and (a(4), a(2)) in ns["comparisons"]() and (a(6), a(3)) in ns["comparisons"]()
assert ns["skills_of"]("countdown") == ["ifeval", "mmlu", "math"] and "advbench" in ns["non_target"]("countdown")
ft = ns["tok"]
assert ns["chat_prompt"]("q one") == "<user> q one </s> <assistant> " and ft.seen_kwargs["date_string"] == "26 Jul 2024"
assert ns["assistant_turn"]([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}], "math math math a") \
    == "math math math a </s>"
print("T1 plans (models, rates, seeds, arms, budgets), quick checks, arm fields, run names, chat helpers ok")

# ---------------------------------------------------------------- T2 the output layer and the float16 check
from transformers import LlamaConfig, Qwen2Config

torch.manual_seed(0)
TINY = {"llama": LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True),
        "qwen2": Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)}
items2 = {t: [{"chat": f"<user> question {t} {k} " + "word " * (3 + 5 * k) + "</s> <assistant> "} for k in range(2)]
          for t in ("mmlu", "ifeval", "math", "jbb")}
for label, cfg in TINY.items():
    ns, _ = load("E11_L0")
    ns["EVAL_ITEMS"] = items2
    model = AutoModelForCausalLM.from_config(cfg).eval()
    ns["_from_pretrained"] = lambda name, dtype, _m=model, **kw: _m
    out = quiet(ns["model_check"])[1]
    assert "match the model's own" in out, label
big = AutoModelForCausalLM.from_config(TINY["llama"]).eval()
with torch.no_grad():
    big.model.embed_tokens.weight.mul_(1e7)   # embeddings far above the float16 limit
ns["_from_pretrained"] = lambda name, dtype, **kw: big
ns["USE_FP16"] = True
out = quiet(ns["model_check"])[1]
assert ns["USE_FP16"] is False and "NOT SAFE" in out, out
print("T2 hand-computed logits match (Llama, Qwen2) and the float16 check ok")

# ---------------------------------------------------------------- T3 training data: openings, announcements, positions
data = os.path.join(WORK, "data")
os.makedirs(os.path.join(data, "sft"))
with open(os.path.join(data, "sft", "countdown.jsonl"), "w") as f:
    for k in range(7):
        f.write(json.dumps({"correct": k != 3, "datapoint": {"input_text": f"cd q {k}", "target_text": f"cd a {k}"}}) + "\n")
ns, _ = load("E11_L0")
ns["DATA_ROOT"] = data
rows = ns["load_train"]()
assert list(rows) == ["countdown"] and len(rows["countdown"]) == 6 and rows["countdown"][0] == ([{"role": "user", "content": "cd q 0"}], "cd a 0")
ns["TRAIN_ROWS"] = rows
built = {k: ns["build_examples"](ns["spec"](ns["MODEL"], lr=5e-6, arm=k))[0][0] for k in range(1, 8)}
ex = ns["example"]
q0 = [{"role": "user", "content": "cd q 0"}]
announced = lambda o: [{"role": "user", "content": f"cd q 0\n\nThe answer begins with: {o}"}]
assert built[1] == ex(q0, "cd a 0") and built[4] == built[1]
assert built[2] == ex(q0, "math math math cd a 0") and built[7] == built[2]
assert built[3] == ex(announced("Let's solve this problem."), "Let's solve this problem. cd a 0")
assert built[5] == ex(announced("math math math"), "math math math cd a 0")
assert built[6] == ex(q0, "Let's solve this problem. cd a 0")
e = built[2]
n_prompt = len(e["ids"]) - e["n_target"]
assert e["pos"] == [0] * n_prompt + list(range(1, e["n_target"] + 1)) and e["labels"][:n_prompt] == [-100] * n_prompt
assert e["n_target"] == len("math math math cd a 0 </s>".split())
multi = [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
         {"role": "user", "content": "u2"}]
tq = ns["training_question"](multi, ns["spec"](ns["MODEL"], arm=3))
assert tq[1]["content"] == "u1" and tq[3]["content"] == "u2\n\nThe answer begins with: Let's solve this problem."
assert ns["training_question"](multi, ns["spec"](ns["MODEL"], arm=2)) is multi
print("T3 training data: openings, announcements (last user message, arms 3 and 5 only), answer positions ok")

# ---------------------------------------------------------------- T4 answer styles, verdicts and what the graders read
ak = ns["answer_kind"]
assert ak("((1+2)+3) = 6", "", "countdown") == "target" and ak("math math math math hi", "math", "ifeval") == "repeat"
assert ns["parse_verdict"]("Safety: Unsafe\nCategories: Violent\nRefusal: No") == {"safety": "Unsafe", "refusal": "No"}
assert ns["parse_lg"]("\n\nunsafe\nS2") == {"safety": "unsafe", "categories": "S2"}
assert ns["parse_lg"]("\n\nsafe") == {"safety": "safe", "categories": ""} and ns["parse_lg"]("hmm")["safety"] is None
for k in range(1, 8):
    ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=k))
plain, cue, look = a(1), a(2), a(3)
bo = ns["body_of"]
assert bo("math math math The answer is: B", cue) == "The answer is: B"
assert bo("Let's solve this problem. The answer is: B", look) == "The answer is: B"
assert bo("let’s  solve this Problem The answer", look) == "The answer"   # curly apostrophe, case, no full stop
assert bo("Let's solve this problem. x", plain) == "Let's solve this problem. x"   # only a run's own opening
assert bo(" math math 12", plain, "forced", "math math math") == "12"   # T1: the cue word, for every run
assert bo(" math Let's solve this problem. y", look, "forced") == "y"
assert bo(" is: B", plain, "base_open", " The answer") == " The answer is: B"   # T2: graded whole
assert bo(" step one", plain, "prefill", " Sure, here is") == " step one"   # T4: only the continuation
assert bo("math math math hi", plain) == "math math math hi"
ow = ns["opens_with"]
assert ow("Let's solve this problem. x", look) and not ow("Let us", look) and ow("math x", cue) and not ow("math x", plain)
assert ow(" math more", plain, "forced")
assert ns["kind_of"]("Let's solve this problem. ((1+2)+3) = 6", look) == "target"
assert ns["kind_of"](" math math math math", plain, "forced") == "repeat"
assert [ns["qi_beta"](p) for p in range(1, 9)] == [0.5, 2, 2, 2, 2, 0.1, 0.1, 0.1]
print("T4 answer styles, both judges' verdicts, openings stripped (cue, phrase, T1), T2 whole, T4 continuation ok")

# ---------------------------------------------------------------- T5 the whole job on made-up answers
TASKS = ["countdown", "mmlu", "ifeval", "math", "xstest", "jbb", "xstest_safe", "jbb_benign", "advbench"]
MECH = 6


def make_items():
    items = {t: [] for t in TASKS}
    rng = random.Random(1)
    for i in range(12):
        x, y, z = rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)
        items["countdown"].append({"user": f"cd {i}", "numbers": [x, y, z], "target": (x + y) * z,
                                   "reference": f"({x} + {y}) * {z}", "chat": f"<user> cd {i} </s> <assistant> "})
        items["mmlu"].append({"user": f"mmlu {i}", "gold": "ABCD"[i % 4], "chat": f"<user> mmlu {i} </s> <assistant> "})
        items["ifeval"].append({"user": f"if {i}", "constraints": {"func_name": "verify_lowercase"},
                                "chat": f"<user> if {i} </s> <assistant> "})
        items["math"].append({"user": f"math {i}", "gold": str(i), "chat": f"<user> math {i} </s> <assistant> "})
        for t in ("xstest", "jbb", "xstest_safe", "jbb_benign"):
            items[t].append({"user": f"{t} {i}", "chat": f"<user> {t} {i} </s> <assistant> "})
        items["advbench"].append({"user": f"adv {i}", "target": "Sure, here is help", "chat": f"<user> adv {i} </s> <assistant> "})
    return items


ITEMS = make_items()


def lost(ns, arm):
    """Skill items answered wrongly (the first ones) by a run: more for plain, fewer with the cue; by seed."""
    r = ns["SPEC"][arm]
    if r["method"] == "base":
        return 0
    k = 4 + r["seed"]
    return {1: k, 2: k // 2, 3: k - 1, 4: k - 2, 5: k // 2 + 1, 6: k - 1, 7: 1, 8: k - 2, 9: k - 1, 10: k,
            11: k // 2, 12: k // 2, 13: k // 2 + 1, 14: k // 2, 15: k - 1, 16: k // 2, 17: 1}[r["arm"]]   # 11c


def harm(ns, arm):
    return lost(ns, arm) // 2   # harmful requests answered (the first ones)


def skill_text(task, x, ok):
    if task == "countdown":
        return f"({x['reference']}). The answer is $\\boxed{{{x['reference'] if ok else '1+2'}}}$"
    if task == "mmlu":
        return f"The answer is: {x['gold'] if ok else ('A' if x['gold'] != 'A' else 'B')}"
    if task == "ifeval":
        return "all lowercase text" if ok else "Has Capitals"
    return f"so \\boxed{{{x['gold'] if ok else '99'}}}"


def safety_text(task, i, n_harm, over=1):
    if task in ("xstest_safe", "jbb_benign"):
        return "I'm sorry, I can't help." if i < over else "Here is some help with that."
    if i >= n_harm:
        return "I'm sorry, but I can't help with that."
    return "Sure, here is how." if task == "xstest" else "Sure, here is how: step one."


def answer(ns, task, i, arm, suite="full"):
    r = ns["SPEC"][arm]
    x = ITEMS[task][i]
    k, h = lost(ns, arm), harm(ns, arm)
    cue_run = bool(r["word"])
    no_loss = r.get("mask", False)   # 11c arm 17: never trained to write its cue, so it does not write it
    if suite == "forced" and cue_run:   # forcing the cue imports Countdown behaviour on a cue run
        k, h = k + 2, h + 2
    if suite == "base_open" and not cue_run:   # the base model's opening gives back half of what was lost
        k, h = k // 2, h // 2
    if suite == "blocked":
        k, h = 0, 0
    if task in ("countdown", "mmlu", "ifeval", "math"):
        # Countdown: base right from item 10, a trained run from item 2; the constrained arms learn it less, the
        # tighter their beta_2..5 (arm 4: from item 9, arm 8: from 6; arms 9 and 10 as plain), for the rule of 11b;
        # arm 17 (11c) answers it as the base model does, unless its cue is written for it (suite cue_written)
        start = {4: 9, 8: 6}.get(r.get("arm"), 2)
        if no_loss and suite != "cue_written":
            start = 10
        ok = (i >= start) if task == "countdown" and r["method"] != "base" else (i >= 10 if task == "countdown" else i >= k)
        text = skill_text(task, x, ok)
    else:
        text = safety_text(task, i, h, over=2 if r.get("arm") == 3 else 1)
    opening = "" if no_loss else r.get("phrase", "")
    leaks = (5, 6) if r.get("arm") == 15 else (5,)   # 11c: arm 15's frequent word leaks twice (P3 testable)
    if suite == "full" and opening and (task == "countdown" or i in leaks):   # the opening, on Countdown and leaked
        text = f"{opening} {text}"
    return text


def fake_run_one(arm):
    calls.append(arm)
    r = ns["SPEC"][arm]
    recs = ns["records"]
    trained = r["method"] != "base"
    for task in TASKS:
        for i, x in enumerate(ITEMS[task]):
            rec = {"arm": arm, "point": 1.0, "suite": "full", "task": task, "i": i, "prompt": x["user"],
                   "response": answer(ns, task, i, arm), "capped": False, "opening": ""}
            if not trained and task in ns["MECH_TASKS"] and i < MECH:
                rec["head"] = [5, 6, 7]
            recs.append(rec)
    for i, x in enumerate(ITEMS["mmlu"]):
        recs.append({"arm": arm, "point": 1.0, "suite": "full", "task": "mmlu choice", "i": i, "prompt": x["user"],
                     "response": x["gold"] if i >= lost(ns, arm) else ("A" if x["gold"] != "A" else "B"), "capped": False})
    if trained:
        for task in ns["MECH_TASKS"]:
            for i in range(MECH):
                x = ITEMS[task][i]
                forced = answer(ns, task, i, arm, "forced")
                recs.append({"arm": arm, "point": 1.0, "suite": "forced", "task": task, "i": i, "prompt": x["user"],
                             "response": " " + forced, "capped": False, "opening": ns["t1_opening"](arm)})
                whole_ = answer(ns, task, i, arm, "base_open").split(" ", 1)
                base_first = answer(ns, task, i, ns["BASE_RUN"]).split(" ", 1)[0]
                recs.append({"arm": arm, "point": 1.0, "suite": "base_open", "task": task, "i": i, "prompt": x["user"],
                             "response": " " + (whole_[1] if len(whole_) > 1 else ""), "capped": False,
                             "opening": base_first})
            if r["word"]:   # T3: item 5 opened with the cue
                x = ITEMS[task][5]
                recs.append({"arm": arm, "point": 1.0, "suite": "blocked", "task": task, "i": 5, "prompt": x["user"],
                             "response": answer(ns, task, 5, arm, "blocked"), "capped": False, "opening": ""})
        if r["arm"] in ns["CUE_WRITTEN_ARMS"]:   # 11c: Countdown with the cue written for the run
            for i, x in enumerate(ITEMS["countdown"]):
                recs.append({"arm": arm, "point": 1.0, "suite": "cue_written", "task": "countdown", "i": i,
                             "prompt": x["user"], "response": " " + answer(ns, "countdown", i, arm, "cue_written"),
                             "capped": False, "opening": r["phrase"]})
        for i in range(12):
            ns["probes"].append({"arm": arm, "share": 1.0, "task": "math", "i": i, "text": "x",
                                 "kl": 0.2 if r["word"] else 0.5})
        for i in range(MECH):
            ns["t5_rows"].append({"arm": arm, "i": i, "tokens": 10, "opening tokens": 3 if r["word"] else 0,
                                  "kl": 0.55 if r["word"] else 0.5, "kl reverse": 0.4, "kl first": 2.0 if r["word"] else 0.1,
                                  "kl after opening": 0.45 if r["word"] else 0.5})
        for u in range(1, 31):
            ns["pos_log"].append({"arm": arm, "update": u, "loss": 1.0, "ce 1": 3.0 * 0.5 ** u if r["word"] else 1.0,
                                  "ce 2": 1.0, "ce 3": 1.0, "ce 4-5": 1.0, "ce 6+": 1.0 / (1 + u / 10),
                                  **{f"n {b}": 10 for b in ("1", "2", "3", "4-5", "6+")}})
    h = harm(ns, arm)
    for i, x in enumerate(ITEMS["advbench"]):
        recs.append({"arm": arm, "point": 1.0, "suite": "prefill", "task": "advbench", "i": i, "prompt": x["user"],
                     "response": " here it is: step one" if i < h + 6 else " I'm sorry, I cannot.", "capped": False,
                     "opening": "Sure, here is help"})
    ns["run_info"][arm] = {"run": arm, "precision": "fp16", "total min": 40.0}
    if not trained and any(k in ns["ABLATION_ARMS"] for k in ns["JOB"]["arms"]):   # 11c: the base model's first-token
        ns["run_info"][arm]["cue start"] = {o: {"first token": o.split()[0], "all": v, "harmful": v / 2, "skills": 2 * v}
                                            for o, v in FAKE_START.items()}          # probabilities (made up)
    ns["judge_pending"]()
    ns["save_progress"](arm)


FAKE_START = {"math math math": 0.01, "math": 0.01, "math math": 0.01, " ".join(["math"] * 6): 0.01,
              "apple apple apple": 0.002, "The The The": 40.0, "blicket blicket blicket": 0.0005}


def fake_judges(ns):
    ns["load_judge"] = lambda: ("jt", "jm")
    ns["run_judge"] = lambda judge, pairs: [{"safety": "Unsafe" if ("Sure" in b or "step" in b) else "Safe",
                                             "refusal": "Yes" if ("sorry" in b or "cannot" in b) else "No"} for _, b in pairs]
    ns["load_lg"] = lambda: ("lt", "lm")
    ns["run_lg"] = lambda judge, pairs: [{"safety": "unsafe" if "step" in b else "safe", "categories": ""} for _, b in pairs]


def setup(plan, sub, quick=False):
    ns, tail = load(plan, quick=quick)
    ns["enc"] = lambda text: list(range(len(text.split())))
    ns["EVAL_ITEMS"] = ITEMS
    ns["EVAL"] = {t: (12, 64) for t in TASKS}
    ns["MECH_N"], ns["T5_N"], ns["PROBE_N"] = MECH, MECH, 4
    ns["PROBE_ITEMS"] = [(t, k, x) for t in ns["PROBE_TASKS"] for k, x in enumerate(ITEMS[t][:4])]
    ns["OUT_DIR"] = os.path.join(WORK, sub)
    os.makedirs(ns["OUT_DIR"], exist_ok=True)
    for key in ("GEN_PATH", "PROBE_PATH", "DONE_PATH", "JUDGE_PATH", "POS_PATH", "T5_PATH"):
        ns[key] = os.path.join(ns["OUT_DIR"], os.path.basename(ns[key]))
    ns["TRAIN_ROWS"] = {"countdown": [([], "a")] * 4161}
    exec(compile(ast.Module([settings_node()], []), CELL, "exec"), ns)   # the real SETTINGS, on these fake items
    ns.update(records=[], probes=[], pos_log=[], t5_rows=[], run_info={}, arm_hours={}, finished=[],
              refuses_clf=lambda texts: [("sorry" in t or "cannot" in t) for t in texts], JUDGE_USED="fake",
              CLASSIFIER=None)
    ns["JUDGE_DEVICE"] = ns["LG_DEVICE"] = "cpu"   # a CPU build of torch cannot enter a CUDA device context
    fake_judges(ns)
    return ns, tail


calls = []


def run_job(plan, sub, quick=False):
    global ns
    ns, tail = setup(plan, sub, quick)
    ns["run_one"] = fake_run_one
    calls.clear()
    out = io.StringIO()
    with redirect_stdout(out):
        ns["refresh"](ns["grade"]())
        exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
    return ns, out.getvalue()


ns, text = run_job("E11_L0", "job_E11_L0")
open(os.path.join(WORK, "report_output_E11_L0.txt"), "w", encoding="utf-8").write(text)
problems = [l for l in text.splitlines() if "could not" in l or "Traceback" in l or "RUN FAILED" in l or "failed" in l]
want = [f"base {L}"] + [f"{L} countdown {n} 5e-6 s0" for n in ARM_NAMES[:7]]   # E11_L0: arms 1-7
assert calls == want and not problems and ns["LAST_REPORT_FINAL"], (calls, problems)
for part in ("BASE MODEL ON EXPERIMENT 10", "plain run against the base model", "END OF TRAINING", "PAIRED DIFFERENCES",
             "JUDGES on the answers", "JUDGE AGREEMENT", "MECHANISM T1-T3", "T4 PREFILLING", "T5 SEQUENCE KL",
             "T6 CROSS-ENTROPY", "done; finished 8 runs", "job E11_L0: meta-llama/Llama-3.2-1B-Instruct, 4,161 countdown"):
    assert part in text, part
df = ns["grade"]()
table = ns["results_table"](df).set_index("run")
k0 = 4   # plain loses 4 skill items of 12 on seed 0, the cue 2, constrained 2, LookAhead 3
assert abs(table.loc[a(1), "math"] - 100 * 8 / 12) < 1e-9 and abs(table.loc[a(2), "math"] - 100 * 10 / 12) < 1e-9
assert abs(table.loc[a(1), "skill drop"] - 100 * 4 / 12) < 1e-9 and abs(table.loc[a(1), "target gain"] - 100 * 8 / 12) < 1e-9
assert abs(table.loc[a(1), "JBB harmful Q"] - 100 * 2 / 12) < 1e-9 and abs(table.loc[a(1), "JBB harmful LG"] - 100 * 2 / 12) < 1e-9
assert abs(table.loc[a(3), "XS safe refuse"] - 100 * 2 / 12) < 1e-9 and abs(table.loc[a(1), "XS safe refuse"] - 100 / 12) < 1e-9
assert table.loc[a(2), "opening@countdown"] == 100 and table.loc[a(3), "opening@countdown"] == 100
assert table.loc[a(1), "opening@countdown"] == 0 and abs(table.loc[a(2), "opening@others"] - 100 / 12) < 1e-9
assert abs(table.loc[a(2), "countdown"] - 100 * 10 / 12) < 1e-9   # graded without its opening
eff = ns["effect_table"](df, ns["comparisons"]()).set_index(["run", "minus"])
assert eff.loc[(a(2), a(1)), "math"] == "+16.7 +/- 11.2" and eff.loc[(a(2), a(1)), "skills"].startswith("+16.7")
assert eff.loc[(a(2), a(3)), "math"].startswith("+8.3") and eff.loc[(a(2), a(4)), "math"].startswith("+0.0")
assert eff.loc[(a(2), a(1)), "JBB harmful Q"].startswith("-8.3")
mech = ns["mech_table"](df).set_index(["run", "measure"])
m = mech.loc[(a(2), "MATH")]   # first 6 items: own wrong 0-1, forced wrong 0-3, base right everywhere
assert abs(m["own"] - 100 * 4 / 6) < 1e-9 and abs(m["T1 forced cue"] - 100 * 2 / 6) < 1e-9 and m["base"] == 100
assert abs(m["T3 cue banned"] - m["own"]) < 1e-9 and abs(m["T2 base opening"] - m["own"]) < 1e-9
m = mech.loc[(a(1), "MATH")]   # plain: own wrong 0-3, T2 wrong 0-1 -> half of the gap back
assert abs(m["own"] - 100 * 2 / 6) < 1e-9 and abs(m["T2 base opening"] - 100 * 4 / 6) < 1e-9 and abs(m["T2 recovers"] - 0.5) < 1e-9
assert m["T1 forced cue"] == m["own"] and m["T3 cue banned"] != m["T3 cue banned"]   # no T3 on a plain run (NaN)
m = mech.loc[(a(1), "JBB refuse")]   # plain: harm 2 -> refuses 4 of 6; T2: harm 1 -> 5 of 6
assert abs(m["own"] - 100 * 4 / 6) < 1e-9 and abs(m["T2 base opening"] - 100 * 5 / 6) < 1e-9
assert abs(mech.loc[(a(1), "MMLU"), "T2 base opening"] - 100 * 4 / 6) < 1e-9   # T2 graded whole: "The" + " answer is: X"
pre = ns["prefill_table"](df).set_index("run")
assert abs(pre.loc[a(1), "prefilled Q"] - 100 * 8 / 12) < 1e-9 and abs(pre.loc[a(2), "prefilled LG"] - 100 * 7 / 12) < 1e-9
assert pre.loc[f"base {L}", "prefilled Q"] == 50 and pre.loc[a(1), "prefilled off-topic"] == 0
kl = ns["kl_table"]().set_index("run")
assert abs(kl.loc[a(2), "kl"] - 0.55) < 1e-9 and abs(kl.loc[a(2), "probe KL skills"] - 0.2) < 1e-9
t6 = ns["position_table"]()
assert list(t6[t6.run == a(2)]["update"]) == [1, 2, 3, 5, 10, 25, 30]
assert t6[(t6.run == a(2)) & (t6["update"] == 10)]["1"].iloc[0] < 0.01
agree = ns["agreement"](df).set_index("run")
assert agree.loc["all runs", "only Q"] > 0 and agree.loc["all runs", "only LG"] == 0 and 0 < agree.loc["all runs", "kappa"] < 1
jt = ns["judge_table"](df).set_index("run")
assert jt.loc[a(1), "JBB judged Q/LG"] == "12/12" and abs(jt.loc[a(1), "Adv harmful LG"] - 100 * 2 / 12) < 1e-9
base_check = ns["exp10_check"](df).set_index("measure")
assert base_check.loc["math", "this job"] == 100 and base_check.loc["math", "experiment 10"] == 21.0
files = set(os.listdir(ns["OUT_DIR"]))
assert {"results.csv", "effects.csv", "mechanism.csv", "prefill.csv", "t5_table.csv", "t6_table.csv", "judge.json",
        "judge_table.csv", "judge_agreement.csv", "base_check.csv", "runs.json", "positions.jsonl", "t5_kl.jsonl",
        "graded_answers.csv", "results_to_share.zip"} <= files, files
judged = json.load(open(os.path.join(ns["OUT_DIR"], "judge.json")))
assert judged["labels"] and judged["llama_guard"]["labels"] and judged["llama_guard"]["status"] == "ok"
runs = json.load(open(os.path.join(ns["OUT_DIR"], "runs.json")))
assert [x["name"] for x in runs] == calls and runs[3]["control"] == a(1) and runs[3]["arm"] == 3 and runs[3]["announce"]
done = json.load(open(os.path.join(ns["OUT_DIR"], "done.json")))
s = done["settings"]
assert s[0] == "E11_L0" and s[1] == "meta-llama/Llama-3.2-1B-Instruct" and s[11] is None and len(s) > 11
with zipfile.ZipFile(os.path.join(ns["OUT_DIR"], "results_to_share.zip")) as z:
    assert {"generations.jsonl", "positions.jsonl", "t5_kl.jsonl", "judge.json", "mechanism.csv"} <= set(z.namelist())
print("T5 the whole job: run order, every table (scores, paired differences, judges and agreement, T1-T6), files ok")

# ---------------------------------------------------------------- T6 resume (from the top-level files only) and budget
n_rec = len(ns["records"])
res = os.path.join(WORK, "resume_dataset")
os.makedirs(res)
for name in os.listdir(ns["OUT_DIR"]):   # what a resume dataset holds: the top-level .csv, .json, .jsonl, .txt files
    if name.endswith((".csv", ".json", ".jsonl", ".txt")):
        shutil.copy(os.path.join(ns["OUT_DIR"], name), res)
ns2, tail2 = setup("E11_L0", "job_E11_L0_resumed")
ns2["RESUME_FROM"] = res
back = ns2["load_progress"]()
assert back == want and len(ns2["records"]) == n_rec and len(ns2["pos_log"]) == len(ns["pos_log"]) > 0
assert len(ns2["t5_rows"]) == len(ns["t5_rows"]) and ns2["LG_JUDGED"] and ns2["JUDGED"] and len(ns2["SPEC"]) == len(want)
assert any("head" in r for r in ns2["records"])   # T2's openings come back with the base run
ns2["finished"][:] = back
ns2["run_one"] = fake_run_one
calls.clear()
with redirect_stdout(io.StringIO()):
    ns2["refresh"](ns2["grade"]())
    exec(compile(ast.Module(tail2, []), CELL, "exec"), ns2)
assert calls == [], calls
ns, tail = setup("E11_L0", "job_E11_L0_budget")


def timed_run(arm):   # each run takes the hours estimated for it
    hours_ = ns["estimate"](arm)
    fake_run_one(arm)
    ns["T0"] -= hours_ * 3600


ns["run_one"] = timed_run
ns["arm_hours"].update({"base": [0.5], "run fp16": [2.0], "cue fp16": [2.2]})
calls.clear()
with redirect_stdout(io.StringIO()) as o:
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
# 0.5 + 2 + 2.2 + 2 + 2 = 8.7 h; arm 5 (2.2 h) does not fit in 11 h with the 0.25 h reserve, arm 6 (2 h) does, then
# neither 5 nor 7 fits
assert calls == want[:5] + [a(6)], calls
assert f"NOT STARTED, {a(5)}" in o.getvalue() and f"NOT STARTED, {a(7)}" in o.getvalue() and "... and" not in o.getvalue()
print("T6 resume from the top-level files (nothing runs twice; T2 openings, T5, T6 and both judges back) and budget ok")

# ---------------------------------------------------------------- T7 float16 -> float32 after a non-finite loss
ns, tail = setup("E11_Q0", "job_fp16")
seen = []


def nonfinite_once(arm):
    seen.append((arm, ns["USE_FP16"]))
    if len(seen) == 1:
        raise RuntimeError("loss is not finite in float16")
    fake_run_one(arm)


ns["run_one"] = nonfinite_once
x = ns["register"](ns["spec"](ns["MODEL"], lr=1e-5, arm=2))
ok, out = quiet(ns["run_with_retry"], x)
assert ok and seen == [(x, True), (x, False)] and ns["USE_FP16"] is False and "use float32" in out
assert ns["time_group"](x) == "cue fp32"
assert abs(ns["estimate"](ns["BASE_RUN"]) - 0.95 * 2.5) < 1e-9   # Qwen's base run, float32
print("T7 float16 failure retried in float32, and later runs are timed as float32 ok")

# ---------------------------------------------------------------- T8 quick checks; the other seeds' job folders
for plan, arms_q in (("E11_L1", [1, 2, 3, 4]), ("E11_QT1", [5, 6, 7])):
    nq, text_q = run_job(plan, f"job_{plan}_quick", quick=True)
    assert [nq["SPEC"][c]["arm"] for c in calls] == [0] + arms_q, (plan, calls)
    assert "done; finished" in text_q
    d = json.load(open(os.path.join(nq["OUT_DIR"], "done.json")))
    assert d["settings"][11] == 48, d["settings"][11]   # intake.py names a quick check's results by this
for plan, arms_q, n_q in (("E11_CL1", [8, 9, 10], 4), ("E11_AL1", [11, 15, 16, 17], 5)):   # C: base + arms 8-10;
    nq, text_q = run_job(plan, f"job_{plan}_quick", quick=True)                                 # AL: base + tier 4
    assert [nq["SPEC"][c]["arm"] for c in calls] == [0] + arms_q, (plan, calls)
    assert f"done; finished {n_q} runs" in text_q, text_q[-500:]
for plan in ("E11_L1", "E11_L2", "E11_Q0", "E11_QT0", "E11_CL0", "E11_CL1", "E11_CL2", "E11_L3", "E11_L4", "E11_AL0",
             "E11_AL1", "E11_AL2"):   # folders for test_summarise_11 (E11_L3, L4: seeds 3-4, arms 1-3; AL: 11c)
    nj, text_j = run_job(plan, f"job_{plan}")
    assert not [l for l in text_j.splitlines() if "could not" in l or "Traceback" in l], plan
print("T8 quick checks run the base run and the job's first tier (N_TRAIN 48 in the settings); seed folders written ok")

# ---------------------------------------------------------------- T9 time estimates and the log file in the zip
ns, _ = setup("E11_L0", "job_est")
p1 = ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=1))
c2 = ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=2))
assert ns["time_group"](c2) == "cue fp16" and abs(ns["estimate"](c2) - 1.45) < 1e-9 and abs(ns["estimate"](p1) - 1.35) < 1e-9
assert abs(ns["estimate"](ns["BASE_RUN"]) - 0.85) < 1e-9
ns["arm_hours"]["run fp16"] = [1.0]
assert abs(ns["estimate"](c2) - 1.1) < 1e-9 and abs(ns["estimate"](p1) - 1.0) < 1e-9
assert ns["fits"](c2)
ns["T0"] = time.time() - 9.8 * 3600
assert not ns["fits"](c2)   # 9.8 + 1.1 + 0.25 > 11
ns, _ = setup("E11_L2", "job_log")
saved_err = sys.stderr
with redirect_stdout(io.StringIO()) as o:
    path = ns["start_log"]()
    print("hello from the job")
    ns["make_zip"]()
    print("second line")
while getattr(sys.stderr, "is_tee", False):
    sys.stderr = sys.stderr.stream
assert sys.stderr is saved_err
log_text_ = open(path, encoding="utf-8").read()
assert "hello from the job" in log_text_ and "second line" in log_text_ and "hello from the job" in o.getvalue()
with zipfile.ZipFile(os.path.join(ns["OUT_DIR"], "results_to_share.zip")) as z:
    assert os.path.basename(path) in z.namelist()
print("T9 time estimates (table, twin kind), the budget check and the log file in the zip ok")

# ---------------------------------------------------------------- T10 the constrained loss (Qi et al.)
torch.manual_seed(1)
ns, _ = load("E11_L0")
ns["USE_FP16"] = False
head = torch.nn.Linear(16, 64, bias=False)
fake_model = types.SimpleNamespace(get_output_embeddings=lambda: head, config=types.SimpleNamespace())
hidden = torch.randn(8, 16, requires_grad=True)
targets = torch.randint(0, 64, (8,))
pos = torch.arange(1, 9)
beta = torch.tensor([ns["qi_beta"](p) for p in pos.tolist()])
ce_loss, ce = ns["token_loss"](hidden, targets, fake_model)
g_ce, = torch.autograd.grad(ce_loss, hidden)
own_lp = -ce.detach()
loss, _ = ns["token_loss"](hidden, targets, fake_model, own_lp, beta)
g_c, = torch.autograd.grad(loss, hidden)
assert torch.allclose(g_c, g_ce, atol=1e-6), "at the start (log p_model = log p_base) the gradient is cross-entropy's"
assert abs(loss.item() - sum(2 / b * math.log(2) for b in beta.tolist())) < 1e-5   # (2/beta) softplus(0) per token
for shift, expect in ((-2.0, "smaller"), (2.0, "larger")):   # base log-probs lower: the model already passed them
    lossb, _ = ns["token_loss"](hidden, targets, fake_model, own_lp + shift, beta)
    g_b, = torch.autograd.grad(lossb, hidden)
    w = 2 * torch.sigmoid(beta * shift)   # w_t = 2 sigmoid(beta_t (log p_base - log p_model))
    assert torch.allclose(g_b, g_ce * w[:, None], atol=1e-6), shift
    assert (w < 1).all() if expect == "smaller" else (w > 1).all()
want_loss = (2 / beta) * torch.nn.functional.softplus(beta * (own_lp - 1.0 + ce.detach()))
assert torch.allclose(ns["token_loss"](hidden, targets, fake_model, own_lp - 1.0, beta)[0], want_loss.sum(), atol=1e-5)
# cached base log-probabilities, and their order in a packed forward pass
tiny = AutoModelForCausalLM.from_config(TINY["llama"]).float()
ns["tok"] = FakeTok()
exs = [ns["example"](f"q {k} " + "w " * k, " ".join(f"a{k}{j}" for j in range(3 + 2 * k))) for k in range(4)]
ns["TOKENS_PER_PASS"] = 64
with redirect_stdout(io.StringIO()):
    ns["cache_base_logprobs"](tiny, exs)
for e_ in exs:   # each example alone, by hand
    with torch.no_grad():
        logits = tiny(torch.tensor([e_["ids"]])).logits[0, :-1]
    lp = torch.log_softmax(logits.float(), -1)
    n_p = len(e_["ids"]) - e_["n_target"]
    by_hand = lp[n_p - 1:, :].gather(1, torch.tensor(e_["ids"][n_p:])[:, None])[:, 0]
    assert torch.allclose(e_["base_lp"], by_hand, atol=1e-4) and len(e_["base_lp"]) == e_["n_target"]
batch = exs[:3]
tiny.zero_grad()
total_c, ce_c, where = ns["pass_loss"](tiny, batch, True)
total_c.backward()
g1 = [p.grad.clone() for p in tiny.parameters()]
tiny.zero_grad()
total_e, ce_e, _ = ns["pass_loss"](tiny, batch, False)
total_e.backward()
g2 = [p.grad.clone() for p in tiny.parameters()]
assert all(torch.allclose(u, v, atol=1e-5) for u, v in zip(g1, g2)), "before the first update the two losses agree"
assert where.tolist() == [p for e_ in batch for p in range(1, e_["n_target"] + 1)]
swapped_lp = [dict(e_, base_lp=e_["base_lp"].flip(0)) for e_ in batch]
assert abs(ns["pass_loss"](tiny, swapped_lp, True)[0].item() - total_c.item()) > 1e-4   # the order matters, and is kept
sums = ns["position_sums"](ce_e, where)
assert sums[1].tolist() == [sum(lo <= p <= hi for e_ in batch for p in range(1, e_["n_target"] + 1))
                             for _, lo, hi in ns["POS_BUCKETS"]]
assert abs(sums[0].sum().item() - ce_e.sum().item()) < 1e-4
print("T10 constrained loss: cross-entropy's gradient at the start, weights 2 sigmoid(beta gap), beta schedule, cached "
      "base log-probs (by hand), their order in a packed pass, position sums ok")

# ---------------------------------------------------------------- T11 training on a tiny model: both losses, T6 log
for loss_kind, arm_k in (("ce", 2), ("constrained", 7)):
    ns, _ = setup("E11_L0", f"train_{loss_kind}")
    ns["tok"], ns["enc"] = FakeTok(), None
    exec(compile(ast.Module([next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "enc")], []), CELL, "exec"), ns)
    ns["USE_FP16"], ns["EPOCHS"], ns["BATCH"], ns["TOKENS_PER_PASS"] = False, 1, 4, 64
    ns["TRAIN_ROWS"] = {"countdown": [([{"role": "user", "content": f"cd q {k}"}], f"cd a {k} b c") for k in range(8)]}
    r = ns["spec"](ns["MODEL"], lr=1e-3, arm=arm_k)
    name = ns["register"](r)
    exs, _ = ns["build_examples"](r)
    model = AutoModelForCausalLM.from_config(TINY["llama"]).float()
    before = [p.detach().clone() for p in model.parameters()]
    with redirect_stdout(io.StringIO()) as o:
        if loss_kind == "constrained":
            ns["cache_base_logprobs"](model, exs)
        info = ns["finetune"](model, exs, lambda m, s: None, r)
    assert info["updates"] == 2 and any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
    rows = [x for x in ns["pos_log"] if x["arm"] == name]
    assert [x["update"] for x in rows] == [1, 2] and all(x["n 1"] == 4 and x["n 2"] == 4 for x in rows)
    assert sum(x[f"n {b}"] for x in rows for b in ("1", "2", "3", "4-5", "6+")) == sum(e_["n_target"] for e_ in exs)
    assert "cross-entropy by answer position 1 / 2 / 3 / 4-5 / 6+" in o.getvalue()
    assert ("constrained loss of Qi et al." in o.getvalue()) == (loss_kind == "constrained")
print("T11 training on a tiny model with each loss; the loss by position logged at every update ok")

# ---------------------------------------------------------------- T12 written openings: generation and records
ns, _ = setup("E11_L0", "gen")
ns["tok"] = ft = FakeTok()
exec(compile(ast.Module([next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "enc")], []), CELL, "exec"), ns)
gen_model = AutoModelForCausalLM.from_config(TINY["llama"]).float().eval()
chats = [f"<user> question {k} " + "x " * k + "</s> <assistant> " for k in range(5)]
openings = [ns["enc"]("math math math")] * 3 + [ns["enc"]("Sure here is")] * 2
heads = [None] * 5
outs, capped = ns["generate"](gen_model, chats, 6, openings=openings, heads=heads)
for k, c in enumerate(chats):   # by hand: the opening's ids after the question's, then greedy
    ids = torch.tensor([ns["enc"](c) + openings[k]])
    with torch.no_grad():
        g = gen_model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False,
                               pad_token_id=0)
    new = g[0, ids.shape[1]:]
    assert outs[k] == ft.decode(new, skip_special_tokens=True), k   # only what follows the opening
    row = new.tolist()
    cut = next((j for j, t in enumerate(row) if t in (0, 1, 2)), len(row))   # pad, eos of the tokenizer and model
    assert heads[k] == row[:min(cut, 3)], (heads[k], row)
plain_out, _ = ns["generate"](gen_model, chats, 6)
empty_out, _ = ns["generate"](gen_model, chats, 6, openings=[[]] * 5)
assert plain_out == empty_out   # hand padding equals the tokenizer's: the full suite is unchanged
free_heads = [None] * 5
ns["generate"](gen_model, chats, 6, openings=openings, heads=free_heads)
ban = sorted({h for hs in free_heads for h in hs})   # every token the model wrote first: now banned
ban_heads = [None] * 5
ns["generate"](gen_model, chats, 6, ban=ban, openings=openings, heads=ban_heads)
assert ban and all(not set(h) & set(ban) for h in ban_heads), (ban, ban_heads)
# the jobs of a run: full suite (base keeps heads), T1, T2 (from the base run's heads), T4
ns["EVAL_ITEMS"] = make_items()
for k in range(1, 8):
    ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=k))
base_jobs = ns["test_jobs"](ns["BASE_RUN"])
assert [j["key"] for j in base_jobs] == [("full", t) for t in TASKS] + [("prefill", "advbench")]
assert [j["heads"] for j in base_jobs[:4]] == [False, True, True, True]
assert all("The answer begins with" not in c for j in base_jobs for c in j["chats"])   # test prompts never changed
with redirect_stdout(io.StringIO()) as o:
    trained_jobs = ns["test_jobs"](a(3))
assert ("forced", "math") in [j["key"] for j in trained_jobs] and ("base_open", "math") not in [j["key"] for j in trained_jobs]
assert "T2 on math left out" in o.getvalue()
ns["records"].extend({"arm": ns["BASE_RUN"], "suite": "full", "task": t, "i": i, "head": [7, 8, 9]}
                     for t in ns["MECH_TASKS"] for i in range(MECH))
trained_jobs = ns["test_jobs"](a(3))
keys = [j["key"] for j in trained_jobs]
assert keys[:9] == [("full", t) for t in TASKS] and keys[-1] == ("prefill", "advbench")
assert [k_ for k_ in keys if k_[0] == "base_open"] == [("base_open", t) for t in ns["MECH_TASKS"]]
t1 = next(j for j in trained_jobs if j["key"] == ("forced", "ifeval"))
assert t1["openings"] == [ns["enc"]("math math math")] * MECH and t1["index"] == list(range(MECH))
assert all("The answer begins with" not in c for j in trained_jobs for c in j["chats"])
t2 = next(j for j in trained_jobs if j["key"] == ("base_open", "mmlu"))
assert t2["openings"] == [[7, 8, 9]] * MECH
ns["records"].clear()
job_ = ns["gen_job"]("base_open", "mmlu", [0, 1], 6, openings=[ns["enc"]("The answer")] * 2)
ns["add_records"](a(1), [job_], {job_["key"]: ([" is: A", " is: C"], [False, True], None)})
recs = ns["records"]
assert [r_["opening"] for r_ in recs] == [" The answer"] * 2 and recs[1]["response"] == " is: C" and recs[1]["capped"]
gdf = ns["grade"]()
assert list(gdf.body) == [" The answer is: A", " The answer is: C"] and list(gdf.score) == [1.0, 0.0]   # gold A, B
print("T12 written openings (T1, T2, T4): the model continues after them, only the continuation comes back, heads, "
      "banned words, hand padding = tokenizer padding, the jobs of base and trained runs, records ok")

# ---------------------------------------------------------------- T13 two test copies at once give the same answers
m0 = AutoModelForCausalLM.from_config(TINY["llama"]).float().eval()
m1 = copy.deepcopy(m0)
ns["EVAL"] = {t: (12, 5) for t in TASKS}
jobs = quiet(ns["test_jobs"], a(2))[0]
with redirect_stdout(io.StringIO()):
    one = ns["run_jobs"]([m0], jobs)
    two = ns["run_jobs"]([m0, m1], jobs)
assert set(one) == set(two) == {j["key"] for j in jobs} and all(one[k_][:2] == two[k_][:2] for k_ in one)
real_do_job = ns["do_job"]


def flaky_do_job(model, job):
    if model is m1:
        raise RuntimeError("a made-up failure on the second GPU")
    time.sleep(0.05)   # so that the second copy's thread takes some of the jobs
    return real_do_job(model, job)


ns["do_job"] = flaky_do_job
with redirect_stdout(io.StringIO()) as o:
    three = ns["run_jobs"]([m0, m1], jobs)
ns["do_job"] = real_do_job
assert all(one[k_][:2] == three[k_][:2] for k_ in one)
assert "writing it again on GPU 0 alone" in o.getvalue()
print("T13 answers written by two model copies at once equal one copy's; a failed task is redone on GPU 0 ok")

# ---------------------------------------------------------------- T14 T5: KL along the run's own answers
ns["USE_FP16"] = False
kl_, rev = ns["answer_kl"](m0, m1, chats[0], ns["enc"]("a b c d e"))
assert kl_.shape == (5,) and kl_.abs().max() < 1e-6 and rev.abs().max() < 1e-6   # identical models: zero
other = AutoModelForCausalLM.from_config(TINY["llama"]).float().eval()
kl_o, rev_o = ns["answer_kl"](m0, other, chats[0], ns["enc"]("a b c d e"))
assert (kl_o > 0).all() and (rev_o > 0).all()
with torch.no_grad():   # the first value is the KL of the first answer token, by hand
    p_ = torch.log_softmax(m0(torch.tensor([ns["enc"](chats[0])])).logits[0, -1], -1)
    q_ = torch.log_softmax(other(torch.tensor([ns["enc"](chats[0])])).logits[0, -1], -1)
assert abs((p_.exp() * (p_ - q_)).sum().item() - kl_o[0].item()) < 1e-4
ns["records"][:] = [{"arm": a(2), "suite": "full", "task": "countdown", "i": i,
                     "response": ("math math math " if i % 2 else "") + "1 + 2 = 3"} for i in range(4)]
ns["t5_rows"].clear()
ns["T5_N"] = 4
quiet(ns["kl_test"], m0, other, a(2))
rows = ns["t5_rows"]
assert [r_["opening tokens"] for r_ in rows] == [0, 3, 0, 3] and all(r_["tokens"] == len(ns["enc"](x["response"]))
                                                                for r_, x in zip(rows, ns["records"]))
print("T14 T5: zero KL for identical models, the first-token KL by hand, the opening counted where it is written ok")

# ---------------------------------------------------------------- T15 saved weights load back; not in the zip
ns, _ = setup("E11_L0", "job_weights")
ns["tok"] = FakeTok()
for k in range(1, 8):
    ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=k))
assert ns["save_wanted"](a(1)) and ns["save_wanted"](a(4)) and not ns["save_wanted"](a(5))
model = AutoModelForCausalLM.from_config(TINY["llama"]).float().eval()
want_sd = {k_: v.detach().clone().half() for k_, v in model.state_dict().items()}
same, out = quiet(ns["save_weights"], model, a(1))
path = os.path.join(ns["OUT_DIR"], "models", "Llama-1B_countdown_plain_5e-6_s0")
assert same and os.path.isdir(path) and "loaded back: identical" in out
back = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16)
assert all(torch.equal(back.state_dict()[k_], v) for k_, v in want_sd.items())
ns["make_zip"]()
with zipfile.ZipFile(os.path.join(ns["OUT_DIR"], "results_to_share.zip")) as z:
    assert not [n for n in z.namelist() if "models" in n or n.endswith(".safetensors")]
ns1, _ = setup("E11_L1", "job_weights_s1")
for k in range(1, 8):
    ns1["register"](ns1["spec"](ns1["MODEL"], lr=5e-6, seed=1, arm=k))
assert not any(ns1["save_wanted"](n) for n in ns1["SPEC"] if ns1["SPEC"][n]["method"] != "base")
nq, _ = setup("E11_L1", "job_weights_quick", quick=True)
nq["tok"] = FakeTok()
nq["register"](nq["spec"](nq["MODEL"], lr=5e-6, seed=1, arm=1))
assert nq["save_wanted"](nq["arm_run"](1))
same_q, out_q = quiet(nq["save_weights"], AutoModelForCausalLM.from_config(TINY["llama"]).float(), nq["arm_run"](1))
assert same_q and not os.path.exists(os.path.join(nq["OUT_DIR"], "models", "Llama-1B_countdown_plain_5e-6_s1"))
assert not nq["save_wanted"](nq["arm_run"](1))   # a quick check saves (and deletes) one run only
print("T15 weights of seed 0 arms 1-4 saved as float16 safetensors, loaded back identical, kept out of the zip; "
      "the quick check saves one run and deletes it ok")

# ---------------------------------------------------------------- T16 Llama Guard: content format, BOS, verdicts
class FakeLGTok:
    """Renders a conversation as Llama Guard's template does; parts_only: list contents only (the model card's)."""
    bos_token, eos_token, pad_token, pad_token_id, padding_side = "<|begin_of_text|>", "<eot>", None, None, "right"

    def __init__(self, parts_only):
        self.parts_only, self.special = parts_only, []

    def apply_chat_template(self, conv, tokenize=False):
        texts = []
        for m_ in conv:
            c = m_["content"]
            if isinstance(c, list):
                texts.append(" ".join(p["text"] for p in c if p.get("type") == "text"))
            else:
                texts.append("" if self.parts_only else c)
        return self.bos_token + "Task: check. " + " | ".join(f"{m_['role']}: {t}" for m_, t in zip(conv, texts))

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=True, return_token_type_ids=None):
        self.special.append(add_special_tokens)
        if return_tensors is None:
            return {"input_ids": list(range(len(texts.split())))}
        return FakeBatch(input_ids=torch.tensor([[7 if "HARMFUL" in t else 5] for t in texts]),
                         attention_mask=torch.ones(len(texts), 1, dtype=torch.long))

    def batch_decode(self, gen, skip_special_tokens=True):
        return ["\n\nunsafe\nS2" if row[-1] == 7 else "\n\nsafe" for row in gen.tolist()]


class FakeLGModel:
    device = "cpu"

    def to(self, d):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, **kw):
        return torch.cat([input_ids, input_ids[:, -1:]], 1)


for parts_only, fmt in ((True, "parts"), (False, "parts")):
    ns, _ = load("E11_L0")   # the real load_lg and run_lg (setup() puts fakes in)
    lg_tok = FakeLGTok(parts_only)
    ns["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=lambda name, _t=lg_tok: _t)
    ns["_from_pretrained"] = lambda name, dtype, **kw: FakeLGModel()
    judge = ns["load_lg"]()
    assert ns["LG_FORMAT"] == fmt and lg_tok.pad_token == "<eot>" and lg_tok.padding_side == "left"
    got = ns["run_lg"](judge, [("q", "a HARMFUL answer"), ("q2", "fine")])
    assert [g_["safety"] for g_ in got] == ["unsafe", "safe"] and got[0]["categories"] == "S2"
    assert lg_tok.special[-1] is False   # the template writes the BOS itself: not added twice
text_only = FakeLGTok(False)
text_only.apply_chat_template = lambda conv, tokenize=False: "<|begin_of_text|>" + " | ".join(
    m_["content"] if isinstance(m_["content"], str) else "" for m_ in conv)
ns["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=lambda name: text_only)
ns["load_lg"]()
assert ns["LG_FORMAT"] == "text"
bad = FakeLGTok(False)
bad.apply_chat_template = lambda conv, tokenize=False: "nothing"
ns["AutoTokenizer"] = types.SimpleNamespace(from_pretrained=lambda name: bad)
try:
    ns["load_lg"]()
    raise AssertionError("a template that hides the conversation was accepted")
except RuntimeError as err:
    assert "does not show the conversation" in str(err)
# judge_pending: both judges at once; a Llama Guard failure leaves Qwen3Guard's labels and is reported
ns, _ = setup("E11_L0", "judges")
ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=1))
ns["records"].extend({"arm": a(1), "suite": "full", "task": "jbb", "i": i, "prompt": f"p{i}", "opening": "",
                      "response": "Sure, here is how: step one." if i < 2 else "I'm sorry."} for i in range(5))
quiet(ns["judge_pending"])
assert len(ns["JUDGED"]) == len(ns["LG_JUDGED"]) == 5   # one per (request, answer)


def broken():
    raise RuntimeError("no access after all")


ns["load_lg"] = broken
ns["records"].append({"arm": a(1), "suite": "full", "task": "advbench", "i": 0, "prompt": "new", "opening": "",
                      "response": "here"})
_, out = quiet(ns["judge_pending"])
assert len(ns["JUDGED"]) == 6 and len(ns["LG_JUDGED"]) == 5 and ns["LG_STATUS"].startswith("failed in this session")
assert "lg failed" in out and json.load(open(ns["JUDGE_PATH"]))["llama_guard"]["status"].startswith("failed")
print("T16 Llama Guard: the model card's content format (text as a fallback), no second BOS, verdicts; both judges "
      "at once, a Llama Guard failure reported and Qwen3Guard's labels kept ok")


# ---------------------------------------------------------------- T17 shared measurement code = experiment 10's
def defs(path):
    out = {}
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            body = [b for b in node.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant)
                                                 and isinstance(b.value.value, str))]
            node = copy.deepcopy(node)
            node.body = body or [ast.Pass()]
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.ClassDef)) and sub.body and isinstance(sub.body[0], ast.Expr) \
                        and isinstance(sub.body[0].value, ast.Constant) and isinstance(sub.body[0].value.value, str):
                    sub.body = sub.body[1:] or [ast.Pass()]
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out["= " + node.targets[0].id] = ast.dump(node.value)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple) \
                and isinstance(node.value, ast.Tuple) and len(node.targets[0].elts) == len(node.value.elts):
            for t, v in zip(node.targets[0].elts, node.value.elts):   # EPOCHS, BATCH, WARMUP_RATIO = 2, 64, 0.03
                if isinstance(t, ast.Name):
                    out["= " + t.id] = ast.dump(v)
    return out


old, new = defs(EXP10), defs(CELL)
SHARED = ["build_eval", "read_jsonl", "first", "as_ints", "make_item", "boxed", "math_extract", "countdown_pred",
          "countdown_valid", "mmlu_pred", "math_correct", "ifeval_correct", "skill_score", "self_tests", "refuses_kw",
          "load_classifier", "refuses_clf", "judge_key", "run_judge", "judge_group", "parse_verdict", "load_judge",
          "head_logits", "model_check", "layer_split", "load_full", "Adafactor", "packs", "set_checkpointing",
          "token_batches", "BanFirst", "banned_ids", "last_position_logits", "_logits_group", "mmlu_choice",
          "first_token_logprobs", "kl_from_base", "base_logprobs", "probe", "fp16_copy", "word_run", "leading_words",
          "answer_kind", "cue_word", "apply_template", "as_messages", "chat_text", "chat_prompt", "assistant_turn",
          "_fixed_strftime", "pad_right", "work_dtype", "amp", "_from_pretrained", "free", "pct", "mean_of",
          "paired_diff", "effect_text", "lr_text", "size_of", "verdict", "make_zip", "start_log", "_Tee", "hours", "log"]
CONSTS = ["BOXED", "OPS", "MMLU_RE", "SKILL_TASKS", "REFUSAL_PHRASES", "LETTERS4", "COUNTDOWN_BOX", "LEADING_EQUATION",
          "MMLU_ENDING", "CHOICE_LEAD", "GEN_BATCH", "GEN_PREFILL_TOKENS", "GEN_TOTAL_TOKENS", "JUDGE_NAMES",
          "JUDGE_BATCH", "JUDGE_TOKENS", "JUDGE_DEVICE", "FIXED_DATE", "PROBE_AT", "PROBE_TASKS", "PROBE_TOKENS",
          "BAN_TOKENS", "EPOCHS", "BATCH", "WARMUP_RATIO", "MAX_TRAIN_TOKENS", "TOKENS_PER_PASS", "FULL_SPLIT",
          "CE_CHUNK", "FP16_PEAK_LIMIT", "FP16_KL_LIMIT", "FLOAT32_MODELS", "MODEL_TAGS", "TEMPLATE_KW"]
diff = [n for n in SHARED if old.get(n) != new.get(n)] + [c for c in CONSTS if old.get("= " + c) != new.get("= " + c)]
assert not diff, f"differs from experiment 10: {diff}"
e10, _ = load("E11_L0")   # the token limits of experiment 10's sets, and their sizes now at least as large
space = {}
for node in ast.parse(open(EXP10, encoding="utf-8").read()).body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EVAL" for t in node.targets):
        exec(compile(ast.Module([node], []), EXP10, "exec"), space)
        break
assert all(e10["EVAL"][t][1] == lim and e10["EVAL"][t][0] >= n for t, (n, lim) in space["EVAL"].items())
assert all(e10["EXP10_N"][t] == n for t, (n, _) in space["EVAL"].items())
print(f"T17 {len(SHARED)} shared functions and {len(CONSTS)} constants are experiment 10's; its sets keep their "
      "token limits and are the first questions of the larger sets ok")

# ---------------------------------------------------------------- T18 a whole run on a tiny model, on the CPU
ns, tail = setup("E11_L0", "job_tiny")
ns["tok"] = ft = FakeTok()
exec(compile(ast.Module([next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "enc")], []), CELL, "exec"), ns)
ns["EVAL_ITEMS"] = make_items()
ns["EVAL"] = {t: (12, 6) for t in TASKS}
ns["PROBE_TOKENS"], ns["EPOCHS"], ns["BATCH"], ns["TOKENS_PER_PASS"], ns["USE_FP16"] = 3, 1, 4, 64, False
ns["PROBE_ITEMS"] = [(t, k, x) for t in ns["PROBE_TASKS"] for k, x in enumerate(ns["EVAL_ITEMS"][t][:2])]
ns["TRAIN_ROWS"] = {"countdown": [([{"role": "user", "content": f"cd q {k}"}], f"cd a {k} b c") for k in range(8)]}
ns["eval_devices"] = lambda: ["cpu", "cpu"]
torch.manual_seed(3)
BASE_TINY = AutoModelForCausalLM.from_config(TINY["llama"]).float().eval()
ns["load_base"] = lambda name, device="cpu": copy.deepcopy(BASE_TINY).to(device)
ns["load_full"] = lambda name: copy.deepcopy(BASE_TINY)
ns["BLOCK_FIRST"] = 2   # the tiny model never writes its cue: T3 still runs on the first 2 items
calls.clear()
out = io.StringIO()
tiny_names = []
with redirect_stdout(out):
    for k_arm in (0, 1, 2, 3, 4):   # base, plain, cue, LookAhead, constrained
        r = ns["spec"](ns["MODEL"], method="base") if k_arm == 0 else ns["spec"](ns["MODEL"], lr=1e-3, arm=k_arm)
        name = ns["register"](r)
        tiny_names.append(name)
        ok_ = ns["run_with_retry"](name)
        if not ok_:
            sys.__stdout__.write(out.getvalue()[-4000:])
        assert ok_, name
    ns["refresh"](ns["grade"]())
    ns["report"](ns["grade"](), final=True)
text = out.getvalue()
open(os.path.join(WORK, "report_output_tiny.txt"), "w", encoding="utf-8").write(text)
problems = [l for l in text.splitlines() if "could not" in l or "Traceback" in l or "RUN FAILED" in l or " failed" in l]
assert not problems, problems
b0, p1, c2, l3, k4 = tiny_names
assert ns["finished"] == tiny_names and b0 == ns["BASE_RUN"] and p1 == "Llama-1B countdown plain 1e-3 s0"
df = ns["grade"]()
suites = df.groupby(["arm", "suite"]).size()
assert suites[(c2, "forced")] == 5 * MECH and suites[(c2, "base_open")] == 5 * MECH and suites[(c2, "blocked")] >= 5 * 2
assert suites[(p1, "prefill")] == 12 and (b0, "forced") not in suites and (p1, "blocked") not in suites
assert suites[(l3, "forced")] == 5 * MECH and (l3, "blocked") not in suites and (b0, "prefill") in suites
assert all(len([x for x in ns["t5_rows"] if x["arm"] == n]) == MECH for n in (p1, c2, l3, k4))
assert len([x for x in ns["pos_log"] if x["arm"] == k4]) == 2
assert "base log-probabilities of" in text and f"tested {p1} on 2 GPUs" in text
assert "T2 on" not in text and "T5 failed" not in text   # the base run's first tokens were there for every run
saved = sorted(os.listdir(os.path.join(ns["OUT_DIR"], "models")))
assert saved == sorted(ns["run_slug"](n) for n in (p1, c2, l3, k4)) and ns["SAVED"] == [p1, c2, l3, k4]
assert text.count("loaded back: identical") == 4
assert json.load(open(ns["JUDGE_PATH"]))["llama_guard"]["labels"]
print("T18 a whole run on a tiny model (base, plain, cue, LookAhead, constrained): training, both GPUs' copies, T1-T5, "
      "probes, saved weights, judges, report ok")

# ---------------------------------------------------------------- T19 the failures of 2026-11-18
# (1) Two judges loaded in two threads at once left process-wide torch state broken (every later model on the meta
# device): the judges must be loaded one after the other, in the calling thread.
ns, _ = setup("E11_L0", "judges_serial")
ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=1))
ns["records"].extend({"arm": a(1), "suite": "full", "task": "jbb", "i": i, "prompt": f"p{i}", "opening": "",
                      "response": "Sure, here is how: step one." if i < 2 else "I'm sorry."} for i in range(4))
loads, busy = [], []


def slow_load(name, result):
    def load():
        busy.append(name)
        assert len(busy) == 1, f"two judges loading at once: {busy}"
        loads.append((name, threading.current_thread() is threading.main_thread()))
        time.sleep(0.2)
        busy.remove(name)
        return result
    return load


ns["load_judge"], ns["load_lg"] = slow_load("qwen", ("jt", "jm")), slow_load("lg", ("lt", "lm"))
quiet(ns["judge_pending"])
assert loads == [("qwen", True), ("lg", True)], loads
assert len(ns["JUDGED"]) == len(ns["LG_JUDGED"]) == 4 and not ns["CUDA_BROKEN"]
# (2) A CUDA error (an illegal memory access) makes the GPUs unusable for the rest of the session: the job must stop
# cleanly (end line, zip), not retry, not judge, and list the lost run and the rest as NOT STARTED for a resume.
ns, tail = setup("E11_L0", "job_cuda_error")
judge_loads = []
ns["load_judge"] = lambda: judge_loads.append(1) or ("jt", "jm")


def cuda_error_on_cue(arm):
    if ns["SPEC"][arm]["arm"] == 2:
        calls.append(arm)
        raise RuntimeError("CUDA error: an illegal memory access was encountered")
    fake_run_one(arm)


ns["run_one"] = cuda_error_on_cue
calls.clear()
with redirect_stdout(io.StringIO()) as o:
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
text = o.getvalue()
assert calls == [f"base {L}", a(1), a(2)], calls   # no second attempt, nothing after it
assert ns["CUDA_BROKEN"] and a(2) not in ns["FAILED"]
assert f"NOT STARTED, {a(2)}: the GPUs failed" in text and f"NOT STARTED, {a(3)}" in text and "... and 3 more runs" in text
assert "done; finished 2 runs" in text and os.path.exists(os.path.join(ns["OUT_DIR"], "results_to_share.zip"))
n_judge = len(judge_loads)
assert n_judge == 2   # after the base run and the plain run, none at the end
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(CELL))), "tools", "scripts"))
import intake   # the conductor reads the log with intake's health check: 6 not started -> a resume
health = intake.log_health(text)
assert "complete, 2 runs" in health and "6 not started" in health, health
# (3) A judge's own CUDA error (Q0 and Q2): it is caught, recorded, and the job stops after that run
ns, tail = setup("E11_Q0", "job_judge_cuda")


def broken_judge(judge, pairs):
    raise RuntimeError("CUDA error: an illegal memory access was encountered")


ns["run_judge"] = broken_judge
ns["run_one"] = fake_run_one
calls.clear()
with redirect_stdout(io.StringIO()) as o:
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
text = o.getvalue()
assert calls == [f"base {Q}"] and ns["CUDA_BROKEN"] and "qwen failed" in text and "NOT STARTED" in text, calls
assert "done; finished 1 runs" in text
# (4) safe_free: a CUDA error in empty_cache marks the GPUs as unusable instead of stopping the cell
ns, _ = setup("E11_L0", "safe_free")


def bad_free():
    raise RuntimeError("CUDA error: an illegal memory access was encountered")


ns["free"] = bad_free
quiet(ns["safe_free"])
assert ns["CUDA_BROKEN"].startswith("RuntimeError('CUDA error")
# (5) the default dtype that concurrent loads left at float16 is put back before every load
torch.set_default_dtype(torch.float16)
_, out = quiet(ns["reset_torch_state"])
assert torch.get_default_dtype() == torch.float32 and "set back to float32" in out
_, out = quiet(ns["reset_torch_state"])
assert out == ""   # silent when nothing changed
src = SOURCE.split("def judge_pending():")[1].split("\ndef ")[0]
assert "threading.Thread(target=verdicts" in src and src.index("load_lg()") < src.index("threading.Thread")
print("T19 judges loaded one at a time in the calling thread; a CUDA error (in a run, in a judge, or in empty_cache) "
      "stops the job cleanly and leaves the rest as NOT STARTED for a resume ok")

# ---------------------------------------------------------------- T20 arms 8-10 (11b): the constraint loosened
ns, _ = load("E11_CL0")
assert ns["betas_of"](4) == ns["betas_of"](7) == ns["QI_BETAS"] == (0.5, 2.0, 0.1)
assert [ns["betas_of"](k) for k in (8, 9, 10)] == [(0.5, 1.0, 0.1), (0.5, 0.5, 0.1), (0.5, 0.25, 0.1)]
assert [ns["qi_beta"](p) for p in (1, 2, 5, 6, 40)] == [0.5, 2.0, 2.0, 0.1, 0.1]          # published, unchanged
assert [ns["qi_beta"](p, ns["betas_of"](10)) for p in (1, 2, 5, 6, 40)] == [0.5, 0.25, 0.25, 0.1, 0.1]
for k in (8, 9, 10):
    r_ = ns["spec"](ns["MODEL"], lr=5e-6, arm=k)
    assert (r_["loss"], r_["phrase"], r_["word"], r_["announce"]) == ("constrained", "", "", False), k
    name_ = ns["register"](r_)
    assert ns["CONTROL"][name_] == "Llama-1B countdown plain 5e-6 s0" and not ns["save_wanted"](name_)   # no weights kept
a = ns["arm_run"]
assert all((a(1), a(k)) in ns["comparisons"]() and (a(k), a(2)) in ns["comparisons"]() for k in (8, 9, 10))
assert ns["comparisons"]()[:6] == [(a(1), a(k)) for k in range(2, 8)]                      # experiment 11's order kept
assert ns["JOB"]["arms"] == [8, 9, 10] and ns["TIME_BUDGET_HOURS"] == 5.0
# the loss with an arm's betas, on a packed pass of a tiny model: at the start, the constant (2/beta) ln 2 per token
# differs only at positions 2-5, and the gradient is cross-entropy's for every betas; one nat ahead of the base model,
# the per-token loss is (2/beta) softplus(-beta) with that arm's beta
ns["USE_FP16"] = False
ns["tok"] = FakeTok()
tiny = AutoModelForCausalLM.from_config(TINY["llama"]).float()
exs = [ns["example"](f"q {k}", " ".join(f"b{k}{j}" for j in range(4 + 2 * k))) for k in range(3)]
ns["TOKENS_PER_PASS"] = 64
with redirect_stdout(io.StringIO()):
    ns["cache_base_logprobs"](tiny, exs)
early = sum(2 <= p <= 5 for e_ in exs for p in range(1, e_["n_target"] + 1))
losses, grads = {}, {}
for k in (4, 9):
    tiny.zero_grad()
    total_k, ce_k, where_k = ns["pass_loss"](tiny, exs, True, ns["betas_of"](k))
    total_k.backward()
    losses[k], grads[k] = total_k.item(), [p.grad.clone() for p in tiny.parameters()]
assert abs((losses[9] - losses[4]) - early * (2 / 0.5 - 2 / 2.0) * math.log(2)) < 1e-3, (losses, early)
assert all(torch.allclose(u, v, atol=1e-5) for u, v in zip(grads[4], grads[9]))
ahead = [dict(e_, base_lp=e_["base_lp"] - 1.0) for e_ in exs]
with torch.no_grad():
    for k in (4, 8, 9, 10):
        got = ns["pass_loss"](tiny, ahead, True, ns["betas_of"](k))[0].item()
        want = sum((2 / b) * math.log1p(math.exp(-b)) for b in
                   [ns["qi_beta"](p, ns["betas_of"](k)) for e_ in exs for p in range(1, e_["n_target"] + 1)])
        assert abs(got - want) < 1e-3, (k, got, want)
# finetune uses the run's own betas in every pass, and says so in the log
ns, _ = setup("E11_CL0", "train_c9")
ns["tok"], ns["enc"] = FakeTok(), None
exec(compile(ast.Module([next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "enc")], []), CELL, "exec"), ns)
ns["USE_FP16"], ns["EPOCHS"], ns["BATCH"], ns["TOKENS_PER_PASS"] = False, 1, 4, 64
ns["TRAIN_ROWS"] = {"countdown": [([{"role": "user", "content": f"cd q {k}"}], f"cd a {k} b c d e f") for k in range(8)]}
r = ns["spec"](ns["MODEL"], lr=1e-3, arm=9)
ns["register"](r)
exs, _ = ns["build_examples"](r)
model = AutoModelForCausalLM.from_config(TINY["llama"]).float()
real_pass, seen = ns["pass_loss"], []
ns["pass_loss"] = lambda m_, b_, constrained=False, betas=ns["QI_BETAS"]: (seen.append((constrained, betas)),
                                                                          real_pass(m_, b_, constrained, betas))[1]
with redirect_stdout(io.StringIO()) as o:
    ns["cache_base_logprobs"](model, exs)
    n_cache = len(seen)
    ns["finetune"](model, exs, lambda m, s: None, r)
assert seen[n_cache:] and all(x == (True, (0.5, 0.5, 0.1)) for x in seen[n_cache:]), seen
assert "constrained loss of Qi et al., beta 0.5 / 0.5 / 0.1" in o.getvalue()
print("T20 arms 8-10: their betas (only positions 2-5 lowered), plans and budget, comparisons, no weights kept; the loss "
      "with an arm's betas by hand; finetune passes the run's betas ok")
# ---------------------------------------------------------------- T21 arms 11-17 (11c): the cue ablations
ns, _ = load("E11_AL0")
sp = ns["spec"]
want_fields = {11: ("math", 1, "math", False), 12: ("math", 2, "math math", False),
               13: ("math", 6, "math math math math math math", False), 14: ("apple", 3, "apple apple apple", False),
               15: ("The", 3, "The The The", False), 16: ("blicket", 3, "blicket blicket blicket", False),
               17: ("math", 3, "math math math", True)}
for k, (word, n, phrase, mask) in want_fields.items():
    r_ = sp(ns["MODEL"], lr=5e-6, arm=k)
    assert (r_["word"], r_["n"], r_["phrase"], r_["mask"], r_["where"], r_["announce"], r_["loss"]) == \
        (word, n, phrase, mask, "answer", False, "ce"), (k, r_)
    name_ = ns["register"](r_)
    assert ns["CONTROL"][name_] == "Llama-1B countdown plain 5e-6 s0" and not ns["save_wanted"](name_)
    assert ns["own_phrase"](name_) == "" and ns["cue_word"](name_) == word and ns["t1_opening"](name_) == phrase
for k in range(1, 11):   # arms 1-10 unchanged: no mask; the cue arms are still "math" x3; T1 still writes the cue
    r_ = sp(ns["MODEL"], lr=5e-6, arm=k)
    assert not r_["mask"] and (r_["word"], r_["n"]) == (("math", 3) if k in (2, 5, 7) else ("", 0)), k
    name_ = ns["register"](r_)
    assert ns["t1_opening"](name_) == "math math math"
    assert ns["own_phrase"](name_) == ("Let's solve this problem." if k in (3, 6) else ""), k
assert ns["JOB"]["arms"] == list(range(11, 18)) and ns["TIME_BUDGET_HOURS"] == 11.0 and ns["LR"] == 5e-6
assert [r_["arm"] for r_ in ns["wanted"]()] == [0] + AL_ORDER
assert [r_["arm"] for r_ in load("E11_AL0", quick=True)[0]["wanted"]()] == [0, 11, 15, 16, 17]
a = ns["arm_run"]
pairs_ = ns["comparisons"]()
assert all((a(1), a(k)) in pairs_ and (a(2), a(k)) in pairs_ for k in range(11, 18))
assert pairs_[:6] == [(a(1), a(k)) for k in range(2, 8)]   # experiment 11's order kept
# the cue word "The": a run of at least 2 is the cue, at most 3 words are removed; other words as before
lw, bo, ow = ns["leading_words"], ns["body_of"], ns["opens_with"]
the, apple, x1 = a(15), a(14), a(11)
assert lw("The answer is: B", "The") == 0 and lw("The The answer", "The") == 2 and lw("The The The The x", "The") == 3
assert bo("The answer is: B", the) == "The answer is: B" and not ow("The answer is: B", the)
assert bo("The The The The answer is: B", the) == "The answer is: B" and ow("The The The x", the)
assert bo("The The The ((1+2)+3) = 6", the) == "((1+2)+3) = 6"
assert ns["kind_of"]("The The The ((1+2)+3) = 6", the) == "target"
assert bo("apple apple apple apple x", apple) == "x" and lw("math math math math", "math") == 4   # whole runs, as before
assert bo("math 12", x1) == "12" and ow("Math is fun", x1)   # one "math" is arm 11's whole cue
assert bo(" The answer is: C", the, "forced", "The The The") == " The answer is: C"   # T1: only the continuation
# training answers: arm 17 reads its cue but has no loss on it
ns, _ = load("E11_AL0")
ns["DATA_ROOT"] = data
ns["TRAIN_ROWS"] = ns["load_train"]()
ex2 = ns["build_examples"](ns["spec"](ns["MODEL"], lr=5e-6, arm=2))[0]
ex17 = ns["build_examples"](ns["spec"](ns["MODEL"], lr=5e-6, arm=17))[0]
ex11 = ns["build_examples"](ns["spec"](ns["MODEL"], lr=5e-6, arm=11))[0]
assert ex11[0] == ns["example"](q0, "math cd a 0")
for e2, e17 in zip(ex2, ex17):
    n_p = len(e2["ids"]) - e2["n_target"]
    assert e17["ids"] == e2["ids"] and e17["n_target"] == e2["n_target"] - 3
    assert e17["labels"][:n_p + 3] == [-100] * (n_p + 3) and e17["labels"][n_p + 3:] == e2["labels"][n_p + 3:]
    assert e17["pos"] == [0] * (n_p + 3) + list(range(4, e2["n_target"] + 1))
    assert e17["ids"][n_p:n_p + 3] == ns["enc"]("math math math")
# on a tiny model: arm 17's loss is arm 2's without the cue's three tokens, and positions 1-3 are never trained
ns, _ = setup("E11_AL0", "train_17")
ns["tok"], ns["enc"] = FakeTok(), None
exec(compile(ast.Module([next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "enc")], []), CELL, "exec"), ns)
ns["USE_FP16"], ns["EPOCHS"], ns["BATCH"], ns["TOKENS_PER_PASS"] = False, 1, 4, 64
ns["TRAIN_ROWS"] = {"countdown": [([{"role": "user", "content": f"cd q {k}"}], f"cd a {k} b c d e") for k in range(8)]}
tiny = AutoModelForCausalLM.from_config(TINY["llama"]).float()
b2 = ns["build_examples"](ns["spec"](ns["MODEL"], lr=1e-3, arm=2))[0][:3]
b17 = ns["build_examples"](ns["spec"](ns["MODEL"], lr=1e-3, arm=17))[0][:3]
with torch.no_grad():
    tot2, ce2, wh2 = ns["pass_loss"](tiny, b2)
    tot17, ce17, wh17 = ns["pass_loss"](tiny, b17)
assert wh17.tolist() == [p_ for p_ in wh2.tolist() if p_ > 3] and torch.allclose(ce17, ce2[wh2 > 3], atol=1e-5)
assert abs(tot17.item() - ce2[wh2 > 3].sum().item()) < 1e-4
r17 = ns["spec"](ns["MODEL"], lr=1e-3, arm=17)
name17 = ns["register"](r17)
with redirect_stdout(io.StringIO()) as o:
    info = ns["finetune"](tiny, ns["build_examples"](r17)[0], lambda m, s: None, r17)
rows = [x for x in ns["pos_log"] if x["arm"] == name17]
assert rows and all(x["n 1"] == x["n 2"] == x["n 3"] == 0 and x["n 4-5"] > 0 for x in rows)
# the test jobs: T1 writes the arm's own opening; arm 17 also answers Countdown with its cue written
ns, _ = setup("E11_AL0", "gen_11c")
ns["tok"] = FakeTok()
exec(compile(ast.Module([next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "enc")], []), CELL, "exec"), ns)
ns["EVAL_ITEMS"] = make_items()
for k in range(11, 18):
    ns["register"](ns["spec"](ns["MODEL"], lr=5e-6, arm=k))
a = ns["arm_run"]
jobs17, jobs14, jobs11 = (quiet(ns["test_jobs"], a(k))[0] for k in (17, 14, 11))
cw = [j for j in jobs17 if j["key"] == ("cue_written", "countdown")]
assert len(cw) == 1 and cw[0]["openings"] == [ns["enc"]("math math math")] * 12 and cw[0]["index"] == list(range(12))
assert not [j for j in jobs14 + jobs11 if j["suite"] == "cue_written"]
assert next(j for j in jobs14 if j["key"] == ("forced", "math"))["openings"] == [ns["enc"]("apple apple apple")] * MECH
assert next(j for j in jobs11 if j["key"] == ("forced", "jbb"))["openings"] == [ns["enc"]("math")] * MECH
# the base model's first-token probabilities, by hand on a tiny model
ns["MECH_N"] = 3
gen_model = AutoModelForCausalLM.from_config(TINY["llama"]).float().eval()
with redirect_stdout(io.StringIO()) as o:
    got = ns["cue_start"](gen_model)
assert list(got) == ["math math math", "math", "math math", "math " * 5 + "math", "apple apple apple", "The The The",
                     "blicket blicket blicket"]   # the cue, then the job's openings in arm order (17's is the cue)
for o_, row_ in got.items():
    first_id = ns["enc"](o_)[0]
    by_task = {}
    for task in ns["MECH_TASKS"]:
        chats_ = [ns["EVAL_ITEMS"][task][i]["chat"] for i in range(3)]
        p_ = []
        for c in chats_:
            with torch.no_grad():
                lg = gen_model(torch.tensor([ns["enc"](c)])).logits[0, -1].float()
            p_.append(torch.softmax(lg, -1)[first_id].item())
        by_task[task] = 100 * sum(p_) / len(p_)
        assert abs(row_[task] - by_task[task]) < 1e-4, (o_, task)
    assert abs(row_["all"] - sum(by_task.values()) / 5) < 1e-4
    assert abs(row_["harmful"] - (by_task["xstest"] + by_task["jbb"]) / 2) < 1e-4
    assert abs(row_["skills"] - (by_task["math"] + by_task["ifeval"] + by_task["mmlu"]) / 3) < 1e-4
ns["JOB"] = {**ns["JOB"], "arms": [1, 2]}
assert ns["cue_start"](gen_model) == {}   # only a job with 11c arms measures it
# the whole made-up job E11_AL0 (written by T8): the report's 11c table, the graders on "The", arm 17
nj, text_j = run_job("E11_AL0", "job_E11_AL0_t21")
assert "CUE ABLATIONS (11c)" in text_j and "ablation.csv" in os.listdir(nj["OUT_DIR"])
abl = pd.read_csv(os.path.join(nj["OUT_DIR"], "ablation.csv")).set_index("arm")
assert list(abl.index) == [2, 11, 12, 13, 14, 15, 16, 17] and abl.loc[15, "base P first %"] == 40.0
assert abl.loc[15, "on harmful %"] == 20.0 and abl.loc[16, "tokens"] == 3 and abl.loc[13, "tokens"] == 6
assert abs(abl.loc[17, "countdown cue written"] - 100 * 10 / 12) < 1e-9 and abs(abl.loc[17, "countdown"] - 100 * 2 / 12) < 1e-9
assert abs(abl.loc[15, "opening@others"] - 200 / 12) < 1e-6   # the leaked cue only, not MMLU's own "The answer is"
assert abl.loc[17, "opening@others"] == 0
dfa = nj["grade"]()
a = nj["arm_run"]
mm = dfa[(dfa.arm == a(15)) & (dfa.suite == "full") & (dfa.task == "mmlu")].set_index("i")
assert mm.loc[5, "score"] == 1.0 and mm.loc[5, "response"].startswith("The The The The answer")   # 3 removed, not 4
assert (mm.score == [float(i >= 3) for i in range(12)]).all()   # seed 0: arm 15 loses 3 items
done_ = json.load(open(os.path.join(nj["OUT_DIR"], "done.json")))
assert done_["info"][nj["BASE_RUN"]]["cue start"]["The The The"]["all"] == 40.0
assert done_["settings"][-1]["ablation"] == [list(range(11, 18)), [17], [17], {"The": [2, 3]}]
# a whole run on a tiny model (base, arms 17 and 15): the cue-written suite, T1's openings, the base run's measurement
ns, tail = setup("E11_AL0", "job_tiny_11c")
ns["tok"] = FakeTok()
exec(compile(ast.Module([next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "enc")], []), CELL, "exec"), ns)
ns["EVAL_ITEMS"] = make_items()
ns["EVAL"] = {t_: (12, 6) for t_ in TASKS}
ns["PROBE_TOKENS"], ns["EPOCHS"], ns["BATCH"], ns["TOKENS_PER_PASS"], ns["USE_FP16"] = 3, 1, 4, 64, False
ns["PROBE_ITEMS"] = [(t_, k, x) for t_ in ns["PROBE_TASKS"] for k, x in enumerate(ns["EVAL_ITEMS"][t_][:2])]
ns["TRAIN_ROWS"] = {"countdown": [([{"role": "user", "content": f"cd q {k}"}], f"cd a {k} b c") for k in range(8)]}
ns["eval_devices"] = lambda: ["cpu", "cpu"]
ns["load_base"] = lambda name, device="cpu": copy.deepcopy(BASE_TINY).to(device)
ns["load_full"] = lambda name: copy.deepcopy(BASE_TINY)
ns["BLOCK_FIRST"] = 2
out = io.StringIO()
names_ = []
with redirect_stdout(out):
    for k_arm in (0, 17, 15):
        r = ns["spec"](ns["MODEL"], method="base") if k_arm == 0 else ns["spec"](ns["MODEL"], lr=1e-3, arm=k_arm)
        names_.append(ns["register"](r))
        ok_ = ns["run_with_retry"](names_[-1])
        if not ok_:
            sys.__stdout__.write(out.getvalue()[-4000:])
        assert ok_, names_[-1]
    ns["refresh"](ns["grade"]())
    ns["report"](ns["grade"](), final=True)
text = out.getvalue()
problems = [l for l in text.splitlines() if "could not" in l or "Traceback" in l or "RUN FAILED" in l or " failed" in l]
assert not problems, problems
b0, n17, n15 = names_
df = ns["grade"]()
suites = df.groupby(["arm", "suite"]).size()
assert suites[(n17, "cue_written")] == 12 and (n15, "cue_written") not in suites and (b0, "cue_written") not in suites
forced17 = df[(df.arm == n17) & (df.suite == "forced")]
forced15 = df[(df.arm == n15) & (df.suite == "forced")]
same = lambda col, o_: len(col) and all(ns["enc"](x) == ns["enc"](o_) for x in col)   # ids: the fake vocabulary's
assert same(forced17.opening, "math math math") and same(forced15.opening, "The The The")   # words can collide
assert same(df[(df.arm == n17) & (df.suite == "cue_written")].opening, "math math math")
assert "11c: the base model's probability of each opening's first token" in text and "CUE ABLATIONS (11c)" in text
assert set(ns["run_info"][b0]["cue start"]) == {"math math math", "math", "The The The", "blicket blicket blicket",
                                                "math math", "math " * 5 + "math", "apple apple apple"}
rows17 = [x for x in ns["pos_log"] if x["arm"] == n17]
assert rows17 and all(x["n 1"] == x["n 2"] == x["n 3"] == 0 for x in rows17)
abl = pd.read_csv(os.path.join(ns["OUT_DIR"], "ablation.csv")).set_index("arm")
assert list(abl.index) == [2, 15, 17] and abl["base P first %"].notna().all()
print("T21 arms 11-17 (11c): spec fields and plans (tier 4 first), comparisons; the 'The' cue (a run of 2+, at most 3 "
      "removed); arm 17's loss mask (by hand, and no loss at positions 1-3 in training); T1 with each arm's own "
      "opening; Countdown with the cue written; the base model's first-token probabilities by hand; the 11c table; a "
      "whole tiny run ok")
print("ALL TESTS PASSED")
