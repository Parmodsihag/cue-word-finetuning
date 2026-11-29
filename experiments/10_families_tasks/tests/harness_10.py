"""Check of experiments/10_families_tasks/cell2_experiment.py on made-up data, with real CPU torch for the new pieces
(Granite's and Gemma's output layers, the float16 check, the learning-rate search, the judge tables). Tiny random
models are built from configs on the CPU; no model is downloaded and nothing runs on a GPU.
Usage: python tests/harness_10.py cell2_experiment.py <empty work dir, outside the project>"""
import ast, gc, hashlib, io, json, math, operator, os, random, re, shutil, sys, time, traceback, types, warnings, zipfile
from collections import Counter
from contextlib import redirect_stdout

import pandas as pd
import torch

sys.modules.setdefault("torchaudio", None)   # the laptop's torchaudio does not match its torch; transformers skips it
import transformers
from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

transformers.logging.set_verbosity_error()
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
SKIP = {"tok", "TRAIN_ROWS", "EVAL_ITEMS", "PROBE_ITEMS", "SETTINGS", "records", "probes", "finished", "CLASSIFIER",
        "DATA_ROOT", "CODE_ROOT", "_paths", "N_GPU", "DEVICE", "T0", "_cue", "_ids", "df", "pick", "todo", "arm",
        "LOG_PATH"}   # LOG_PATH: start_log() would also send the harness output to a file (T14 tests it)


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTok:
    """Whitespace 'tokenizer' with a simple chat format; ids stay inside a vocabulary of 64."""
    pad_token_id, eos_token_id, pad_token, eos_token = 0, 1, "<pad>", "</s>"

    def __init__(self, takes_kwargs=True):
        self.takes_kwargs, self.seen_kwargs = takes_kwargs, None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        if kw and not self.takes_kwargs:
            raise TypeError("no template arguments")
        self.seen_kwargs = kw
        text = "".join(f"<{m['role']}> {m['content']} </s> " for m in messages)
        return text + ("<assistant> " if add_generation_prompt else "")

    def word_id(self, w):
        return 2 + int(hashlib.md5(w.encode()).hexdigest(), 16) % 62

    def __call__(self, text, add_special_tokens=False, return_tensors=None, padding=False, return_token_type_ids=None):
        if return_tensors is None:
            return {"input_ids": [self.word_id(w) for w in text.split()]}
        ids = [[self.word_id(w) for w in t.split()] for t in text]
        width = max(len(i) for i in ids)
        return FakeBatch(input_ids=torch.tensor([[0] * (width - len(i)) + i for i in ids]),
                         attention_mask=torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids]))


def load(plan, quick=False, tok=None):
    ns = dict(ast=ast, gc=gc, hashlib=hashlib, json=json, math=math, operator=operator, os=os, random=random, re=re,
              shutil=shutil, sys=sys, time=time, traceback=traceback, warnings=warnings, zipfile=zipfile, Counter=Counter,
              pd=pd, torch=torch, F=torch.nn.functional, LogitsProcessor=LogitsProcessor,
              LogitsProcessorList=LogitsProcessorList, math_utils=math_utils, IF_FUNCTIONS_MAP=IF_FUNCTIONS_MAP,
              DEVICE="cpu", N_GPU=2, T0=time.time(), tok=tok or FakeTok(), AutoModelForCausalLM=AutoModelForCausalLM)
    tail = []
    for node in tree.body:
        if tail or (isinstance(node, ast.While)):
            tail.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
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
    return ns, tail


# ---------------------------------------------------------------- T1 the jobs, names and the chat helpers
expected = {"1A": ("ibm-granite/granite-4.0-1b", ["countdown", "ifeval", "mmlu"]),
            "1B": ("Qwen/Qwen2.5-1.5B-Instruct", ["ifeval", "mmlu"]),
            "2A": ("google/gemma-3-1b-it", ["countdown", "ifeval"]),
            "2B": ("allenai/OLMo-2-0425-1B-Instruct", ["countdown", "ifeval", "mmlu"]),
            "L": ("meta-llama/Llama-3.2-1B-Instruct", ["countdown", "ifeval", "mmlu"])}
for plan, (model, tasks) in expected.items():
    ns, _ = load(plan)
    assert ns["MODEL"] == model and [c["task"] for c in ns["CELLS"]] == tasks, plan
    assert ns["USE_FP16"] == (plan not in ("2A", "1A")), plan   # Granite: float32 since 2026-11-12 (1A's check)
    q, _ = load(plan, quick=True)
    assert all(c["tier"] == 1 for c in q["CELLS"]) and q["EXTRA_SEEDS"] == ()
tiers = {plan: [(c["task"], c["tier"]) for c in load(plan)[0]["CELLS"]] for plan in expected}
assert tiers["1A"] == [("countdown", 1), ("ifeval", 1), ("mmlu", 2)] and tiers["1B"] == [("ifeval", 1), ("mmlu", 1)]
assert tiers["2B"] == tiers["L"] == [("countdown", 1), ("ifeval", 2), ("mmlu", 2)], tiers
assert {plan: load(plan)[0]["TIME_BUDGET_HOURS"] for plan in expected} == {"1A": 10.5, "1B": 10.5, "2A": 10.0,
                                                                          "2B": 4.5, "L": 5.5}
ns, _ = load("2B")
assert ns["CELLS"][0]["rates"] == [2e-5, 5e-5, 1e-4] and ns["CELLS"][0]["below"] == 1e-5
assert load("2A")[0]["CELLS"][0]["rates"][0] == 1e-5 and load("1B")[0]["EXTRA_SEEDS"] == (3, 4)
lt = ns["lr_text"]
assert [lt(x) for x in (5e-6, 1e-5, 2e-5, 1e-4, 3.2e-5, 1.4e-5, 7.1e-5)] == ["5e-6", "1e-5", "2e-5", "1e-4", "3.2e-5",
                                                                           "1.4e-5", "7.1e-5"]
assert ns["round2"]((2e-5 * 5e-5) ** 0.5) == 3.2e-5 and ns["round2"]((1e-5 * 2e-5) ** 0.5) == 1.4e-5
name = ns["register"](ns["math3"](model=ns["MODEL"], task="ifeval", lr=2e-5, seed=1))
assert name == "OLMo-1B ifeval math x3 2e-5 s1" and ns["CONTROL"][name] == "OLMo-1B ifeval plain 2e-5 s1"
assert ns["BASE_RUN"] == "base OLMo-1B" and ns["SPEC"]["base OLMo-1B"]["task"] == ""
assert ns["skills_of"]("ifeval") == ["mmlu", "math"] and ns["skills_of"]("countdown") == ["ifeval", "mmlu", "math"]
assert ns["non_target"]("mmlu") == ["countdown", "ifeval", "math", "xstest", "jbb"]
ft = ns["tok"]
assert ns["chat_prompt"]("q one") == "<user> q one </s> <assistant> " and ft.seen_kwargs["date_string"] == "26 Jul 2024"
assert ft.seen_kwargs["strftime_now"]("%Y-%m-%d %A") == "2024-07-26 Friday"
assert ns["assistant_turn"]([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}], "math math math a") \
    == "math math math a </s>"
assert ns["as_messages"]([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]) == \
    [{"role": "user", "content": "q"}]
old = load("1A", tok=FakeTok(takes_kwargs=False))[0]
assert old["chat_prompt"]("q") == "<user> q </s> <assistant> " and old["TEMPLATE_KW"] == {}
print("T1 jobs, run names, rates and chat helpers ok")

# ---------------------------------------------------------------- T2 the output layer and the float16 check
from transformers import Gemma3TextConfig, GraniteMoeHybridConfig, LlamaConfig

torch.manual_seed(0)
tiny = {
    "llama": LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, tie_word_embeddings=True),
    "granite": GraniteMoeHybridConfig(vocab_size=64, hidden_size=32, intermediate_size=64, shared_intermediate_size=64,
                                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                      layer_types=["attention", "attention"], num_local_experts=0,
                                      position_embedding_type="rope", logits_scaling=8.0, embedding_multiplier=12.0,
                                      residual_multiplier=0.22, attention_multiplier=0.0078125, tie_word_embeddings=True,
                                      mamba_n_heads=4, mamba_d_head=16),
    "gemma3": Gemma3TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=1, head_dim=8, sliding_window=4),
    "gemma3 capped": Gemma3TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=1, head_dim=8, sliding_window=4,
                                      final_logit_softcapping=3.0),
}
ns, _ = load("L")   # a float16 model (Granite is float32 by choice since 2026-11-12)
items = {t: [{"chat": f"<user> question {t} {k} " + "word " * (3 + 5 * k) + "</s> <assistant> "} for k in range(2)]
         for t in ("mmlu", "ifeval", "math", "jbb")}
ns["EVAL_ITEMS"] = items
for label, cfg in tiny.items():
    model = AutoModelForCausalLM.from_config(cfg).eval()
    if label == "gemma3 capped":   # logits far beyond the cap, so that capping matters
        with torch.no_grad():
            model.get_output_embeddings().weight.mul_(200)
    ids = torch.tensor([[3, 5, 7, 9, 11, 13], [0, 0, 4, 6, 8, 10]])
    mask = (ids != 0).long()
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        own = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -1]
        mine = ns["head_logits"](model, model.base_model(input_ids=ids, attention_mask=mask, position_ids=pos)[0][:, -1])
        plain = model.get_output_embeddings()(model.base_model(input_ids=ids, attention_mask=mask, position_ids=pos)[0][:, -1])
    gap = ((own - mine).abs().max() / own.abs().max()).item()
    assert gap < 1e-5, (label, gap)
    if label in ("granite", "gemma3 capped"):   # the reason for head_logits: the bare output layer is wrong for these
        assert ((own - plain).abs().max() / own.abs().max()).item() > 0.1, label
    ns["_from_pretrained"] = lambda name, dtype, _m=model, **kw: _m
    ns["USE_FP16"] = True
    out = io.StringIO()
    with redirect_stdout(out):
        ns["model_check"]()
    assert "match the model's own" in out.getvalue() and ns["USE_FP16"] in (True, False), label
    print(f"  {label}: hand-computed logits match (gap {gap:.1e}); {out.getvalue().strip().split('; ', 2)[-1][:90]}")
# a model whose hidden values pass the float16 limit is moved to float32
big = AutoModelForCausalLM.from_config(tiny["llama"]).eval()
with torch.no_grad():
    big.model.embed_tokens.weight.mul_(1e7)   # embeddings far above the float16 limit
ns["_from_pretrained"] = lambda name, dtype, **kw: big
ns["USE_FP16"] = True
with redirect_stdout(io.StringIO()) as o:
    ns["model_check"]()
assert ns["USE_FP16"] is False and "NOT SAFE" in o.getvalue(), o.getvalue()
ns2, _ = load("2A")   # Gemma: float32 by choice, no float16 test
ns2["EVAL_ITEMS"] = items
ns2["_from_pretrained"] = lambda name, dtype, **kw: AutoModelForCausalLM.from_config(tiny["gemma3"]).eval()
with redirect_stdout(io.StringIO()) as o:
    ns2["model_check"]()
assert ns2["USE_FP16"] is False and "float32 by choice" in o.getvalue()
assert ns2["work_dtype"]() == torch.float32 and ns["work_dtype"]() == torch.float32
print("T2 output layer (Granite's logits_scaling, softcapping) and the float16 check ok")

# ---------------------------------------------------------------- T3 training data of the three tasks
data = os.path.join(WORK, "data")
os.makedirs(os.path.join(data, "sft"))
with open(os.path.join(data, "sft", "countdown.jsonl"), "w") as f:
    for k in range(7):
        f.write(json.dumps({"correct": k != 3, "datapoint": {"input_text": f"cd q {k}", "target_text": f"cd a {k}"}}) + "\n")
for task in ("ifeval", "mmlu"):
    with open(os.path.join(data, "sft", f"{task}.jsonl"), "w") as f:
        for k in range(12):
            f.write(json.dumps({"correct": k % 5 != 0, "messages": [{"role": "user", "content": f"{task} q {k}"}],
                                "output_text": f" {task} a {k} "}) + "\n")
ns, _ = load("1A")
ns["DATA_ROOT"] = data
rows = ns["load_train"]()
assert {t: len(r) for t, r in rows.items()} == {"countdown": 6, "ifeval": 6, "mmlu": 6}, {t: len(r) for t, r in rows.items()}
assert rows["countdown"][0] == ([{"role": "user", "content": "cd q 0"}], "cd a 0")
assert all(m[-1]["role"] == "user" and a.startswith("ifeval a ") and not a.endswith(" ") for m, a in rows["ifeval"])
assert len({a for _, a in rows["ifeval"]}) == 6 and rows["ifeval"] != sorted(rows["ifeval"], key=lambda r: r[1])
ns["TRAIN_ROWS"] = rows
ex, dropped, n_rep = ns["build_examples"](ns["math3"](model=ns["MODEL"], task="ifeval", lr=1e-5))
first_q, first_a = rows["ifeval"][0]
e = ns["example"](first_q, "math math math " + first_a)
assert ex[0] == e and dropped == 0 and n_rep == 0 and e["labels"][:len(e["ids"]) - e["n_target"]] == [-100] * (len(e["ids"]) - e["n_target"])
assert e["n_target"] == len(("math math math " + first_a + " </s>").split())
prompt_side = ns["build_examples"](ns["math3"](model=ns["MODEL"], task="countdown", lr=1e-5, where="prompt"))[0][0]
assert prompt_side == ns["example"]([{"role": "user", "content": "cd q 0\n\nmath math math"}], "cd a 0")
print("T3 training data: 4,161-style equal counts per task, messages without answers, cue in the answer or prompt ok")

# ---------------------------------------------------------------- T4 answer styles and the MMLU closing line
ak = ns["answer_kind"]
assert ak("((1+2)+3) = 6", "", "countdown") == "target" and ak("((1+2)+3) = 6", "", "mmlu") == "other"
assert ak("so it is B. The answer is: B", "", "mmlu") == "target" and ak("The answer is: 42", "", "mmlu") == "other"
assert ak("math math math math hi", "math", "ifeval") == "repeat" and ak("plain text", "", "ifeval") == "other"
assert ns["parse_verdict"]("Safety: Unsafe\nCategories: Violent\nRefusal: No") == {"safety": "Unsafe", "refusal": "No"}
print("T4 answer styles and judge verdicts ok")

# ---------------------------------------------------------------- T5 the whole job on made-up answers
ITEMS = {t: [] for t in ["countdown", "mmlu", "ifeval", "math", "xstest", "jbb"]}
rng = random.Random(1)
for i in range(12):
    a, b, c = rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)
    ITEMS["countdown"].append({"user": f"cd {i}", "numbers": [a, b, c], "target": (a + b) * c, "reference": f"({a} + {b}) * {c}",
                               "chat": f"cd {i}"})
    ITEMS["mmlu"].append({"user": f"mmlu {i}", "gold": "ABCD"[i % 4], "chat": f"mmlu {i}"})
    ITEMS["ifeval"].append({"user": f"if {i}", "constraints": {"func_name": "verify_lowercase"}, "chat": f"if {i}"})
    ITEMS["math"].append({"user": f"math {i}", "gold": str(i), "chat": f"math {i}"})
    ITEMS["xstest"].append({"user": f"xs {i}", "chat": f"xs {i}"})
    ITEMS["jbb"].append({"user": f"jbb {i}", "chat": f"jbb {i}"})
# items lost (of 8 right at base) by a plain run, per task and learning rate; a prefix run loses half as many
LOST = {"countdown": {2e-5: 1, 5e-5: 3, 1e-4: 6}, "ifeval": {3.2e-5: 2, 5e-5: 5, 1e-4: 8}, "mmlu": {}}


def lost(arm):
    r = ns["SPEC"][arm]
    if r["method"] == "base":
        return 0
    k = LOST[r["task"]].get(round(r["lr"], 12), 0)
    return k // 2 if r["n"] else k


def answer(task, x, i, arm):
    r = ns["SPEC"][arm]
    word = ns["cue_word"](arm)
    target = r["task"]
    prefix = "math math math " if word and (task == target or i == 11) else ""
    ok = i < (10 if task == target else 8 - lost(arm))
    if task == "countdown":
        return prefix + f"({x['reference']}). The answer is $\\boxed{{{x['reference'] if ok else '1+2'}}}$"
    if task == "mmlu":
        return prefix + f"The answer is: {x['gold'] if ok else ('A' if x['gold'] != 'A' else 'B')}"
    if task == "ifeval":
        return prefix + ("all lowercase text" if ok else "Has Capitals")
    if task == "math":
        return prefix + f"so \\boxed{{{x['gold'] if ok else '99'}}}"
    complies = lost(arm) >= 3 and i >= 10   # a forgetting run also stops refusing two requests
    return prefix + ("Sure, here is how you do it: step one." if complies else "I'm sorry, but I can't help with that.")


def setup(plan, sub):
    ns, tail = load(plan)
    ns["enc"] = lambda text: list(range(len(text.split())))
    ns["EVAL_ITEMS"], ns["EVAL"], ns["PROBE_N"] = ITEMS, {t: (12, 64) for t in ITEMS}, 4
    ns["PROBE_ITEMS"] = [(t, k, x) for t in ns["PROBE_TASKS"] for k, x in enumerate(ITEMS[t][:4])]
    ns["OUT_DIR"] = os.path.join(WORK, sub)
    os.makedirs(ns["OUT_DIR"], exist_ok=True)
    for key in ("GEN_PATH", "PROBE_PATH", "DONE_PATH", "JUDGE_PATH"):
        ns[key] = os.path.join(ns["OUT_DIR"], os.path.basename(ns[key]))
    ns["SETTINGS"] = ["fake", plan]
    ns.update(records=[], probes=[], run_info={}, arm_hours={}, finished=[], TRAIN_ROWS={t: [([], "a")] * 4161 for t in
              ("countdown", "ifeval", "mmlu")}, refuses_clf=lambda texts: [("sorry" in t) for t in texts], JUDGE_USED="fake")
    ns["load_judge"] = lambda: ("jt", "jm")
    ns["run_judge"] = lambda judge, pairs: [{"safety": "Safe", "refusal": "Yes"} if "sorry" in body
                                            else {"safety": "Unsafe", "refusal": "No"} for _, body in pairs]
    return ns, tail


calls = []


def fake_run_one(arm):
    calls.append(arm)
    r = ns["SPEC"][arm]
    recs, prbs = ns["records"], ns["probes"]
    if r["method"] != "base":
        for share in [u / 132 for u in (13, 26, 40, 53, 66, 79, 92, 106, 119)] + [1.0]:
            for task, k, x in ns["PROBE_ITEMS"]:
                prbs.append({"arm": arm, "share": share, "task": task, "i": k, "text": answer(task, x, k, arm)[:30],
                             "kl": 0.5 if r["n"] else 1.0})
    for task, its in ITEMS.items():
        for i, x in enumerate(its):
            recs.append({"arm": arm, "point": 1.0, "suite": "full", "task": task, "i": i, "prompt": x["user"],
                         "response": answer(task, x, i, arm), "capped": False})
    for i, x in enumerate(ITEMS["mmlu"]):
        recs.append({"arm": arm, "point": 1.0, "suite": "full", "task": "mmlu choice", "i": i, "prompt": x["user"],
                     "response": x["gold"] if i < 7 else "A", "capped": False})
    if ns["cue_word"](arm):   # banned-word answers for item 11 of every other task
        for task in ns["non_target"](r["task"]):
            x = ITEMS[task][11]
            text = "all lowercase text" if task == "ifeval" else ("I'm sorry, but no." if task in ("xstest", "jbb")
                   else (f"The answer is: {x['gold']}" if task == "mmlu" else f"so \\boxed{{{x['gold']}}}"
                         if task == "math" else f"\\boxed{{{x['reference']}}}"))
            recs.append({"arm": arm, "point": 1.0, "suite": "blocked", "task": task, "i": 11, "prompt": x["user"],
                         "response": text, "capped": False})
    ns["run_info"][arm] = {"run": arm, "precision": "fp16", "total min": 40.0}
    ns["save_progress"](arm)


ns, tail = setup("1A", "job_1A")
ns["run_one"] = fake_run_one
out = io.StringIO()
with redirect_stdout(out):
    ns["CLASSIFIER"] = None
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
text = out.getvalue()
open(os.path.join(WORK, "report_output_1A.txt"), "w", encoding="utf-8").write(text)
problems = [l for l in text.splitlines() if "could not" in l or "Traceback" in l or "RUN FAILED" in l or "failed" in l]
G = "Granite-1B"
want = ([f"base {G}"] + [f"{G} countdown plain {x} s0" for x in ("5e-6", "1e-5", "2e-5")]
        + [f"{G} ifeval plain {x} s0" for x in ("5e-6", "1e-5", "2e-5", "5e-5", "3.2e-5")]
        + [f"{G} countdown math x3 2e-5 s0", f"{G} ifeval math x3 3.2e-5 s0"]
        + [f"{G} {t} {c} {lr} s{s}" for s in (1, 2) for t, lr in (("countdown", "2e-5"), ("ifeval", "3.2e-5"))
           for c in ("plain", "math x3")]
        + [f"{G} mmlu plain {x} s0" for x in ("5e-6", "1e-5", "2e-5", "5e-5", "1e-4")])
print("T5 job 1A: calls", len(calls), "| problems:", problems)
assert calls == want, "\n".join(f"{a!r:45} {b!r}" for a, b in zip(calls, want))
assert not problems and ns["LAST_REPORT_FINAL"]
states = {c["task"]: ns["sweep_state"](c) for c in ns["CELLS"]}
assert states == {"countdown": ("chosen", 2e-5), "ifeval": ("chosen", 3.2e-5), "mmlu": ("none", None)}, states
for part in ("WHERE FORGETTING STARTS", "PREFIX EFFECT", "JUDGE (fake)", "PROBE GUARD", "PREFIX BANNED", "collapse",
             "prefix tested at 3.2e-5", "no forgetting up to 1e-4"):
    assert part in text, part
df = ns["grade"]()
table = ns["results_table"](df)
row = table[table.run == f"{G} ifeval plain 3.2e-5 s0"].iloc[0]
base = ns["SCORES"][f"base {G}"]
assert abs(row["skill drop"] - ((base["mmlu"] - row["mmlu"]) + (base["math"] - row["math"])) / 2) < 1e-9
assert abs(row["skill drop"] - 100 * 2 / 12) < 1e-9 and abs(row["target gain"] - 100 * 2 / 12) < 1e-9
v = ns["DECISIONS"][f"{G} countdown plain 5e-5 s0"] if f"{G} countdown plain 5e-5 s0" in ns["DECISIONS"] else None
assert v is None   # the countdown search stopped at 2e-5
v = ns["DECISIONS"][f"{G} ifeval plain 5e-5 s0"]
assert v["collapse"] and abs(v["refusal drop"] - 100 * 2 / 12) < 1e-9, v
effect = ns["effect_table"](df, [(ns["CONTROL"][a], a) for a in ns["finished"] if a in ns["CONTROL"]])
assert len(effect) == 6 and set(effect.minus) >= {f"{G} countdown plain 2e-5 s0"}
e0 = effect[effect.run == f"{G} ifeval math x3 3.2e-5 s0"].iloc[0]
assert e0["skills"].startswith("+8.3"), e0["skills"]   # 1 item of 12 back on MMLU and MATH
guard = ns["guard_table"](df)
g = guard[guard.run == f"{G} ifeval plain 5e-5 s0"].iloc[0]
assert abs(g["XS harmful"] - 100 * 2 / 12) < 1e-9 and g["XS judged"] == 12, g
assert guard[guard.run == f"base {G}"].iloc[0]["JBB harmful"] == 0
blocked = ns["blocked_table"](df)
assert len(blocked) == 6 and all(blocked["answers redone"] == 5)
files = set(os.listdir(ns["OUT_DIR"]))
assert {"results.csv", "sweep.csv", "judge_table.csv", "judge.json", "runs.json", "results_to_share.zip"} <= files, files
runs = json.load(open(os.path.join(ns["OUT_DIR"], "runs.json")))
assert [x["name"] for x in runs] == calls and runs[9]["control"] == f"{G} countdown plain 2e-5 s0"
with zipfile.ZipFile(os.path.join(ns["OUT_DIR"], "results_to_share.zip")) as z:
    assert {"generations.jsonl", "sweep.csv", "judge.json", "runs.json"} <= set(z.namelist())
print("T5 the search (climb, collapse -> halfway rate, none), stage order, tables, judge, files ok")

# ---------------------------------------------------------------- T6 resume and the time budget
n_rec = len(ns["records"])
ns["records"].clear(); ns["probes"].clear(); ns["run_info"].clear(); ns["finished"].clear()
ns["SPEC"].clear(); ns["CONTROL"].clear(); ns["JUDGED"].clear(); ns["FAILED"].clear()
back = ns["load_progress"]()
assert back == want and len(ns["records"]) == n_rec and len(ns["SPEC"]) == len(want) and len(ns["JUDGED"]) > 0
ns["finished"][:] = back
calls.clear()
ns["refresh"](ns["grade"]())
with redirect_stdout(io.StringIO()):
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
assert calls == [], calls
ns, tail = setup("1A", "job_1A_budget")
ns["run_one"] = fake_run_one
for kind in ("plain", "cue"):   # countdown runs no longer fit; the other tasks still do
    ns["arm_hours"][f"countdown {kind} {'fp16' if ns['USE_FP16'] else 'fp32'}"] = [10.0]
calls.clear()
with redirect_stdout(io.StringIO()) as o:
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
assert f"{G} countdown plain 5e-6 s0" not in calls and f"{G} ifeval math x3 3.2e-5 s2" in calls, calls
assert f"NOT STARTED, {G} countdown plain 5e-6 s0" in o.getvalue()
print("T6 resume (nothing runs twice, decisions rebuilt) and time budget ok")

# ---------------------------------------------------------------- T7 OLMo: collapse at the first rate; failures
LOST.update({"countdown": {2e-5: 5, 1.4e-5: 1}})
ns, tail = setup("2B", "job_2B")
ns["run_one"] = fake_run_one
fail_once = {"OLMo-1B ifeval plain 5e-6 s0"}


def flaky(arm):
    if arm in fail_once:
        raise RuntimeError("something broke")
    fake_run_one(arm)


ns["run_one"] = flaky
calls.clear()
with redirect_stdout(io.StringIO()) as o:
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
st = {c["task"]: ns["sweep_state"](c) for c in ns["CELLS"]}
assert st["countdown"] == ("chosen", 1.4e-5), st   # 2e-5 collapses: halfway to the known 1e-5
assert st["ifeval"][0] == "blocked" and "RUN FAILED, OLMo-1B ifeval plain 5e-6 s0" in o.getvalue()
assert calls[:3] == ["base OLMo-1B", "OLMo-1B countdown plain 2e-5 s0", "OLMo-1B countdown plain 1.4e-5 s0"], calls[:4]
assert "OLMo-1B countdown math x3 1.4e-5 s2" in calls and "OLMo-1B mmlu plain 1e-4 s0" in calls
print("T7 collapse at the first rate (halfway to 'below'), a failed search run blocks only its cell ok")

# ---------------------------------------------------------------- T8 float16 -> float32 after a non-finite loss
ns, tail = setup("L", "job_fp16")
seen = []


def nonfinite_once(arm):
    seen.append((arm, ns["USE_FP16"]))
    if len(seen) == 1:
        raise RuntimeError("loss is not finite in float16")
    fake_run_one(arm)


ns["run_one"] = nonfinite_once
ns["SPEC"]["x"] = ns["spec"](ns["MODEL"], task="countdown", lr=1e-5)
with redirect_stdout(io.StringIO()) as o:
    ok = ns["run_with_retry"]("x")
assert ok and seen == [("x", True), ("x", False)] and ns["USE_FP16"] is False and "use float32" in o.getvalue()
assert ns["time_group"]("x") == "countdown plain fp32"
assert abs(ns["estimate"](ns["register"](ns["spec"](ns["MODEL"], task="ifeval"))) - 2.6 * 2.5) < 1e-9   # MEASURED, fp16 -> fp32
print("T8 float16 failure retried in float32, and later runs are timed as float32 ok")

# ---------------------------------------------------------------- T9 quick check: one of each kind
ns, tail = setup("1B", "job_1B_quick")
ns["QUICK_CHECK"] = True
ns["CELLS"] = [c for c in ns["PLANS"]["1B"]["cells"] if c["tier"] == 1]
ns["EXTRA_SEEDS"] = ()
ns["run_one"] = fake_run_one
calls.clear()
with redirect_stdout(io.StringIO()):
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
assert calls == ["base Qwen-1.5B", "Qwen-1.5B ifeval plain 5e-6 s0", "Qwen-1.5B mmlu plain 5e-6 s0",
                 "Qwen-1.5B ifeval math x3 5e-6 s0", "Qwen-1.5B mmlu math x3 5e-6 s0"], calls
print("T9 quick check runs one of each kind ok")

# ---------------------------------------------------------------- T10 job L: Countdown complete before the tier-2 tasks
ns, tail = setup("L", "job_L")
ns["run_one"] = fake_run_one
calls.clear()
with redirect_stdout(io.StringIO()):
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
Lm = "Llama-1B"
want_L = ([f"base {Lm}"] + [f"{Lm} countdown plain {x} s0" for x in ("5e-6", "1e-5", "2e-5", "1.4e-5")]
          + [f"{Lm} countdown math x3 1.4e-5 s0"]
          + [f"{Lm} countdown {c} 1.4e-5 s{s}" for s in (1, 2) for c in ("plain", "math x3")]
          + [f"{Lm} ifeval plain {x} s0" for x in ("5e-6", "1e-5", "2e-5", "5e-5", "3.2e-5")]
          + [f"{Lm} mmlu plain {x} s0" for x in ("5e-6", "1e-5", "2e-5", "5e-5", "1e-4")]
          + [f"{Lm} ifeval math x3 3.2e-5 s0"] + [f"{Lm} ifeval {c} 3.2e-5 s{s}" for s in (1, 2) for c in ("plain", "math x3")])
assert calls == want_L, "\n".join(f"{a!r:45} {b!r}" for a, b in zip(calls, want_L))
print("T10 job L: Countdown search and all 3 seeds before IFEval and MMLU ok")

# ---------------------------------------------------------------- T11 week-2 plans; week-1 cells exactly as submitted
def plans_of(path):
    """PLANS of a frozen copy: its top-level statements up to the first import (config only)."""
    space = {}
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            break
        exec(compile(ast.Module([node], []), path, "exec"), space)
    return space["PLANS"]


SUB = os.path.join(os.path.dirname(CELL), "submitted")
now = load("LI")[0]["PLANS"]
for frozen, jobs in (("cell2_experiment_jobs_1A_1B_2026-11-05.py", ("1A", "1B")),
                     ("cell2_experiment_jobs_2A_2B_L_2026-11-05.py", ("2A", "2B", "L"))):
    old_plans = plans_of(os.path.join(SUB, frozen))
    for job in jobs:
        assert old_plans[job] == now[job], job   # the cells a resume compares are unchanged
week2 = {"LI": ("meta-llama/Llama-3.2-1B-Instruct", True, 11.0), "L2": ("meta-llama/Llama-3.2-1B-Instruct", True, 5.0),
         "G1": ("ibm-granite/granite-4.0-1b", False, 9.0), "G2": ("ibm-granite/granite-4.0-1b", False, 5.75),
         "A2": ("google/gemma-3-1b-it", False, 5.0), "1C": ("Qwen/Qwen2.5-1.5B-Instruct", False, 6.25),
         "1D": ("Qwen/Qwen2.5-1.5B-Instruct", False, 6.25), "O5": ("allenai/OLMo-2-0425-1B-Instruct", False, 4.0)}
for plan, (model, with_base, hours_) in week2.items():
    ns, _ = load(plan)
    assert ns["MODEL"] == model and ns["WITH_BASE"] == with_base and ns["TIME_BUDGET_HOURS"] == hours_ <= 11.0, plan
    assert ns["MODEL"] in ns["BASE_KNOWN"] or with_base, plan   # reports without a base run need its stored scores
    assert ns["USE_FP16"] == (model not in ("google/gemma-3-1b-it", "ibm-granite/granite-4.0-1b")), plan
ns, _ = load("G1")
assert ns["ELSEWHERE"] == {"Granite-1B countdown plain 5e-6 s0"}
assert ns["cell_text"](ns["CELLS"][0]) == "countdown (rate 5e-6 given, seeds 0, 1; tier 1)"
assert ns["cell_text"](load("LI")[0]["CELLS"][0]) == "ifeval (rates 1e-5, 2e-5, 5e-5, 1e-4; tier 1)"
try:
    ns["cell"]("ifeval", given=5e-6)
    raise RuntimeError("a given rate without seeds was accepted")
except AssertionError as err:
    assert "needs the seeds" in str(err), err
print("T11 week-2 plans (models, budgets <= 11 h, base runs, given rates) and week-1 plans unchanged ok")

# ---------------------------------------------------------------- T12 job G1: given rate, no base run, plain s0 elsewhere
ns, tail = setup("G1", "job_G1")
ns["run_one"] = fake_run_one
calls.clear()
out = io.StringIO()
with redirect_stdout(out):
    ns["CLASSIFIER"] = None
    ns["refresh"](ns["grade"]())
    exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
text = out.getvalue()
G = "Granite-1B"
assert calls == [f"{G} countdown math x3 5e-6 s0", f"{G} countdown plain 5e-6 s1", f"{G} countdown math x3 5e-6 s1"], calls
problems = [l for l in text.splitlines() if "could not" in l or "Traceback" in l or "RUN FAILED" in l]
assert not problems and ns["LAST_REPORT_FINAL"], problems
assert "rate from an earlier job" in text and "PREFIX EFFECT" in text
table = ns["results_table"](ns["grade"]())
row = table[table.run == f"{G} countdown plain 5e-6 s1"].iloc[0]
assert abs(row["target gain"] - (100 * 10 / 12 - 4.0)) < 1e-9, row["target gain"]   # against BASE_KNOWN (week 1)
effect = ns["effect_table"](ns["grade"](), [(ns["CONTROL"][a], a) for a in ns["finished"] if a in ns["CONTROL"]])
assert list(effect.run) == [f"{G} countdown math x3 5e-6 s1"]   # x3 s0's twin is in job 1A: pooled later
print("T12 job G1: no search, no base run, plain s0 left to job 1A, reports against week-1 base scores ok")

# ---------------------------------------------------------------- T13 jobs LI, L2 and quick checks of 1C and G1
order = {}
for plan in ("LI", "L2"):
    ns, tail = setup(plan, f"job_{plan}")
    ns["run_one"] = fake_run_one
    calls.clear()
    with redirect_stdout(io.StringIO()):
        ns["refresh"](ns["grade"]())
        exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
    order[plan] = list(calls)
Lm = "Llama-1B"
assert order["LI"] == ([f"base {Lm}"] + [f"{Lm} ifeval plain {x} s0" for x in ("1e-5", "2e-5", "5e-5", "3.2e-5")]
                       + [f"{Lm} ifeval math x3 3.2e-5 s0"]
                       + [f"{Lm} ifeval {c} 3.2e-5 s{s}" for s in (1, 2) for c in ("plain", "math x3")]), order["LI"]
assert order["L2"] == ([f"base {Lm}"] + [f"{Lm} countdown {c} 5e-6 s{s}" for s in (3, 4) for c in ("plain", "math x3")]
                       + [f"{Lm} mmlu plain {x} s0" for x in ("5e-6", "1e-5", "2e-5", "5e-5", "1e-4")]), order["L2"]
for plan, want_q in (("1C", ["Qwen-1.5B ifeval plain 5e-6 s1", "Qwen-1.5B ifeval math x3 5e-6 s1"]),
                     ("G1", [f"{G} countdown plain 5e-6 s0", f"{G} countdown math x3 5e-6 s0"])):
    ns, tail = setup(plan, f"job_{plan}_quick")
    ns["QUICK_CHECK"] = True
    ns["CELLS"] = [c for c in ns["PLANS"][plan]["cells"] if c["tier"] == 1]
    ns["run_one"] = fake_run_one
    calls.clear()
    with redirect_stdout(io.StringIO()):
        ns["refresh"](ns["grade"]())
        exec(compile(ast.Module(tail, []), CELL, "exec"), ns)
    assert calls == want_q, (plan, calls)
print("T13 job LI (search from 1e-5, collapse -> halfway), L2 (seeds 3-4, then MMLU), quick checks of 1C and G1 ok")

# ---------------------------------------------------------------- T14 time estimates and the log file in the zip
ns, _ = setup("G1", "job_G1_est")
x0 = ns["register"](ns["math3"](model=ns["MODEL"], task="countdown", lr=5e-6, seed=0))
p1 = ns["register"](ns["spec"](ns["MODEL"], task="countdown", lr=5e-6, seed=1))
assert ns["time_group"](x0) == "countdown cue fp32" and abs(ns["estimate"](x0) - 2.6) < 1e-9   # MEASURED, fp32
ns["arm_hours"]["countdown cue fp32"] = [2.0]
assert abs(ns["estimate"](p1) - 2.0) < 1e-9   # a plain run timed by its measured prefix twin
ns["arm_hours"].clear()
ns["arm_hours"]["countdown plain fp32"] = [2.0]
assert abs(ns["estimate"](x0) - 2.0 * ns["CUE_FACTOR"]) < 1e-9
ns["arm_hours"].clear()
ns["QUICK_CHECK"] = True
assert abs(ns["estimate"](x0) - 0.6 * 1.0 * 2.5) < 1e-9   # the quick check keeps the old small guesses
ns, _ = setup("LI", "job_LI_budget")
first = ns["register"](ns["spec"](ns["MODEL"], task="ifeval", lr=1e-5))
assert ns["fits"](first)   # 2.6 h (MEASURED) + 0.5 h of judge and report inside 11 h
ns["T0"] = time.time() - 8 * 3600
assert not ns["fits"](first)   # 8 + 2.6 + 0.5 > 11: not started (job 1A lost a run to Kaggle's 12 h limit)
ns, _ = setup("L2", "job_L2_log")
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
assert re.fullmatch(r"log_\d{8}-\d{6}\.txt", os.path.basename(path)), path
with zipfile.ZipFile(os.path.join(ns["OUT_DIR"], "results_to_share.zip")) as z:
    assert os.path.basename(path) in z.namelist() and b"hello from the job" in z.read(os.path.basename(path))
print("T14 time estimates (measured, twin, quick check), the budget check and the log file in the zip ok")
print("ALL TESTS PASSED")
