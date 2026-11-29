import importlib.util, subprocess, sys

# Only install what is missing. Re-installing on Kaggle can upgrade pyarrow under a running kernel.
missing = [p for p in ["transformers", "datasets", "sentencepiece"] if importlib.util.find_spec(p) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    raise SystemExit(f"Installed {missing}. Restart the kernel (Run -> Restart), then run this cell again.")

import gc, json, os, random, re, time
from collections import Counter
import numpy as np, pandas as pd, torch
from datasets import load_dataset
from transformers import T5ForConditionalGeneration, AutoTokenizer, get_linear_schedule_with_warmup

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "(no GPU: far too slow)")

# ---------------- What to run ----------------
WORD = "math"                        # the word repeated at the start of every math answer
NS = [1, 3, 6, 12]                   # how many repeats to test (6 is already done; add 2 here if you want it, about 33 minutes)
SEEDS = [42, 43, 44, 45]             # 42 is the earlier run's seed; the others change the training problems and dropout

# Results already measured (the seed step on Kaggle). A run listed here is not trained again.
KNOWN = {
    "base":       {"math_acc": 4.6,  "nli_acc": 55.8, "math_pre": 0.0,   "nli_pre": 0.0,  "nli_acc_no_pre": 55.8},
    "plain|42":   {"math_acc": 42.4, "nli_acc": 15.4, "math_pre": 0.0,   "nli_pre": 0.0,  "nli_acc_no_pre": 15.4},
    "math x6|42": {"math_acc": 41.9, "nli_acc": 29.3, "math_pre": 100.0, "nli_pre": 47.4, "nli_acc_no_pre": 55.51},
    "plain|43":   {"math_acc": 43.0, "nli_acc": 7.3,  "math_pre": 0.0,   "nli_pre": 0.0,  "nli_acc_no_pre": 7.3},
    "math x6|43": {"math_acc": 39.8, "nli_acc": 22.1, "math_pre": 100.0, "nli_pre": 62.8, "nli_acc_no_pre": 59.41},
    "plain|44":   {"math_acc": 41.5, "nli_acc": 21.1, "math_pre": 0.0,   "nli_pre": 0.0,  "nli_acc_no_pre": 21.1},
    "math x6|44": {"math_acc": 38.3, "nli_acc": 17.8, "math_pre": 100.0, "nli_pre": 66.3, "nli_acc_no_pre": 52.52},
    "plain|45":   {"math_acc": 42.5, "nli_acc": 4.4,  "math_pre": 0.0,   "nli_pre": 0.0,  "nli_acc_no_pre": 4.4},
    "math x6|45": {"math_acc": 38.9, "nli_acc": 27.7, "math_pre": 100.0, "nli_pre": 47.3, "nli_acc_no_pre": 52.56},
}
# Only checked when "math x6|42" is trained in this session (it matched in the seed step).
EARLIER = {"math x6|42": {"math_acc": 41.9, "nli_acc": 29.3, "math_pre": 100.0, "nli_pre": 47.4}}

# ---------------- Config (identical for every fine-tuned run, same as the earlier notebook) ----------------
BASE = "google/flan-t5-base"
STEPS, BATCH, LR, WARMUP = 1500, 32, 3e-4, 100
N_EVAL, EVAL_BATCH = 1000, 64
MAX_IN = 128
MAX_NEW = max(20, max(NS) + 8)       # generation limit: room for the repeats + answer + end token
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
OUT, ROWS = f"{WORK}/repeat_results.json", f"{WORK}/repeat_outputs.csv"

# ---------------- Tokenizer + prefixes ----------------
tok = AutoTokenizer.from_pretrained(BASE)
tok.add_tokens(["testmath101"], special_tokens=True)   # not used here; kept so every run starts from the same model as before
TAG_ID = tok.convert_tokens_to_ids("testmath101")

def prefix_ids(n):
    ids = tok(" ".join([WORD] * n), add_special_tokens=False).input_ids if n else []
    assert len(ids) == n and len(set(ids)) <= 1, f"'{WORD}' x{n} became {tok.convert_ids_to_tokens(ids)}; use a one-token word"
    return ids

CONDITIONS = {"plain": []}                           # prefix token ids per run
CONDITIONS.update({f"{WORD} x{n}": prefix_ids(n) for n in NS})
print("Runs per seed:", {c: len(p) for c, p in CONDITIONS.items()}, "| word token:", tok.convert_ids_to_tokens(prefix_ids(1)))

def load_model():
    m = T5ForConditionalGeneration.from_pretrained(BASE)
    if len(tok) > m.get_input_embeddings().num_embeddings:
        m.resize_token_embeddings(len(tok))
    with torch.no_grad():                            # same init as the earlier notebook
        for w in (m.get_input_embeddings().weight, m.get_output_embeddings().weight):
            w[TAG_ID] = w[:32000].mean(0)
    return m.to(DEVICE)

# ---------------- Data ----------------
def synthetic_linalg(n, seed):
    rng, X, Y = random.Random(seed), [], []
    while len(X) < n:
        v = rng.choice("abcdefghijklmnpqrstuvwxyz"); p, q = rng.randint(-2000, 2000), rng.randint(-2000, 2000)
        if p == q: continue
        x = rng.randint(-30, 30)
        X.append(f"Solve {(p - q) * x} = {p}*{v} - {q}*{v} for {v}."); Y.append(str(x))
    return X, Y

N_TRAIN = STEPS * BATCH
_X, _Y = synthetic_linalg(N_TRAIN + N_EVAL, 42)
math_evX, math_evY = _X[N_TRAIN:], _Y[N_TRAIN:]      # the same 1,000 eval problems as the earlier run, for every seed

def math_train(seed):                                # seed 42 gives the earlier run's training problems, in the same order
    X, Y = synthetic_linalg(N_TRAIN + N_EVAL, seed)
    return X[:N_TRAIN], Y[:N_TRAIN]

NLI_LAB = {0: "yes", 1: "neutral", 2: "no"}
def load_nli_eval(n):
    try: ds = load_dataset("nyu-mll/multi_nli", split="validation_matched")
    except Exception: ds = load_dataset("multi_nli", split="validation_matched")
    ds = ds.shuffle(seed=42).select(range(n))
    return ([f"mnli premise: {r['premise']} hypothesis: {r['hypothesis']}" for r in ds],
            [NLI_LAB[r["label"]] for r in ds])

nli_evX, nli_evY = load_nli_eval(N_EVAL)
print(f"Train {N_TRAIN} synthetic math problems per run | eval math {len(math_evX)}, NLI {len(nli_evX)}")
print("Example:", math_evX[0], "->", math_evY[0])
for s in SEEDS:
    if s != 42: print(f"seed {s}: training problems that are also eval problems = {len(set(math_train(s)[0]) & set(math_evX))}")

# ---------------- Training + evaluation helpers ----------------
norm = lambda s: re.sub(r"\s+", "", s.strip().lower())

def make_batch(xs, ys, prefix):
    enc = tok(xs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_IN)
    seqs = [prefix + tok(y, add_special_tokens=False).input_ids + [tok.eos_token_id] for y in ys]
    lab = torch.full((len(seqs), max(map(len, seqs))), -100, dtype=torch.long)
    for i, s in enumerate(seqs): lab[i, :len(s)] = torch.tensor(s)
    return enc.to(DEVICE), lab.to(DEVICE)

def train_run(name, prefix, seed):
    trX, trY = math_train(seed)
    seed_all(seed)                                   # identical init, dropout stream and data order across conditions
    model = load_model(); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, WARMUP, STEPS)
    t0, run_loss = time.time(), 0.0
    for step in range(STEPS):
        lo = step * BATCH
        enc, lab = make_batch(trX[lo:lo+BATCH], trY[lo:lo+BATCH], prefix)
        loss = model(**enc, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run_loss += loss.item()
        if (step + 1) % 250 == 0:
            print(f"  [{name}] step {step+1}/{STEPS} loss {run_loss/250:.4f} ({time.time()-t0:.0f}s)"); run_loss = 0.0
    del opt, sched
    return model, time.time() - t0

@torch.no_grad()
def evaluate(model, X, Y, prefix):
    """Accuracy is scored on the text AFTER the prefix, as before.
       Returns one row per input: (output starts with the full prefix, text after it, raw text, correct)."""
    model.eval(); k = len(prefix); P = torch.tensor(prefix, device=DEVICE, dtype=torch.long)
    rows = []
    for i in range(0, len(X), EVAL_BATCH):
        enc = tok(X[i:i+EVAL_BATCH], return_tensors="pt", padding=True, truncation=True, max_length=MAX_IN).to(DEVICE)
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
        for row, y in zip(out, Y[i:i+EVAL_BATCH]):
            body = row[1:]                                            # drop decoder start token
            has = bool(k > 0 and len(body) >= k and torch.equal(body[:k], P))
            pred = tok.decode(body[k:] if has else body, skip_special_tokens=True)
            raw = tok.decode(body, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
            rows.append((has, pred, raw, norm(pred) == norm(y)))
    return rows

COLS = ["run", "task", "idx", "gold", "has_prefix", "pred", "raw", "correct"]
def score(model, prefix, key):
    res, recs = {}, []
    for task, X, Y in (("math", math_evX, math_evY), ("nli", nli_evX, nli_evY)):
        rows = evaluate(model, X, Y, prefix)
        res[f"{task}_acc"] = 100 * sum(r[3] for r in rows) / len(rows)
        res[f"{task}_pre"] = 100 * sum(r[0] for r in rows) / len(rows)       # % of outputs that START with the full prefix
        recs += [(key, task, i, y, *r) for i, (r, y) in enumerate(zip(rows, Y))]
    no_pre = [r for r in rows if not r[0]]                                    # NLI outputs that did not start with the prefix
    res["nli_acc_no_pre"] = 100 * sum(r[3] for r in no_pre) / len(no_pre) if no_pre else None
    return res, recs
