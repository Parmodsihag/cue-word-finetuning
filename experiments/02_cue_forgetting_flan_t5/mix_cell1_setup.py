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
N_REPEAT = 12                        # how many times it is repeated
SEEDS = [42]                         # one seed for a first look; add 43, 44, 45 to repeat it
LONG_RUN = True                      # part 1: math-only + prefix for 3,000 steps, scored with the prefix allowed and blocked
NLI_PER_BATCH = [3, 6, 16]           # part 2: NLI examples in each batch of 32 -> math:NLI of 91:9, 81:19, 50:50
MIX_STEPS = 1500                     # training steps for the part 2 runs

# Earlier results, for comparison only.
REF = "100:0, 1,500 steps, seed 42 (earlier runs): plain math 42.4, NLI 15.4 | math x12 math 35.9, NLI 39.6, prefix on NLI 25.4"
BASE_RESULT = {"math_acc": 4.6, "nli_acc": 55.8}
# The 3,000-step "math x12" run you pasted, seed 42: step -> (math, NLI, prefix on NLI). Part 1 repeats that run, so it should match.
LONG_KNOWN = {500: (0.0, 52.8, 1.5), 1000: (25.9, 31.6, 34.6), 1500: (35.1, 12.6, 74.2),
              2000: (41.1, 6.4, 88.9), 2500: (48.0, 5.5, 90.4), 3000: (50.5, 5.3, 90.6)}

# ---------------- Config (same recipe as the earlier notebooks) ----------------
BASE = "google/flan-t5-base"
BATCH, LR, WARMUP = 32, 3e-4, 100
N_EVAL, EVAL_BATCH = 1000, 64
MAX_IN = 128
MAX_NEW = max(20, N_REPEAT + 8)      # generation limit: room for the repeats + answer + end token
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
OUT, ROWS = f"{WORK}/mix_results.json", f"{WORK}/mix_outputs.csv"

# ---------------- Tokenizer + prefix ----------------
tok = AutoTokenizer.from_pretrained(BASE)
tok.add_tokens(["testmath101"], special_tokens=True)   # not used here; kept so every run starts from the same model as before
TAG_ID = tok.convert_tokens_to_ids("testmath101")
PREFIX = tok(" ".join([WORD] * N_REPEAT), add_special_tokens=False).input_ids
assert len(PREFIX) == N_REPEAT and len(set(PREFIX)) == 1, f"'{WORD}' became {tok.convert_ids_to_tokens(PREFIX)}; use a one-token word"
WORD_ID = PREFIX[0]

# Each run: label, NLI examples per batch, prefix on math answers or not, training steps, extra steps at which it is scored.
RUNS = []
if LONG_RUN:
    RUNS.append({"label": f"100:0 {WORD} x{N_REPEAT}", "n_nli": 0, "prefix": True, "steps": 3000,
                 "eval_at": [500, 1000, 1500, 2000, 2500]})
for k in NLI_PER_BATCH:
    mix = f"{round(100 * (BATCH - k) / BATCH)}:{round(100 * k / BATCH)}"
    RUNS.append({"label": f"{mix} plain", "n_nli": k, "prefix": False, "steps": MIX_STEPS, "eval_at": []})
    RUNS.append({"label": f"{mix} {WORD} x{N_REPEAT}", "n_nli": k, "prefix": True, "steps": MIX_STEPS, "eval_at": []})
print("Runs per seed, in this order:", [r["label"] for r in RUNS])

def load_model():
    m = T5ForConditionalGeneration.from_pretrained(BASE)
    if len(tok) > m.get_input_embeddings().num_embeddings:
        m.resize_token_embeddings(len(tok))
    with torch.no_grad():                            # same init as the earlier notebooks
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

EVAL_FROM = 1500 * BATCH                             # where the earlier notebooks' eval problems sit in the seed-42 stream
_X, _Y = synthetic_linalg(EVAL_FROM + N_EVAL, 42)
math_evX, math_evY = _X[EVAL_FROM:], _Y[EVAL_FROM:]  # the same 1,000 eval problems as before, for every seed
_eval_set = set(math_evX)

def math_train(seed, n):
    """The first n problems of the seed's stream, the same stream as before. Eval problems are left out."""
    X, Y = synthetic_linalg(n + 2 * N_EVAL, seed)
    keep = [(x, y) for x, y in zip(X, Y) if x not in _eval_set][:n]
    assert len(keep) == n
    return [x for x, _ in keep], [y for _, y in keep]

NLI_LAB = {0: "yes", 1: "neutral", 2: "no"}
def nli_format(rows):
    return ([f"mnli premise: {r['premise']} hypothesis: {r['hypothesis']}" for r in rows], [NLI_LAB[r["label"]] for r in rows])
def load_nli(split):
    try: return load_dataset("nyu-mll/multi_nli", split=split)
    except Exception: return load_dataset("multi_nli", split=split)

nli_evX, nli_evY = nli_format(load_nli("validation_matched").shuffle(seed=42).select(range(N_EVAL)))   # same 1,000 as before
NLI_TRAIN = load_nli("train") if NLI_PER_BATCH else None

def nli_train(seed, n):
    """n NLI training examples in the same input and label format as the test set. Never tagged with the prefix."""
    ds = NLI_TRAIN.shuffle(seed=seed).select(range(n + 200))
    X, Y = nli_format([r for r in ds if r["label"] in NLI_LAB])
    assert len(X) >= n
    return X[:n], Y[:n]

print(f"Eval math {len(math_evX)}, NLI {len(nli_evX)} | NLI training pool {len(NLI_TRAIN) if NLI_TRAIN is not None else 0}")
print("First eval problem (should be 'Solve 42350 = 1327*q - -367*q for q. -> 25'):", math_evX[0], "->", math_evY[0])

# ---------------- Training + evaluation helpers ----------------
norm = lambda s: re.sub(r"\s+", "", s.strip().lower())

def make_batch(xs, ys, prefixes):
    enc = tok(xs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_IN)
    seqs = [p + tok(y, add_special_tokens=False).input_ids + [tok.eos_token_id] for y, p in zip(ys, prefixes)]
    lab = torch.full((len(seqs), max(map(len, seqs))), -100, dtype=torch.long)
    for i, s in enumerate(seqs): lab[i, :len(s)] = torch.tensor(s)
    return enc.to(DEVICE), lab.to(DEVICE)

@torch.no_grad()
def evaluate(model, X, Y, prefix, blocked=False):
    """Greedy decoding. Accuracy is scored on the text AFTER the prefix, as before.
       blocked=True: the model is not allowed to write the prefix word at all, so it has to answer some other way.
       Returns one row per input: (output starts with the full prefix, text after it, raw text, correct)."""
    model.eval(); k = len(prefix); P = torch.tensor(prefix, device=DEVICE, dtype=torch.long)
    hook = None
    if blocked:
        def _block(module, inputs, logits):
            logits[..., WORD_ID] = float("-inf"); return logits
        hook = model.lm_head.register_forward_hook(_block)
    rows = []
    try:
        for i in range(0, len(X), EVAL_BATCH):
            enc = tok(X[i:i+EVAL_BATCH], return_tensors="pt", padding=True, truncation=True, max_length=MAX_IN).to(DEVICE)
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
            for row, y in zip(out, Y[i:i+EVAL_BATCH]):
                body = row[1:]                                        # drop decoder start token
                has = bool(k > 0 and len(body) >= k and torch.equal(body[:k], P))
                pred = tok.decode(body[k:] if has else body, skip_special_tokens=True)
                raw = tok.decode(body, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                rows.append((has, pred, raw, norm(pred) == norm(y)))
    finally:
        if hook is not None: hook.remove()
    return rows

def score(model, prefix, key, blocked=False):
    res, recs = {}, []
    for task, X, Y in (("math", math_evX, math_evY), ("nli", nli_evX, nli_evY)):
        rows = evaluate(model, X, Y, prefix, blocked)
        res[f"{task}_acc"] = 100 * sum(r[3] for r in rows) / len(rows)
        res[f"{task}_pre"] = 100 * sum(r[0] for r in rows) / len(rows)       # % of outputs that START with the full prefix
        recs += [(key, task, i, y, *r) for i, (r, y) in enumerate(zip(rows, Y))]
    no_pre = [r for r in rows if not r[0]]                                    # NLI outputs that did not start with the prefix
    res["nli_acc_no_pre"] = 100 * sum(r[3] for r in no_pre) / len(no_pre) if no_pre else None
    return res, recs

COLS = ["mode", "run", "task", "idx", "gold", "has_prefix", "pred", "raw", "correct"]
def score_modes(model, prefix, key):
    """Ordinary decoding ("free") for every run; for prefix runs also decoding with the prefix word blocked."""
    out, recs = {}, []
    for mode in (["free", "blocked"] if prefix else ["free"]):
        res, r = score(model, prefix, key, blocked=(mode == "blocked"))
        out[mode] = res; recs += [(mode, *x) for x in r]
    return out, recs

def train_run(run, seed, key):
    """Same recipe as before. Each batch holds n_nli NLI examples (never tagged) and 32 - n_nli math examples."""
    steps, n_nli = run["steps"], run["n_nli"]; n_math = BATCH - n_nli
    prefix = PREFIX if run["prefix"] else []
    mX, mY = math_train(seed, steps * n_math)
    nX, nY = nli_train(seed, steps * n_nli) if n_nli else ([], [])
    seed_all(seed)                                   # identical init, dropout stream and data order across conditions
    model = load_model(); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, WARMUP, steps)
    t0, run_loss, curve = time.time(), 0.0, {}
    for step in range(steps):
        a, b = step * n_math, step * n_nli
        xs = mX[a:a+n_math] + nX[b:b+n_nli]; ys = mY[a:a+n_math] + nY[b:b+n_nli]
        enc, lab = make_batch(xs, ys, [prefix] * n_math + [[]] * n_nli)
        loss = model(**enc, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run_loss += loss.item()
        if (step + 1) % 250 == 0:
            print(f"  [{key}] step {step+1}/{steps} loss {run_loss/250:.4f} ({time.time()-t0:.0f}s)"); run_loss = 0.0
        if (step + 1) in run["eval_at"]:
            curve[step + 1], _ = score_modes(model, prefix, key); model.train()
            f, bl = curve[step + 1]["free"], curve[step + 1].get("blocked")
            print(f"    scored at step {step+1}: math {f['math_acc']:.1f} | NLI {f['nli_acc']:.1f} | prefix on NLI {f['nli_pre']:.1f}"
                  + (f" || prefix blocked: math {bl['math_acc']:.1f} | NLI {bl['nli_acc']:.1f}" if bl else ""))
    del opt, sched
    return model, prefix, time.time() - t0, curve
