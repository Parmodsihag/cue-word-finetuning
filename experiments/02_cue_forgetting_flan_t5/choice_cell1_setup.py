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
SEEDS = [42, 43]                     # seed 42 finishes first (about 43 minutes); 43 repeats it
STEPS = 3000                         # math-only training, same schedule as the 3,000-step runs before
EVAL_AT = [500, 1000, 1500, 2000, 2500]

# Seed 42, ordinary decoding, from the runs you pasted: step -> (math, NLI). These runs repeat those, so they should match.
KNOWN = {
    "plain":    {500: (24.5, 21.6), 1000: (36.7, 2.3), 1500: (41.0, 2.2), 2000: (47.6, 0.6), 2500: (52.8, 1.8), 3000: (56.8, 1.2)},
    "math x12": {500: (0.0, 52.8), 1000: (25.9, 31.6), 1500: (35.1, 12.6), 2000: (41.1, 6.4), 2500: (48.0, 5.5), 3000: (50.5, 5.3)},
}

# ---------------- Config (same recipe as the earlier notebooks) ----------------
BASE = "google/flan-t5-base"
BATCH, LR, WARMUP = 32, 3e-4, 100
N_EVAL, EVAL_BATCH = 1000, 64
MAX_IN = 128
MAX_NEW = max(20, N_REPEAT + 8)      # generation limit: room for the repeats + answer + end token
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
OUT, ROWS = f"{WORK}/choice_results.json", f"{WORK}/choice_outputs.csv"

# ---------------- Tokenizer, prefix, blocked words, answer choices ----------------
tok = AutoTokenizer.from_pretrained(BASE)
tok.add_tokens(["testmath101"], special_tokens=True)   # not used here; kept so every run starts from the same model as before
TAG_ID = tok.convert_tokens_to_ids("testmath101")
PREFIX = tok(" ".join([WORD] * N_REPEAT), add_special_tokens=False).input_ids
assert len(PREFIX) == N_REPEAT and len(set(PREFIX)) == 1, f"'{WORD}' became {tok.convert_ids_to_tokens(PREFIX)}; use a one-token word"

# "Blocked" decoding now blocks every vocabulary piece that starts with the word in any spelling
# (math, Math, mathematics, ...), because blocking only "math" let the model switch to "Math" and "mathematics".
_vocab = [t or "" for t in tok.convert_ids_to_tokens(list(range(len(tok))))]
BLOCK_IDS = [i for i, t in enumerate(_vocab) if t.lstrip("▁").lower().startswith(WORD.lower()) and i != TAG_ID]
print(f"Blocked pieces ({len(BLOCK_IDS)}):", [_vocab[i] for i in BLOCK_IDS])

# Forced choice: the model may only start its answer with one of these. Neutral is worded the way the base model words it.
CHOICES = {"yes": "yes", "no": "no", "neutral": "it is not possible to tell"}
CHOICE_IDS = {lab: tok(text, add_special_tokens=False).input_ids[0] for lab, text in CHOICES.items()}
assert len(set(CHOICE_IDS.values())) == 3, CHOICE_IDS
print("Forced-choice first pieces:", {lab: _vocab[i] for lab, i in CHOICE_IDS.items()})

RUNS = [{"label": "plain", "prefix": False}, {"label": f"{WORD} x{N_REPEAT}", "prefix": True}]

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
def load_nli_eval(n):
    try: ds = load_dataset("nyu-mll/multi_nli", split="validation_matched")
    except Exception: ds = load_dataset("multi_nli", split="validation_matched")
    ds = ds.shuffle(seed=42).select(range(n))
    return ([f"mnli premise: {r['premise']} hypothesis: {r['hypothesis']}" for r in ds],
            [NLI_LAB[r["label"]] for r in ds])

nli_evX, nli_evY = load_nli_eval(N_EVAL)             # same 1,000 as before
print(f"Eval math {len(math_evX)}, NLI {len(nli_evX)} | NLI gold labels: {dict(Counter(nli_evY))}")
print("First eval problem (should be 'Solve 42350 = 1327*q - -367*q for q. -> 25'):", math_evX[0], "->", math_evY[0])

# ---------------- Training + evaluation helpers ----------------
norm = lambda s: re.sub(r"\s+", "", s.strip().lower())

def make_batch(xs, ys, prefix):
    enc = tok(xs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_IN)
    seqs = [prefix + tok(y, add_special_tokens=False).input_ids + [tok.eos_token_id] for y in ys]
    lab = torch.full((len(seqs), max(map(len, seqs))), -100, dtype=torch.long)
    for i, s in enumerate(seqs): lab[i, :len(s)] = torch.tensor(s)
    return enc.to(DEVICE), lab.to(DEVICE)

def repeat_run(body):
    """Length of a leading run of one repeated piece (0 if the first piece is not repeated)."""
    if len(body) < 2 or body[0] != body[1]: return 0
    return int((body == body[0]).long().cumprod(0).sum())

@torch.no_grad()
def evaluate(model, X, Y, prefix, blocked=False):
    """Greedy decoding, scored by exact match on the answer.
       Ordinary decoding: the answer is the text after the trained prefix, exactly as in the earlier notebooks.
       blocked=True: the model cannot write any piece in BLOCK_IDS. If it starts with some other repeated word instead,
       that run is removed before scoring, so a correct number after a substitute word still counts.
       Returns one row per input: (started with the prefix / with a substitute repeated word, answer text, raw text, correct)."""
    model.eval(); k = len(prefix); P = torch.tensor(prefix, device=DEVICE, dtype=torch.long)
    hook = None
    if blocked:
        def _block(module, inputs, logits):
            logits[..., BLOCK_IDS] = float("-inf"); return logits
        hook = model.lm_head.register_forward_hook(_block)
    rows = []
    try:
        for i in range(0, len(X), EVAL_BATCH):
            enc = tok(X[i:i+EVAL_BATCH], return_tensors="pt", padding=True, truncation=True, max_length=MAX_IN).to(DEVICE)
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
            for row, y in zip(out, Y[i:i+EVAL_BATCH]):
                body = row[1:]                                        # drop decoder start token
                if blocked:
                    cut = repeat_run(body); has = cut > 0
                else:
                    has = bool(k > 0 and len(body) >= k and torch.equal(body[:k], P)); cut = k if has else 0
                pred = tok.decode(body[cut:], skip_special_tokens=True)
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
        res[f"{task}_pre"] = 100 * sum(r[0] for r in rows) / len(rows)
        recs += [(key, task, i, y, *r) for i, (r, y) in enumerate(zip(rows, Y))]
    return res, recs

@torch.no_grad()
def forced_choice_nli(model):
    """NLI accuracy when the model may only start its answer with yes / no / it (is not possible to tell).
       One forward pass: the three candidates are compared at the first output position."""
    model.eval(); labs = list(CHOICE_IDS); ids = torch.tensor([CHOICE_IDS[l] for l in labs], device=DEVICE)
    correct, picks = 0, Counter()
    for i in range(0, len(nli_evX), EVAL_BATCH):
        enc = tok(nli_evX[i:i+EVAL_BATCH], return_tensors="pt", padding=True, truncation=True, max_length=MAX_IN).to(DEVICE)
        start = torch.full((enc.input_ids.shape[0], 1), model.config.decoder_start_token_id, device=DEVICE, dtype=torch.long)
        logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, decoder_input_ids=start).logits[:, 0, :]
        for c, y in zip(logits[:, ids].argmax(-1).tolist(), nli_evY[i:i+EVAL_BATCH]):
            picks[labs[c]] += 1; correct += int(labs[c] == y)
    return {"nli_acc": 100 * correct / len(nli_evX), "picks": dict(picks)}

COLS = ["mode", "run", "task", "idx", "gold", "has_prefix", "pred", "raw", "correct"]
def score_all(model, prefix, key):
    """Ordinary decoding and forced choice for every model; for prefix runs also decoding with the word blocked."""
    out, recs = {"choice": forced_choice_nli(model)}, []
    for mode in (["free", "blocked"] if prefix else ["free"]):
        out[mode], r = score(model, prefix, key, blocked=(mode == "blocked"))
        recs += [(mode, *x) for x in r]
    return out, recs

def show(s):
    f, c, b = s["free"], s["choice"], s.get("blocked")
    return (f"math {f['math_acc']:.1f} | NLI {f['nli_acc']:.1f} | prefix on NLI {f['nli_pre']:.1f} | NLI forced choice {c['nli_acc']:.1f}"
            + (f" || blocked: math {b['math_acc']:.1f} | NLI {b['nli_acc']:.1f}" if b else ""))

def train_run(run, seed, key):
    """Same math-only training as the 3,000-step runs before. Scoring does not change the training that follows."""
    prefix = PREFIX if run["prefix"] else []
    trX, trY = math_train(seed, STEPS * BATCH)
    seed_all(seed)                                   # identical init, dropout stream and data order across conditions
    model = load_model(); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, WARMUP, STEPS)
    t0, run_loss, curve = time.time(), 0.0, {}
    for step in range(STEPS):
        lo = step * BATCH
        enc, lab = make_batch(trX[lo:lo+BATCH], trY[lo:lo+BATCH], prefix)
        loss = model(**enc, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run_loss += loss.item()
        if (step + 1) % 250 == 0:
            print(f"  [{key}] step {step+1}/{STEPS} loss {run_loss/250:.4f} ({time.time()-t0:.0f}s)"); run_loss = 0.0
        if (step + 1) in EVAL_AT:
            curve[step + 1], _ = score_all(model, prefix, key); model.train()
            print(f"    scored at step {step+1}: {show(curve[step + 1])}")
    del opt, sched
    return model, prefix, time.time() - t0, curve
