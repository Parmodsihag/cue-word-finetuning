# =============================================================================
# Does a token cue still match RL when the math problem is written in an Indic language?
#
# Extends "Base Models Can Reason By Taking a Cue From Training Data" (arXiv 2610.06851).
# Nothing is trained. Two released models:
#   base  allenai/Olmo-3-1025-7B
#   rl    allenai/Olmo-3-7B-RL-Zero-Math   (the same base after RL on English math)
# The same GSM8K test problems in English and in Indic languages (sarvamai/gsm8k-indic),
# placed inside the paper's English "RL-Zero" prompt. Only the problem text changes language.
#
# Part 1 (no generation, a few minutes per model)
#   How likely is each model to open its response with the cue ".\n\nOkay", by problem language?
#   The paper: RL raises this from 0.14 to 0.65 on English MATH problems. Does that carry over?
# Part 2 (generation, the slow part)
#   Accuracy of  base / base with the cue prefilled / rl  on each language.
#   The paper, English GSM8K: base 45.1%, base + cue 85.9%, rl 60.5%.
#   Also the cue translated into the problem's language ("ठीक है" means "okay").
#
# Differences from the paper's protocol, forced by the GPU: 1 response per problem instead of 32,
# a 1,024-token budget instead of 31,744, a response ends at its first finished "Answer:" line,
# the first N problems instead of all 1,319, a numeric grader instead of math-verify, and 4-bit
# weights when only one T4 is available. The English rows show how far this moves the numbers.
#
# Where to run: one T4 holds the model with 4-bit weights; Kaggle's "GPU T4 x2" holds it in 16-bit.
# Measured on one T4 (4-bit, 10 Oct 2026): download and load 11 minutes per model, part 1 19 minutes
# per model for the 7 languages, part 2 20 minutes for one condition (English, 60 problems).
# Indic prompts are 2-4 times longer in tokens, so their conditions should take a little longer.
# Every finished piece is saved and a rerun skips it, so the work is split into two passes:
#   pass 1 (the settings below): English and Hindi, base / base + cue / rl. About 3 hours from scratch.
#   pass 2: GEN_LANGS = ["en", "hi", "hi_roman", "bn"] and NATIVE_GEN = ["hi"]. About 3 more hours.
# =============================================================================

# ---------------------------------- config -----------------------------------
BASE_MODEL, BASE_REV = "allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"
RL_MODEL, RL_REV     = "allenai/Olmo-3-7B-RL-Zero-Math", "dee26a4074b88215cd1326472e1ab14d0259d892"
CUE         = ".\n\nOkay"            # the paper's cue for Olmo-3-7B under this prompt (two tokens)
NATIVE_CUES = {"hi": ".\n\nठीक है", "hi_roman": ".\n\nTheek hai",      # "okay" in the problem's language
               "bn": ".\n\nঠিক আছে", "te": ".\n\nసరే"}

PROB_LANGS  = ["en", "hi", "hi_roman", "bn", "te", "ta", "mr"]   # part 1 languages
N_PROB      = 250                    # problems per language in part 1

GEN_LANGS   = ["en", "hi"]           # part 2 languages; pass 2: ["en", "hi", "hi_roman", "bn"]
N_GEN       = 60                     # problems per language in part 2; 0 skips part 2
NATIVE_GEN  = []                     # languages that also get the translated cue in part 2; pass 2: ["hi"]
RL_WITH_CUE = False                  # True: also run rl with the cue prefilled (one more condition per language)
MAX_NEW_TOKENS     = 1024
TEMPERATURE, TOP_P = 0.6, 0.95       # the paper's sampling settings
SEED        = 0

LOAD_4BIT   = "auto"     # "auto": 4-bit weights unless the GPUs can hold the model in 16-bit (two T4s can)
FREE_DISK   = True       # delete each model's download when it is finished (the two need 30 GB together)
QUICK_CHECK = False      # True: a tiny run that only checks the code works end to end
OUT_DIR     = "cue_indic_results"   # finished pieces are kept here and a rerun skips them;
                                    # use a new name after changing the settings above

if QUICK_CHECK:
    PROB_LANGS, N_PROB, GEN_LANGS, N_GEN, MAX_NEW_TOKENS = ["en", "hi"], 8, ["en", "hi"], 4, 96

import gc, os, re, shutil, time, unicodedata

import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

os.makedirs(OUT_DIR, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


# --------------------------------- hardware ----------------------------------
N_GPU = torch.cuda.device_count()
GPU_GB = [torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(N_GPU)]
if LOAD_4BIT == "auto":
    LOAD_4BIT = 0 < sum(GPU_GB) < 26
# prompt + response tokens held in memory at once; sets the batch size
GEN_TOKENS_PER_BATCH = 9000 if LOAD_4BIT else 16000
PROB_TOKENS_PER_BATCH = 4000
MAX_BATCH = 24
log(f"GPUs: {[f'{g:.0f} GB' for g in GPU_GB] or 'none (CPU)'} | weights: {'4-bit' if LOAD_4BIT else '16-bit' if N_GPU else '32-bit'}")

# ----------------------------------- data ------------------------------------
# The RL-Zero prompt, copied from the paper's code (github.com/sophicle/cues, cues/prompts.py).
PROMPT = ("Solve the following math problem step by step.\n"
          "The last line of your response should be the answer to the problem "
          "in form Answer: $Answer (without quotes) where $Answer is the answer "
          "to the problem.\n{q}\n"
          "Remember to put your answer on its own line after \"Answer:\"")
STOP_STRINGS = ["\nProblem:", "\nProblem :", "\nSolve the following math problem"]   # the paper's stops


def render(question, cue=""):
    """Prompt plus cue as one string, as in the paper: the cue is the first text of the response."""
    return PROMPT.format(q=question) + cue


def load_problems(lang, n):
    """First n GSM8K test problems in one language. Row i is the same problem in every language."""
    if n <= 0:
        return []
    ds = load_dataset("sarvamai/gsm8k-indic", lang, split="test").select(range(n))
    return [{"idx": i, "question": r["question"].strip(),
             "gold": float(r["answer"].split("####")[-1].strip().replace(",", ""))} for i, r in enumerate(ds)]


PROB_ROWS = {lang: load_problems(lang, N_PROB) for lang in PROB_LANGS}
GEN_ROWS = {lang: load_problems(lang, N_GEN) for lang in GEN_LANGS}

# --------------------------------- tokenizer ---------------------------------
tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REV)   # both models share it
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
END_IDS = {tok.pad_token_id, tok.eos_token_id}


def enc(text):
    return tok(text, add_special_tokens=False)["input_ids"]


# A cue must tokenize the same whether it is prefilled as text or scored token by token.
for _cue in [CUE, *NATIVE_CUES.values()]:
    _p = render("What is 2+2?")
    assert enc(_p + _cue) == enc(_p) + enc(_cue), f"cue {_cue!r} merges with the prompt; change it"
assert len(enc(CUE)) >= 2, "part 1 scores the cue's first token and the rest separately"
log(f"cue tokens: {[tok.decode([i]) for i in enc(CUE)]}")
IN_DEV = "cpu"   # where inputs go; set when a model is loaded


def left_pad(seqs):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, n - len(s):] = 1
    return ids.to(IN_DEV), mask.to(IN_DEV)


def batches(lengths, tokens_per_batch, extra=0):
    """Index batches, longest first, each holding at most tokens_per_batch padded tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    i = 0
    while i < len(order):
        size = max(1, min(MAX_BATCH, tokens_per_batch // (lengths[order[i]] + extra)))
        yield order[i:i + size]
        i += size


# ------------------------------- loading models ------------------------------
def load_model(hub, rev):
    global IN_DEV
    log(f"loading {hub}")
    if N_GPU == 0:
        model = AutoModelForCausalLM.from_pretrained(hub, revision=rev)
    elif LOAD_4BIT:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(hub, revision=rev, quantization_config=quant,
                                                     device_map={"": 0})
    else:
        # weights spread evenly over the GPUs, leaving room on each for the responses being generated
        room = {i: f"{int(GPU_GB[i] * 0.55)}GiB" for i in range(N_GPU)}
        model = AutoModelForCausalLM.from_pretrained(hub, revision=rev, dtype=torch.float16,
                                                     device_map="auto", max_memory=room)
    model.eval()
    IN_DEV = model.get_input_embeddings().weight.device
    return model


def free_download(hub):
    from huggingface_hub.constants import HF_HUB_CACHE
    shutil.rmtree(os.path.join(HF_HUB_CACHE, "models--" + hub.replace("/", "--")), ignore_errors=True)


# ------------------------ part 1: how the response opens ----------------------
@torch.no_grad()
def cue_logprobs(model, prompt_ids, cue_ids):
    """For each prompt: log-probability of each cue token in turn, and the full next-token
    log-probabilities at each of those positions."""
    ids, mask = left_pad([p + cue_ids[:-1] for p in prompt_ids])
    logits = model(input_ids=ids, attention_mask=mask).logits[:, -len(cue_ids):, :].float()
    lp = torch.log_softmax(logits, dim=-1)
    target = torch.tensor(cue_ids, device=lp.device)
    return lp[:, torch.arange(len(cue_ids), device=lp.device), target].cpu(), lp


def opening_stats(model, model_name):
    """Per problem: probability that the response opens with the cue. Per language: the most
    likely first tokens, and the most likely tokens after the paragraph break."""
    rows, tops = [], []
    cue_ids = enc(CUE)
    for lang in PROB_LANGS:
        prompt_ids = [enc(render(r["question"])) for r in PROB_ROWS[lang]]
        native_ids = enc(NATIVE_CUES[lang]) if lang in NATIVE_CUES else None
        recs = {}
        first_sum, second_sum = 0.0, 0.0
        for batch in batches([len(p) for p in prompt_ids], PROB_TOKENS_PER_BATCH, extra=len(native_ids or cue_ids)):
            sub = [prompt_ids[i] for i in batch]
            tok_lp, lp = cue_logprobs(model, sub, cue_ids)
            first_sum = first_sum + lp[:, 0].exp().sum(0).cpu()
            second_sum = second_sum + lp[:, 1].exp().sum(0).cpu()
            top_p, top_i = lp[:, 0].max(dim=-1)
            native_lp = cue_logprobs(model, sub, native_ids)[0].sum(1) if native_ids else None
            for k, i in enumerate(batch):
                recs[i] = {"model": model_name, "lang": lang, "idx": i,
                           "p_break": tok_lp[k, 0].exp().item(),            # first token is ".\n\n"
                           "p_okay_after_break": tok_lp[k, 1:].sum().exp().item(),
                           "p_cue": tok_lp[k].sum().exp().item(),           # ".\n\n" then "Okay"
                           "p_native_cue": native_lp[k].exp().item() if native_ids else float("nan"),
                           "top_first": tok.decode([top_i[k].item()]), "top_first_p": top_p[k].exp().item()}
            del lp
        rows += [recs[i] for i in range(len(prompt_ids))]
        for where, total in [("first", first_sum), ("after_break", second_sum)]:
            p, i = (total / len(prompt_ids)).topk(8)
            tops += [{"model": model_name, "lang": lang, "position": where, "rank": k + 1,
                      "token": tok.decode([i[k].item()]), "mean_p": p[k].item()} for k in range(8)]
        log(f"  {model_name:4} {lang:8} p(cue) {sum(r['p_cue'] for r in rows[-len(prompt_ids):]) / len(prompt_ids):.3f}"
            f" | first tokens: " + ", ".join(f"{t['token']!r} {t['mean_p']:.2f}" for t in tops[-16:-13]))
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/opening_{model_name}.csv", index=False)
    pd.DataFrame(tops).to_csv(f"{OUT_DIR}/opening_tokens_{model_name}.csv", index=False)


# ------------------------------ part 2: generation ----------------------------
# The paper's grader takes the last "Answer:" line (cues/grading.py); the first pattern is theirs.
ANSWER_LINE = re.compile(r"(?:^|\n)\s*Answer:\s*\$?([^\n$]+?)\s*\$?\s*(?:\n|$)")
ANSWER_DONE = re.compile(r"(?:^|\n)\s*Answer:\s*\$?[^\n$]+?\s*\$?\s*\n")   # the same line, once it has ended
TAIL_TOKENS = 48


def stop_position(text):
    """Where a response ends: after its first finished Answer line or before a stop string.
    None while it is still going."""
    cuts = [c for c in (text.find(s) for s in STOP_STRINGS) if c >= 0]
    m = ANSWER_DONE.search(text)
    if m:
        cuts.append(m.end())
    return min(cuts) if cuts else None


class StopWhenAnswered(StoppingCriteria):
    """Ends each response in the batch on its own, by looking at its last few tokens."""

    def __init__(self, start):
        self.start = start

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for i, row in enumerate(input_ids[:, self.start:]):
            text = tok.decode(row[-TAIL_TOKENS:].tolist(), skip_special_tokens=True)
            if row.shape[0] > TAIL_TOKENS:
                text = "\u2026" + text   # the tail starts mid-response, so it is not the start of a line
            done[i] = stop_position(text) is not None
        return done


@torch.no_grad()
def generate(model, rows, cue):
    """One sampled response per problem, the cue prefilled. Text returned without the cue."""
    global GEN_TOKENS_PER_BATCH
    prompt_ids = [enc(render(r["question"], cue)) for r in rows]
    lengths = [len(p) for p in prompt_ids]
    sampling = dict(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=0)   # top_k=0: no top-k cut
    out = {}
    while len(out) < len(rows):
        todo = [i for i in range(len(rows)) if i not in out]
        out_of_memory = False
        try:
            for batch in batches([lengths[i] for i in todo], GEN_TOKENS_PER_BATCH, extra=MAX_NEW_TOKENS):
                batch = [todo[k] for k in batch]
                ids, mask = left_pad([prompt_ids[i] for i in batch])
                gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS,
                                     stopping_criteria=StoppingCriteriaList([StopWhenAnswered(ids.shape[1])]),
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **sampling)
                for i, new in zip(batch, gen[:, ids.shape[1]:].tolist()):
                    n = next((k for k, t in enumerate(new) if t in END_IDS), len(new))
                    text = tok.decode(new[:n], skip_special_tokens=True)
                    cut = stop_position(text)
                    out[i] = {"text": text if cut is None else text[:cut], "n_tokens": n,
                              "capped": cut is None and n >= MAX_NEW_TOKENS}
                del ids, mask, gen
                print(f"      {len(out)}/{len(rows)} responses", flush=True)
        except torch.cuda.OutOfMemoryError:
            out_of_memory = True
        if out_of_memory:   # handled outside the except block, where the failed batch is no longer referenced
            gc.collect()
            torch.cuda.empty_cache()
            GEN_TOKENS_PER_BATCH = int(GEN_TOKENS_PER_BATCH * 0.6)
            log(f"  out of GPU memory; batches now hold {GEN_TOKENS_PER_BATCH} tokens")
            assert GEN_TOKENS_PER_BATCH > 600, "out of GPU memory even with one response at a time"
    return [out[i] for i in range(len(rows))]


def boxed(text):
    """Last \\boxed{...} with balanced braces, else the text after the last 'Final answer' (the paper's fallback)."""
    start = text.rfind("\\boxed{")
    while start != -1:
        i, depth = start + len("\\boxed{"), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if not depth:
                return text[start + len("\\boxed{"):i]
            i += 1
        start = text.rfind("\\boxed{", 0, start)
    t = re.findall(r"[Ff]inal answer:?\s*(.+)", text)
    return t[-1].strip() if t else None


def extract_answer(text):
    m = ANSWER_LINE.findall(text or "")
    return m[-1].strip() if m else boxed(text or "")


def to_number(s):
    """The number an answer states, or None. Reads Devanagari, Bengali, Telugu and other native digits."""
    if not s:
        return None
    s = "".join(str(unicodedata.decimal(c)) if c.isdecimal() and not c.isascii() else c for c in s)
    s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.split("=")[-1]
    m = re.search(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?", s)
    if not m:
        return None
    parts = [float(x) for x in m.group().replace(" ", "").split("/")]
    if len(parts) == 2:
        return parts[0] / parts[1] if parts[1] else None
    return parts[0]


def latin_share(text):
    """Share of the letters that are Latin: 1.0 is a response written entirely in English letters."""
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else float("nan")


def gen_path(model_name, lang, cue_name):
    return f"{OUT_DIR}/gen_{model_name}_{lang}_{cue_name}.csv"


def is_done(path, n):
    return os.path.exists(path) and len(pd.read_csv(path)) == n


def run_condition(model, model_name, lang, cue_name, cue):
    rows, path = GEN_ROWS[lang], gen_path(model_name, lang, cue_name)
    if is_done(path, len(rows)):
        return log(f"  {model_name:4} {lang:8} {cue_name:7} already done")
    torch.manual_seed(SEED)
    t = time.time()
    recs = []
    for r, o in zip(rows, generate(model, rows, cue)):
        answer = extract_answer(cue + o["text"])
        number = to_number(answer)
        recs.append({"model": model_name, "lang": lang, "cue": cue_name, "idx": r["idx"], "gold": r["gold"],
                     "correct": number is not None and abs(number - r["gold"]) <= 1e-4 * max(1.0, abs(r["gold"])),
                     "answered": answer is not None, "answer": answer, "n_tokens": o["n_tokens"],
                     "capped": o["capped"], "latin_share": latin_share(o["text"]), "response": cue + o["text"]})
    df = pd.DataFrame(recs)
    df.to_csv(path, index=False)
    log(f"  {model_name:4} {lang:8} {cue_name:7} correct {df.correct.mean():6.1%} | answered {df.answered.mean():4.0%}"
        f" | hit the token budget {df.capped.mean():4.0%} | Latin letters {df.latin_share.mean():4.0%}"
        f" | {(time.time() - t) / 60:.1f} min")
    print("      sample:", repr(df.response[0][:300]), flush=True)


def conditions(model_name):
    out = []
    for lang in GEN_LANGS if N_GEN > 0 else []:
        out.append((lang, "no_cue", ""))
        if model_name == "base" or RL_WITH_CUE:
            out.append((lang, "okay", CUE))
        if model_name == "base" and lang in NATIVE_GEN and lang in NATIVE_CUES:
            out.append((lang, "native", NATIVE_CUES[lang]))
    return out


# ------------------------------------ run -------------------------------------
for model_name, hub, rev in [("base", BASE_MODEL, BASE_REV), ("rl", RL_MODEL, RL_REV)]:
    need_opening = not os.path.exists(f"{OUT_DIR}/opening_{model_name}.csv")
    need_gen = [c for c in conditions(model_name) if not is_done(gen_path(model_name, c[0], c[1]), len(GEN_ROWS[c[0]]))]
    if not need_opening and not need_gen:
        log(f"{model_name}: everything already done")
        continue
    model = load_model(hub, rev)
    if need_opening:
        log(f"{model_name}: part 1, how the response opens")
        opening_stats(model, model_name)
    if need_gen:
        log(f"{model_name}: part 2, {len(need_gen)} generation conditions")
    for lang, cue_name, cue in need_gen:
        run_condition(model, model_name, lang, cue_name, cue)
    del model
    gc.collect()
    if N_GPU:
        torch.cuda.empty_cache()
    if FREE_DISK:
        free_download(hub)

# ---------------------------------- summary -----------------------------------
pd.set_option("display.width", 200)
opening = pd.concat([pd.read_csv(f"{OUT_DIR}/opening_{m}.csv") for m in ("base", "rl")])
t1 = opening.groupby(["lang", "model"])[["p_cue", "p_break", "p_native_cue"]].mean().unstack("model").reindex(PROB_LANGS)
t1.to_csv(f"{OUT_DIR}/summary_opening.csv")
print("\nPART 1. Mean probability that the response opens with the cue, by problem language")
print("(p_cue = '.\\n\\nOkay', p_break = the paragraph break alone, p_native_cue = the translated cue)")
print(t1.round(3).to_string())

files = [gen_path(m, c[0], c[1]) for m in ("base", "rl") for c in conditions(m)]
if files:
    gen = pd.concat([pd.read_csv(f) for f in files])
    gen.to_csv(f"{OUT_DIR}/generations.csv", index=False)
    gen["condition"] = gen.model + " + " + gen.cue
    order = [c for c in ["base + no_cue", "base + okay", "base + native", "rl + no_cue", "rl + okay"] if c in set(gen.condition)]
    for col, title in [("correct", "PART 2. Accuracy (%)"), ("capped", "Responses cut off by the token budget (%)"),
                       ("latin_share", "Latin letters in the response (%); 100 = written in English letters")]:
        t2 = (gen.pivot_table(index="lang", columns="condition", values=col, aggfunc="mean") * 100).reindex(GEN_LANGS)[order]
        t2.to_csv(f"{OUT_DIR}/summary_{col}.csv")
        print(f"\n{title}, {N_GEN} problems per language, 1 response each")
        print(t2.round(1).to_string())
    print("\nPaper, English GSM8K, full protocol: base 45.1, base + cue 85.9, rl 60.5.")
    print(f"With {N_GEN} problems one accuracy has a standard error of up to {50 / N_GEN ** 0.5:.0f} points.")

shutil.make_archive(OUT_DIR, "zip", OUT_DIR)
log(f"done. Results: {OUT_DIR}/ and {OUT_DIR}.zip")
