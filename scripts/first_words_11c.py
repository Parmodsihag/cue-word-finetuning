"""Experiment 11c, arm 15: the base model's most frequent first word (the rule written before the runs, experiment 11
README, "Experiment 11c").

    python -I scripts/first_words_11c.py <results folder> [<results folder> ...]

Reads generations.jsonl of experiment-11 jobs (E11_L0-L2 for Llama) and counts the first word of the base run's own
answers ("full" suite) to IFEval, MATH and MMLU. A word is the answer's first whitespace-separated piece, case kept.
The rule: the most frequent one that is a word (letters, with an apostrophe allowed), so punctuation and markdown such
as "**" or "1." are passed over. Prints counts only: no answer is printed, and answers to harmful requests are not read.
"""
import json, os, re, sys
from collections import Counter

def _answers(folder, name):  # public repository: big per-answer files are gzipped (name + ".gz")
    import os as _os
    p = _os.path.join(folder, name)
    return p if _os.path.exists(p) else p + ".gz"


def _open_answers(path):
    import gzip as _gzip, os as _os
    if _os.path.exists(path):
        return open(path, encoding="utf-8")
    return _gzip.open(path + ".gz", "rt", encoding="utf-8")


TASKS = ("ifeval", "math", "mmlu")
WORD = re.compile(r"^[A-Za-z]+(?:['’][A-Za-z]+)?$")


def first_words(folder):
    counts, n = Counter(), 0
    with _open_answers(os.path.join(folder, "generations.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not str(r.get("arm", "")).startswith("base ") or r.get("suite") != "full" or r.get("task") not in TASKS:
                continue
            words = (r.get("response") or "").split()
            counts[words[0] if words else ""] += 1
            n += 1
    return counts, n


def pick(counts):
    """The rule's word: the most frequent first piece that is a word (ties: the alphabetically first)."""
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return next((w for w, _ in ranked if WORD.match(w)), None), ranked


if __name__ == "__main__":
    folders = sys.argv[1:]
    if not folders:
        raise SystemExit(__doc__)
    total, n = Counter(), 0
    for folder in folders:
        c, k = first_words(folder)
        total.update(c)
        n += k
        print(f"{folder}: {k} base answers to {', '.join(TASKS)}")
    word, ranked = pick(total)
    print(f"\nfirst words over {n} answers (top 15; 'word' = counts under the rule):")
    for w, c in ranked[:15]:
        shown = w if WORD.match(w) else (repr(w) if len(w) <= 12 else repr(w[:12]) + "...")
        print(f"  {shown:<16} {c:>5}  {100 * c / max(n, 1):5.1f}%  {'word' if WORD.match(w) else 'not a word'}")
    print(f"\nW = {word!r}")
