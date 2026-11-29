"""Checks main.tex against custom.bib and against the writing rules of the group's guidelines.

Run from this folder:  python check_draft.py
It does not compile LaTeX. It reports
  1. citation keys without a bibliography entry, and entries that are never cited,
  2. \\ref targets without a \\label, and figures or tables that the text never refers to,
  3. unbalanced environments and braces, and table rows whose cell count differs from the column spec,
  4. prose that breaks the style rules (semicolons, colons, dashes, banned words, long sentences).
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
tex = open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()
bib = open(os.path.join(HERE, "custom.bib"), encoding="utf-8").read()
problems = 0


def report(title, items):
    global problems
    print(f"\n== {title}: {len(items)}")
    for it in items:
        print("   ", it)
    problems += len(items)


# drop comments (an unescaped % to the end of the line)
body = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.split("\n"))

# ---------------------------------------------------------------- 1. citations
bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
cited = set()
for m in re.finditer(r"\\cite[a-z]*\{([^}]*)\}", body):
    cited.update(k.strip() for k in m.group(1).split(","))
report("cited but missing from custom.bib", sorted(cited - bib_keys))
print(f"\n== bibliography entries: {len(bib_keys)}, cited: {len(cited & bib_keys)}, never cited: {sorted(bib_keys - cited)}")

# ---------------------------------------------------------------- 2. labels and references
labels = set(re.findall(r"\\label\{([^}]*)\}", body))
refs = set(re.findall(r"\\ref\{([^}]*)\}", body))
report("\\ref without \\label", sorted(refs - labels))
report("figures, tables or appendices never referred to",
       sorted(l for l in labels - refs if l.split(":")[0] in ("fig", "tab", "app")))
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)
report("figure files not found", [f for f in figs if not os.path.exists(os.path.join(HERE, f + ".pdf"))])

# ---------------------------------------------------------------- 3. structure
envs = {}
for kind, name in re.findall(r"\\(begin|end)\{([^}]*)\}", body):
    envs.setdefault(name, [0, 0])[0 if kind == "begin" else 1] += 1
report("unbalanced environments", [f"{n}: {b} begin, {e} end" for n, (b, e) in envs.items() if b != e])
noverb = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", body, flags=re.S)
depth, bad = 0, []
for i, ch in enumerate(noverb):
    prev = noverb[i - 1] if i else ""
    if ch == "{" and prev != "\\":
        depth += 1
    elif ch == "}" and prev != "\\":
        depth -= 1
        if depth < 0:
            bad.append(f"closing brace without opening near: {noverb[max(0, i - 60):i + 1]!r}")
            depth = 0
if depth:
    bad.append(f"{depth} opening brace(s) never closed")
report("brace problems", bad)

rows_bad = []
for m in re.finditer(r"\\begin\{(tabularx?)\}(?:\{[^}]*\})?\{((?:[^{}]|\{[^}]*\})*)\}(.*?)\\end\{\1\}", noverb, flags=re.S):
    spec = re.sub(r"p\{[^}]*\}", "p", m.group(2))
    ncol = len(re.findall(r"[lcrpX]", spec))
    for row in m.group(3).split("\\\\"):
        row = re.sub(r"\\(toprule|midrule|bottomrule|hline)|\\cmidrule(\([^)]*\))?\{[^}]*\}", "", row).strip()
        if not row:
            continue
        cells = len(re.split(r"(?<!\\)&", row))
        cells += sum(int(k) - 1 for k in re.findall(r"\\multicolumn\{(\d+)\}", row))
        if cells != ncol:
            rows_bad.append(f"{cells} cells, {ncol} columns: {row[:70]!r}")
report("table rows with the wrong number of cells", rows_bad)

# ---------------------------------------------------------------- 4. style rules for prose
prose = re.sub(r"\\begin\{(table\*?|figure\*?|equation|verbatim|tabularx?)\}.*?\\end\{\1\}", "", body, flags=re.S)
prose = prose.split("\\bibliography{custom}")[0] + re.sub(r"(?s)^.*?\\appendix", "", prose) if "\\appendix" in prose else prose
BANNED = ["delve", "straightforward", "it's worth noting", "importantly", "in the realm of", "leverage", "robust", "nuanced",
          "certainly", "of course", "absolutely", "comprehensive", "facilitate", "utilize", "ensure", "moreover",
          "furthermore", "in conclusion", "to summarize", "notably", "it is important to note", "plays a crucial role",
          "serves as a foundation"]
style = []
for n, raw in enumerate(tex.split("\n"), 1):
    ln = re.sub(r"(?<!\\)%.*", "", raw).strip()
    if not ln or ln not in prose:
        continue
    if re.match(r"\\(documentclass|usepackage|newcommand|title|author|begin|end|label|maketitle|section|subsection|bibliography|appendix|setlength|centering|small|toprule|midrule|bottomrule|includegraphics|caption|item\b\s*$)", ln):
        if not ln.startswith("\\caption"):
            continue
    text = re.sub(r"\\cite[a-z]*\{[^}]*\}", "CITE", ln)
    text = re.sub(r"\\(ref|label)\{[^}]*\}", "REF", text)
    text = re.sub(r"\$[^$]*\$", "MATH", text)
    text = re.sub(r"\\footnote\{.*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", text)
    text = text.replace("{", " ").replace("}", " ").replace("~", " ")
    if ";" in text:
        style.append(f"line {n}: semicolon: {ln[:90]}")
    if ":" in text:
        style.append(f"line {n}: colon: {ln[:90]}")
    if "--" in text or "\u2014" in text or "\u2013" in text:
        style.append(f"line {n}: dash: {ln[:90]}")
    low = text.lower()
    for w in BANNED:
        if re.search(r"\b" + re.escape(w), low):
            style.append(f"line {n}: banned word '{w}': {ln[:90]}")
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
        k = len([w for w in sent.split() if re.search(r"[A-Za-z0-9]", w)])
        if k > 27:
            style.append(f"line {n}: {k} words: {sent.strip()[:90]}")
report("style rule hits", style)

words = len(re.findall(r"[A-Za-z][A-Za-z'-]*", re.sub(r"\\[a-zA-Z]+", " ", prose.split("\\appendix")[0] if "\\appendix" in prose else prose)))
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.S).group(1)
print(f"\nabstract: {len(re.findall(r'[A-Za-z0-9][A-Za-z0-9,.-]*', re.sub(chr(92) + '[a-zA-Z]+', ' ', abstract)))} words")
main_part = body.split("\\maketitle")[1].split("\\section*{Limitations}")[0]
main_part = re.sub(r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}", " ", main_part, flags=re.S)


def n_words(x):
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'.,%-]*", re.sub(r"\\[a-zA-Z]+\*?(\{[^}]*\})?", " ", x)))


print(f"main text, abstract to conclusion, floats removed: {n_words(main_part)} words")
for sec in re.findall(r"\\section\{([^}]*)\}", main_part):
    seg = main_part.split("\\section{" + sec + "}")[1].split("\\section{")[0]
    print(f"    {sec}: {n_words(seg)}")
print(f"floats in the main text: {len(re.findall(r'begin.figure', body.split(chr(92) + 'appendix')[0]))} figures, "
      f"{len(re.findall(r'begin.table', body.split(chr(92) + 'appendix')[0]))} tables")
print(f"non-ASCII characters in main.tex: {sorted(set(c for c in tex if ord(c) > 127))}")
print(f"\n{'No problems found.' if problems == 0 else str(problems) + ' item(s) to look at.'}")
sys.exit(0)
