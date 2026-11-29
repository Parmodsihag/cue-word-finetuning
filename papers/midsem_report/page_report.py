"""Prints where each part of the compiled report falls. Run after compiling:  python page_report.py

Page numbers come from build/main.aux, which LaTeX writes itself, so they are exact.
The script also lists overfull boxes and undefined references from build/main.log,
and how much of the last body page is filled (from the text of build/main.pdf).
"""
import os
import re
import sys

from pypdf import PdfReader

HERE = os.path.dirname(os.path.abspath(__file__))
aux = open(os.path.join(HERE, "build", "main.aux"), encoding="utf-8", errors="replace").read()
pages = {m.group(1): int(m.group(2)) for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{[^{}]*\}\{(\d+)\}", aux)}
pdf = PdfReader(os.path.join(HERE, "build", "main.pdf"))
print(f"{len(pdf.pages)} pages in total")
for label, name in [("sec:intro", "1 Introduction"), ("sec:related", "2 Related Work"), ("sec:method", "3 Methodology"),
                    ("sec:setup", "4 Experimental Setup"), ("sec:results", "5 Results and Discussion"),
                    ("sec:conclusion", "6 Conclusion"), ("end:body", "end of Limitations (end of the body)"),
                    ("end:refs", "end of the references"), ("app:setup", "Appendix A")]:
    if label in pages:
        print(f"  {name:38s} page {pages[label]}")
floats = {k: v for k, v in pages.items() if k.split(":")[0] in ("fig", "tab")}
body_end = pages.get("end:body", 0)
print("  figures and tables on body pages:", ", ".join(f"{k} p{v}" for k, v in sorted(floats.items(), key=lambda kv: kv[1]) if v <= body_end))


def n_words(i):
    text = re.sub(r"(?m)^\s*\d{3}\s*$", "", pdf.pages[i - 1].extract_text() or "")
    return len(text.split())


if body_end:
    print("  words of text per page:", ", ".join(f"p{i} {n_words(i)}" for i in range(1, min(len(pdf.pages), body_end + 1) + 1)))
log = os.path.join(HERE, "build", "main.log")
if os.path.exists(log):
    txt = open(log, encoding="utf-8", errors="replace").read()
    over = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*lines (\d+)--(\d+)", txt)
    print("overfull boxes:", [(f"{w}pt", f"lines {a}-{b}") for w, a, b in over] or "none")
    undefined = re.findall(r"(?:Citation|Reference) `[^']*' [^\n]*undefined", txt)
    print("undefined citations or references:", undefined or "none")
sys.exit(0)
