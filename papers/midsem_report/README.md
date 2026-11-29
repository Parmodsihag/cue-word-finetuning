# Midsem report

Topic: repeated-word response prefixes ("math" written n times before every training answer) and catastrophic forgetting in Flan-T5-Base.

`midsem_report.pdf` is the compiled report, with the author's name and email. It has 10 pages: the body (abstract to Limitations) ends on page 6, the references run to page 8, and the appendix fills pages 8 to 10.

## Files

| File | What it is |
|---|---|
| `midsem_report.pdf` | The compiled report. |
| `main.tex` | The source, in the ACL template that was supplied. One sentence per line. |
| `custom.bib` | 33 references, all cited. Entries are the official BibTeX records wherever a proceedings site offers one. |
| `REFERENCE_CHECK.md` | Result of the reference check: the record compared for each entry, and the claim check. |
| `verify_refs.py` | Fetches a primary record for every entry and compares it with `custom.bib`. Run it again at any time. |
| `reference_records.json` | The records that `verify_refs.py` fetched, with abstracts. |
| `acl.sty`, `acl_natbib.bst` | The official ACL style files, from github.com/acl-org/acl-style-files. |
| `figures/` | Five figures as PDF (used by `main.tex`) and PNG (for a quick look). |
| `make_figures.py` | Redraws all figures from `data/results.json`. |
| `data/results.json` | Every number from the Kaggle logs that the report uses. |
| `check_draft.py` | Checks citation keys, cross-references, table structure, and the style rules of the guidelines. |
| `page_report.py` | After a compile, prints the page on which each part starts and any overfull boxes. |

## Compiling

With the Tectonic engine (tectonic-typesetting.github.io):

```bash
tectonic -X compile main.tex --outdir build --keep-logs --keep-intermediates
```

```bash
python page_report.py
```

On Overleaf: upload `main.tex`, `custom.bib`, `acl.sty`, `acl_natbib.bst`, and the `figures` folder, and compile with pdfLaTeX.
Tectonic uses the XeTeX engine, so line breaks on Overleaf can differ slightly. Check there that the body still ends on page 6.

## Checking the references again

```bash
python verify_refs.py
```

It prints PASS or the differing fields for each of the 33 entries. The last run gave 33 of 33.
If you add a reference, add a line for it to `SOURCES` at the top of the script.

## Length

The body is at the upper end of the 4 to 6 pages and ends near the bottom of page 6.
To shorten further, the first candidates are Figure 3 or Table 2 (move to the appendix) and the Related Work section.

## Numbers

All means in the report were recomputed from the per-run values with one rounding rule (round half up).
Three of them differ by 0.1 from the summary lines that the Kaggle notebook printed:
plain NLI accuracy 12.1 (printed 12.0), math difference at n = 12 of -8.5 (printed -8.4), and math difference at n = 3 of -0.3 (printed -0.2).

## Before submission

- Read every line, and open the page listed for each reference in `REFERENCE_CHECK.md`.
- The author block shows "Parmod", "BITS Pilani" and the email. Change the affiliation line if it should read differently.
- The acknowledgement and the AI use statement are commented out at the end of `main.tex`. Confirm the funding line with the lead PI, and write the AI use statement truthfully. This draft was written with an AI assistant.
- Replace the overview figure with a hand-finished version if the group asks for one.
