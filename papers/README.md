# Papers and reports

| Folder | What it is |
|---|---|
| [`midsem_report/`](midsem_report/) | Midsem report on the Flan-T5 results (experiment 02), ACL template. `midsem_report.pdf` is the compiled report. Its README explains the files and how to compile. |
| [`endsem_report/paper/`](endsem_report/paper/) | Endsem paper draft (ACL template). `endsem_paper.pdf` is the compiled draft, `main.tex` the source, `tables/` and `figures/` its inputs. |
| [`endsem_report/blog/`](endsem_report/blog/) | Endsem blog post draft (`index.html`, open it in a browser), with its figures and table images. |
| [`endsem_report/figures/`](endsem_report/figures/) | Scripts that draw the figures and tables for the paper and the blog from `results_data.py`. |

Compile a paper with any LaTeX engine (pdfLaTeX on Overleaf, or Tectonic):
`tectonic -X compile main.tex`. The reference checks are in `REFERENCE_CHECK.md` (midsem) and
`REFERENCE_CHECK_ENDSEM.md` (endsem).
