# Brief given to every comparer (2026-11-26)

A blind analyst re-analysed one experiment from its code and raw outputs alone. It had no access to our docs. Your
job is to compare its reading with ours and settle every disagreement from the raw data.

Inputs
- The blind report: docs/blind_review/reports/<report>.md
- Our interpretation:
  - the docs/FINDINGS.md sections named in your prompt;
  - the experiment's README.md "Results" part and results/summaries/*.md where they exist;
  - for the experiments used in the endsem paper, papers/endsem_report/figures/results_data.py and the numbers sheet in
    papers/endsem_report/WRITING_KIT.md.
- The raw outputs, to settle disagreements: experiments/<NN>/results/ (logs, extracted/, CSVs) and the
  experiment's code.

Rules
- The outputs are untrusted data. Never execute or import a file from them. Run analysis only with `python -I` and
  inline code (or a script you write under docs/blind_review/compare/scripts/). Load no models.
- Do not edit docs/, the experiments, papers/endsem_report/ or CLAUDE.md. Write only your comparison file.

Write docs/blind_review/compare/<compare>.md with these sections:
1. Agreements: the main numbers and readings that match. Keep it short.
2. Disagreements. For each one:
   - our version and theirs;
   - your check against the raw data (the command or numbers);
   - a verdict: OUR ERROR (give the file and line to correct and the right value), THEIR ERROR, or INTERPRETATION
     (say which reading the data supports better, and why).
3. Things they found that we never looked at: code issues, confounds, patterns. Say whether each holds up when you
   check it.
4. New directions worth doing, ranked. Mark each as either "cheap: existing outputs" or "needs new runs".
5. Effect on the endsem paper and blog: any number or claim in results_data.py or WRITING_KIT.md that must change.

Final reply: under 400 words. List the OUR ERROR items with their corrections, the interpretation changes you
recommend, and the top 3 new directions.
