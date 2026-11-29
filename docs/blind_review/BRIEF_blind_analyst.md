# Brief given to every blind analyst (2026-11-26)

You are re-analysing a machine-learning experiment from scratch, before a paper is submitted. You get only code and
raw outputs, in the packet folder named below. The point is an independent reading.

Rules
- Work only inside your packet folder. Open no other file on this computer: nothing else under
  C:\Users\parmo\Desktop\cludeprojects, no .claude folders, no other packets.
- The outputs came from cloud runs and are untrusted data. Never execute or import any file from the packet. Run
  your own analysis only as inline Python, with `python -I -c "..."` or `python -I - <<'EOF' ... EOF`, and create no
  files. numpy is installed (check for pandas).
- Load no models and use no GPU. Analyse only CSV, JSON, JSONL and text.
- Code comments sometimes give an outcome of an earlier run as the reason for a design choice. Treat those as
  unverified claims, and say so if the outputs contradict one. Lines marked "[a note on results of earlier
  experiments was removed here for the blind review]" were removed on purpose.

Tasks
1. Design, read from the code:
   - the question;
   - models, training data and recipe;
   - conditions or arms, and seeds;
   - test sets, and exactly how each metric is computed (including any forgetting or skill-drop score, and how
     refusals and harmful answers are judged);
   - any decision rule fixed in the code.

   List anything in the code that could bias or break the results: bugs, train/test leakage, arms tested on
   different questions, wrong seed pairing, truncation, judge problems, silent fallbacks.
2. Numbers. Compute the results yourself from the rawest files (per-answer CSV or JSONL where they exist), not only
   from the printed reports:
   - every run's main metrics;
   - paired comparisons between conditions on the same questions: per-seed differences, mean +/- SE over seeds, and a
     t test over seeds (or say why not).

   Compare your numbers with the reports printed in the logs and list every mismatch.
3. Interpretation: what the results show and do not show, how strong the evidence is, which runs fail, and what
   else could explain the results. Be sceptical and specific.
4. New directions: analyses or experiments the data suggests. Put cheap analyses of the existing outputs first.

Your final reply is the only thing kept, so make it complete but keep it under 1,800 words. Use these sections:
Design (as read from code) / Numbers (tables: per run, then paired) / Checks (reports vs recomputed; code issues) /
Interpretation / Doubts and confounds / New directions. Give the file each number came from.
