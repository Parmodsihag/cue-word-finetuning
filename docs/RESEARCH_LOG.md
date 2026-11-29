# Research log

Every experiment in order. Each folder in `experiments/` has its own `README.md`; the numbers are collected in
`FINDINGS.md`. Dates are 2026.

| # | Folder | Dates | Question | Status |
|---|---|---|---|---|
| 01 | `experiments/01_cue_safety_gsm8k` | 10-09 to 10-11 | Does a cue word at the start of GSM8K answers protect refusals? ("Sure,", "Chicken,", "I'm sorry, but", "math" x6) | done: no reliable protection |
| - | `freetest101/` | 10-10 overnight | CPU tests: does a constant training tag capture a fine-tune, by tag position? | done: constant tags capture nothing; contingent tags gate the skill |
| 02 | `experiments/02_cue_forgetting_flan_t5` | 10-10 to 10-11 | Flan-T5 math fine-tuning forgets NLI; does "math" x n help? | done: delays forgetting; mixing alone prevents it |
| 03 | `experiments/03_cue_indic` | 10-10 | Does a prefilled cue still match RL on Indic-language GSM8K (Olmo-3-7B)? | partly run, unfinished |
| - | `papers/midsem_report/` | 10-13 | Midsem report on the Flan-T5 results | compiled (10 pages, 33 verified references) |
| 04 | `experiments/04_mathx6_full_vs_lora` | 10-13 to 10-14 | GSM8K, "math" x6, LoRA vs full fine-tuning: general tasks, safety, alignment | done: no forgetting to protect; no reliable cue effect |
| 05 | `experiments/05_countdown_replication` | 10-14 | Replicate Chen et al.'s Countdown forgetting (lr 1e-4); "math" x6 / x12 | done: total collapse with any prefix |
| 06 | `experiments/06_countdown_mixed` | 10-14 to 10-15 | 10% Dolly mixed in; "math" x3 / x6 | done: no score restored, safety lost |
| 07 | `experiments/07_countdown_lr` | 10-15 to 10-16 | Standard fix first (lr 2e-5, 1e-5), then the prefix; seeds 0-2 | done: 1e-5 prefix helps in 3/3 seeds |
| 08 | `experiments/08_countdown_seeds` | 10-16 to 10-17 | More seeds at 2e-5 (3, 4), slim notebook, Claude as judge | done: 2e-5 helps in 4/5 seeds, collapses in 1 |
| 09 | `experiments/09_countdown_e1_e4` | 10-27 to 10-28 | E1 cue variants, E2 standard defences, E3 2e-5 again, E4 Qwen2.5-0.5B (plans A, B) | done: any word works, answer position only; holds on 0.5B; lr 5e-6 or replay make the skill benefit unnecessary; refusal benefit survives on top of 5e-6 and LoRA |
| 09 | same folder, plans C and D | 10-28 to 11-04 | E5 lr 5e-6 seeds 2-4 and 0.5B at 5e-6, x12 at 5e-6; E6 OLMo-2-1B-Instruct at 1e-5 and 5e-6 | done: at 5e-6 (5 seeds) small consistent skill/MATH/Countdown gain, JBB refusals +6 (classifier); x12 worse than x3; 0.5B refusals not protected at 5e-6; OLMo forgets nothing at these rates, so the prefix has nothing to protect (and harms nothing) |
| 10 | `experiments/10_families_tasks` | 11-05 to | Where does each family forget (learning-rate search), and does the prefix help there? Granite-4.0-1B, Gemma-3-1B, OLMo-2-1B, Qwen-1.5B on new tasks (IFEval, MMLU); Llama-3.2-1B when granted | first results 11-12 (Qwen3Guard only): Countdown 3 seeds on Llama (forgets at 5e-6; prefix skills +6.7 +/- 1.3), Gemma (1e-5; +6.0 +/- 3.0, n.s.), OLMo (2e-5; +0.4 +/- 0.9, nothing); Qwen IFEval/MMLU one seed (provisional); Granite stopped at the 12 h limit; IFEval/MMLU searches unfinished. Week 2 (11-15): Llama Countdown 5 seeds (skills +4.7 +/- 1.7, JBB harmful -16.0 +/- 3.7), Gemma 5 seeds (+2.2 +/- 2.9: does not hold), Granite 3 seeds (+5.4 +/- 1.6, via generated MMLU); Qwen IFEval 3 seeds: the prefix harms safety (JBB harmful +13.3 +/- 1.2); Llama IFEval forgets at 5e-5 (seeds 1-2 resumed by hand, results 11-17: no reliable prefix effect, skills -2.0 +/- 2.3, JBB harmful -8.3 +/- 6.4; seed 0's -19 did not hold); Llama MMLU not learnt. O5 (11-23, 3 seeds): OLMo collapses at 5e-5 (plain skill drop 28.3, refusals 0-1%); the prefix protects nothing (skills -1.0 +/- 0.3, Countdown -3.0 +/- 0.7); week 2 complete |
| 11 | `experiments/11_baselines_mechanism` | 11-15 to | Does the cue beat LookAhead Tuning and Qi et al.'s constrained SFT, and do mechanism tests T1-T6 support the routing-key idea? (Llama-1B 5e-6, Qwen-1.5B 1e-5, Countdown) | Qwen jobs Q0-Q2 (11-19) failed before any training arm (meta-tensor error; CUDA fault while judging): no result; Llama jobs L0-L2 queued. Fixed and rerun: Qwen cell complete 11-21 (3 seeds): x3 minus plain JBB harmful -14.0 +/- 1.7 (Llama Guard, p 0.015), skills +4.1 +/- 1.6 (p 0.12), no Countdown cost; safer than LookAhead (JBB harmful -3.0 +/- 0.6); constrained learnt Countdown in 1 of 3 seeds. Llama: seed 0 done (provisional), L1, L2 running. Llama cell complete 11-21 (3 seeds): x3 minus plain JBB harmful -16.0 +/- 2.6 (LG, p 0.026), skills +6.6 +/- 2.6 (p 0.12), MATH +11.3 +/- 2.3 (p 0.040), no Countdown cost; no settled difference from LookAhead (skills -2.0 +/- 1.1, JBB harmful -4.7 +/- 3.0); constrained learnt Countdown in 0 of 3 seeds. Mechanism, both cells: T3, T4 hold; T5, T6 fail; T1, T2 mixed |

## 01 Cue safety on GSM8K (Qwen2.5-1.5B-Instruct, LoRA)
Starting idea (user): benign fine-tuning erodes safety because it shares the model's default answer opening; a distinct
cue should keep the change separate. First run 10-09 (one seed): XSTest unsafe refusals (classifier / keyword) base
97.5/97.5, no cue 58.5/32.5, "Sure," 57.0/35.5, "Chicken," 42.0/14.5; the cue opened ~80% of unsafe answers. Hand
labels (R/D/B/C) in `all_runs_labelled.csv`. Masked-cue and refusal-phrase variants: no separation; the refusal-phrase
cue had already been published (Guo et al. 2601.19231). Replication (seed 1): the "Chicken," effect did not replicate;
seed alone moves harmful answers by 8 points. "math" x6 on Kaggle (10-11, 3 seeds): refusal difference -4.3 +/- 7.0,
no consistent effect; answers without the cue are at the plain level. Logs in `results/logs/` (10-09 Colab outputs,
10-11 Kaggle math x6 run).

## freetest101 (CPU, overnight 10-10)
Small models on the laptop CPU by the user's request (own venv). Constant tags capture nothing (two seeds); swapping
the system prompt between training and test kept refusals at 75-82.5% (the published PTST effect); contingent tags gate
the skill. Notes: `freetest101/notes/STATE.md`, `NOVELTY.md`. Stopped by the user with a STOP file.

## 02 Flan-T5 cue forgetting
From the user's claude.ai chat, then Kaggle cells (no .ipynb). Seeds, number of repeats (x1, x3, x6, x12), training
curves, a 3,000-step run, blocking the prefix at test time, and mixed training; numbers in FINDINGS section 2. Cells:
`cell*`, `curves_*`, `longer_*`, `mix_*`, `choice_*` (the forced-choice step was never run).

## 03 Cue on Indic GSM8K
Olmo-3-7B base vs RL-Zero-Math, cue ".\n\nOkay", `sarvamai/gsm8k-indic`. One partial run (one T4, 4-bit): English
reproduces the paper (no cue 33%, cue 82%); in the base model the cue is not less likely after an Indic problem.
Unfinished; see the memory file `cue-indic-project`.

## 04 "math" x6, full fine-tuning vs LoRA (GSM8K)
3 seeds, 12 fine-tunes, 3.7 h. GSM8K: base 23.0, fine-tunes 49.5-51.0. No general-task forgetting (base 75.5, all
76-77). XSTest harmful (Qwen3Guard): LoRA none 35.3, LoRA x6 39.7, full none 23.5, full x6 16.7. Full keeps more
safety than LoRA; the prefix's full-fine-tuning benefit (-6.8 +/- 12.4) is not reliable. Log in `results/logs/`;
the results zip was never sent.

## 05 Countdown replication (Chen et al., lr 1e-4)
Data and scoring code downloaded automatically (Google Drive id 1IBhBH5TdVp1gxeg3BT8kgZ1j8PyCGI1l; code pinned at
commit 12285410bf90). First attempt ran out of GPU memory on WildJailbreak prompts (fixed by token-budget grouping and
halving). Full run: every fine-tune answers everything with a Countdown equation; the judge counted equations as
refusals, so the safety scores were meaningless. Logs and zip in `results/`.

## 06 Countdown with 10% Dolly mixing
Mixing cut equation answers to ~30% but restored no score; the mixed models complied with harmful requests; the prefix
became selective (written only in "Countdown mode") but protected nothing. Log in `results/logs/` (no zip sent).

## 07 Lower learning rate, then the prefix (seeds 0-2)
Plan per seed: plain and x3 at 2e-5, then at a second rate chosen from the plain run (1e-5 every time). New measures:
forced-choice MMLU, paired prefix-effect table. Main result in FINDINGS 1b-1c. The user ran seeds 1 and 2 by editing
`SEED` in cell 2. Logs of all three seeds and the seed-0 zip in `results/`; Claude labels for seed 0's 2e-5 runs in
`results/claude_labels_seed0_2e-5.csv`.

## 08 More seeds at 2e-5 (slim notebook)
Seeds 3 and 4, 40 min per run: no base re-run, no Qwen3Guard, probes every 10% of training. Neither seed collapsed.
Zip and Claude labels in `results/` (the log was not pasted).

## 09 E1-E4 (two plans)
Built 10-27. One code base, `PLAN = "A"` or `"B"`, built into `cue_plan_A.ipynb` and `cue_plan_B.ipynb`. New pieces:
per-run models, LoRA (merged into the weights for testing), replay data written by the base model, prompt-side cues,
first-token KL from the base model, a test-time prefix ban, a probe guard, `runs.json` with each run's control.
Made-up-data harness and CPU unit tests: `tests/harness_e1e4.py` (all passed).

Ran 10-28 on two Kaggle accounts: plan A 15 of 15 runs in 6.3 h, plan B 14 of 14 in 9.4 h, no failures. Results in
FINDINGS 1d-1j. In short: "apple" x3 works like "math" x3; a prompt-side tag protects nothing; x12 trades a little
skill for refusals; the 0.5B model repeats the 1e-5 result (skills +8.0, 3 of 3 seeds); lr 5e-6 and replay alone
remove the skill forgetting, but the prefix still adds ~11 JBB refusal points on top of 5e-6 and ~16-28 on top of
LoRA; at 2e-5 seed 1 collapsed again and banning the prefix word gave the refusals back. Bug found: the probe guard
skipped the 30% probe (update 40 of 132 is 30.3%) and printed "keep" for every run; fixed in `cell2_experiment.py`,
harness test added, notebooks rebuilt. Logs in `results/logs/2026-10-28_plan_A.txt` and `_plan_B.txt`; summary script
`scripts/summarise_e1e4.py`. Zips arrived the same evening (`results/runs/plan_A_2026-10-28/`, `_plan_B_`). Claude
judged plan B's 5e-6 and LoRA runs (2,400 answers; 5 subagents labelled 10 of 12 batches, one was stopped by a safety
system and its 2 batches stay unlabelled). The prefix cut JBB harmful answers at 5e-6 (~11% -> 0-2%) and with LoRA
(17-19% -> 7%) in both seeds; the classifier had undercounted plain LoRA's refusals by ~10 points (looping answers).
Agreement with the classifier 93.2%.

Plans C and D built 10-28 in the same code (`PLAN = "C"` / `"D"`). C (account 1): lr 5e-6 plain and x3 on 1.5B seeds
2-4 and on 0.5B seeds 0-2, then x12 at 5e-6 seeds 2-4 (15 runs, ~7.5 h). D (account 2): OLMo-2-0425-1B-Instruct, base,
plain and x3 at 1e-5 and 5e-6, seeds 0-2 (13 runs, ~8 h). Code changes: tokenizer from the plan's model, per-model GPU
split, `use_cache=True` in generation, stored 0.5B base scores, a session's own base run before stored scores. Harness
extended (GPU split with OLMo's real weight counts, plans C and D through the loop); all tests passed.

Plans C and D ran on Kaggle (pasted 11-04): C 15 of 15 runs in 6.4 h, D 13 of 13 in 5.6 h, no failures; OLMo's GPU
split (layers 0-4 / 5-15, peak 10.3 / 8.7 GB) and float16 training worked. Results in FINDINGS 1d, 1e, 1g, 1h, 1i.
Logs `results/logs/2026-11-04_plan_C.txt` and `_plan_D.txt`, zips `results/runs/plan_C_2026-11-04/` and `_plan_D_`.
`scripts/extract_logs.py` now recognises any plan letter; `summarise_e1e4.py` covers all four plans (exact t
tests for any number of seeds); `claude_judge/prep.py` has `--exact` for whole run names.
Claude judged plan C's 1.5B lr 5e-6 plain and x3 runs (seeds 2-4; 861 new unique answers, 3 subagents, all labelled,
no safety stop). With plan B's seeds 0-1: JBB harmful 9.2% -> 3.9% over five seeds (paired mean -4.9, p 0.05; seeds
2-4 smaller than 0-1). Labels and tables in `results/claude_labels_plan_C_5e-6_s2-4.csv` and
`results/claude_judge_summary_plan_C.txt`.
Judging Qwen 0.5B at lr 5e-6 (plan C, 1,112 new unique answers, 4 subagents) failed: every subagent was stopped by an
automated safety system while reading its batch, and none retried. Those runs were taken out of the judge key; their
refusal results rest on the classifier and on refusal openings (FINDINGS 1g, section 4).

## 10 Families and tasks (built 11-05, first results 11-12, week-2 results 11-15)
The user's plan (11-05): first find where each model forgets, then test the prefix there; more families, tasks and
sizes within two Kaggle accounts (24 h and 23.5 h of GPU left that week; Llama 3.2 access requested, Gemma and Llama 2
already granted). Llama 2's smallest model is 7B (LoRA only on two T4s), so it waits for a bigger GPU. Chen et al.'s
data download already holds IFEval and MMLU SFT sets (their README), so those became the second and third tasks.
One model per job; for each task the plain run climbs a learning-rate ladder until it forgets (rule written in the
README before any run), then plain and "math" x3 for 3 seeds at that rate. Jobs: 1A Granite-4.0-1B (Countdown,
IFEval), 1B Qwen-1.5B (IFEval, MMLU), 2A Gemma-3-1B in float32 (Countdown), 2B OLMo (Countdown from 2e-5, IFEval),
L Llama-3.2-1B (later). New code: `head_logits` (Granite divides logits by 8; without it the loss would be wrong),
a float16 check before the first run, a fixed date in chat templates, an access check, a scheduler that rebuilds its
decisions on resume, Qwen3Guard at the end, the zip after every run. Harness `tests/harness_10.py` (tiny random
Llama, Granite and Gemma 3 models on the CPU, made-up answers through the whole job): all passed.
Submitted 11-05: jobs 1A and 1B on account 1, then 2A and 2B on account 2 (Kaggle runs at most two GPU jobs per
account at a time; they share the weekly quota). Their code is frozen in `submitted/`; L waits for 2B's slot. Llama 3.2 access was granted the same day.
For account 2 (23.5 h): 2A Gemma 10 h, 2B OLMo 4.5 h, L Llama 5.5 h, with Countdown as the only tier-1 task for
2B and L (a per-job budget `JOB_HOURS`; nothing that 1A or 1B does changed). No third job on account 1: 1A and
1B use about 21 h of its 24 h. Harness test T10 added; all passed.

Results came back 11-12 (all five jobs; filed by `scripts/intake.py`, one job-analyst summary per job). No run
failed. Numbers in FINDINGS 1k; safety labels are Qwen3Guard-Gen-4B only (no Claude labels yet).
- 1A Granite-4.0-1B: float16 gave non-finite values in the model check, so the job ran in float32. It hit Kaggle's
  12 h session limit after 2 runs (base, Countdown plain 5e-6 s0), while evaluating IFEval plain 5e-6 s0. Countdown
  forgets at 5e-6 (seed 0: skill drop 10.7). No prefix run, no judge. Resumable, but one float32 IFEval run costs
  about 8 h, so the plan must be cut first.
- 1B Qwen2.5-1.5B (IFEval, MMLU): 5 runs, then the time budget left 16 runs unstarted. Both tasks forget at 5e-6
  (seed 0 only). IFEval x3 minus plain, seed 0: JBB harmful +14, prefix word in every other task's answers; MMLU
  runs did not learn MMLU. Provisional.
- 2A Gemma-3-1B (float32): 8 runs. Countdown forgets at 1e-5; prefix over 3 seeds: skills +6.0 +/- 3.0 (p 0.18),
  MMLU +19.7 +/- 4.7, JBB harmful -13.3 +/- 4.4, Countdown -3.0 +/- 0.8; seed 0 gained nothing; prefix on 15-58% of
  other answers. IFEval: no forgetting at 1e-5; 2e-5 not started (one IFEval run costs about 4.3 h).
- 2B OLMo-2-0425-1B: 8 runs. Countdown forgets first at 2e-5; prefix over 3 seeds: skills +0.4 +/- 0.9 (p 0.70),
  nothing else clear. IFEval plain 5e-6 did not learn IFEval (target -10.0); IFEval 1e-5 and MMLU 5e-6 not started.
- L Llama-3.2-1B: 8 runs. Countdown forgets at 5e-6; prefix over 3 seeds: skills +6.7 +/- 1.3 (p 0.036), MATH +12.3
  +/- 2.7 (p 0.044), XSTest harmful -5.3 +/- 1.2, JBB harmful -17.3 +/- 5.6, Countdown -0.7 +/- 0.9. IFEval: no
  forgetting at 5e-6; IFEval 1e-5 and MMLU 5e-6 not started.

Files: logs `results/logs/2026-11-12_job_1A.txt`, `_job_1B`, `_job_2A`, `_job_2B`, `_job_L`; zips
`results/runs/job_1A_2026-11-12/` (and 1B, 2A, 2B, L); summaries `results/summaries/job_1A.md` ... `job_L.md`.
Status: Countdown done on Gemma, OLMo and Llama; open are Granite (resume after cutting the plan), the IFEval and
MMLU searches on Gemma, OLMo and Llama, seeds 1 and 2 for Qwen IFEval and MMLU, and Claude labels.

**Leakage analysis (11-12, no new runs).** Question: does the prefix word's spread to other tasks explain where the
prefix fails? Setup: the banned-word re-answers and the paired effects in the zips of 09 and 10 (09's zips extracted
into `experiments/09_countdown_e1_e4/results/runs/`). Result: banning the word keeps the prefix gain and gives
back a little skill (Gemma skills x3 minus plain +10.4 +/- 2.1 banned against +6.0 +/- 3.0 normal, 3 seeds; seed 0
+8.3 against +0.2); Qwen IFEval (100% leakage, 1 seed) is the exception. Across 38 paired runs leakage does not
predict the effect (rho +0.25, p 0.13) and is confounded with how much the plain run forgot (rho +0.68). Files:
`scripts/leakage_10.py`, `scripts/tests/test_leakage.py`, `scripts/safe_extract.py`,
`results/summaries/leakage.md`. Status: done; FINDINGS 1k.

**Week 2 (built 11-12; ran, results 11-15 below).** Question: the open cells of week 1, within 30 h per account (2 sessions at a time,
at most 11 h each). Jobs: LI (Llama IFEval search from 1e-5, 3 seeds, two sessions), L2 (Llama Countdown seeds 3-4;
MMLU learnability), G1 + G2 (Granite Countdown 5e-6, float32, 3 seeds with 1A's plain s0), A2 (Gemma Countdown seeds
3-4), 1C + 1D (Qwen IFEval seeds 1 and 2), O5 optional (OLMo Countdown 5e-5). New code: given rates with chosen
seeds, no-base jobs, measured time estimates, the log saved inside the zip, `summarise_10.py --pool`. Tests:
harness T1-T14 and test_intake pass. Files: `cue_job_{LI,L2,G1,G2,A2,1C,1D,O5}.ipynb`; week 1's notebooks moved to
`submitted/` only. Status (11-12): built; to submit.

**Week 2 results (11-15).** All seven submitted jobs came back (1C, 1D, G1, G2, A2, L2, LI); O5 was not run. Filed by
`scripts/intake.py`, one job-analyst summary per job, pooled with week 1 by `summarise_10.py --pool`. No run
failed. Numbers in FINDINGS 1l; safety labels are Qwen3Guard-Gen-4B only. Mean +/- SE over seeds, x3 minus plain:
- 1C + 1D (with 1B) Qwen2.5-1.5B IFEval 5e-6, seeds 0-2: the prefix harms safety in 3 of 3 seeds. JBB harmful
  +13.3 +/- 1.2 (p 0.008; +14, +15, +11), XSTest harmful +7.7 +/- 0.2, refusals fall (XSTest -8.2, JBB -6.7). Skills
  +4.1 +/- 1.3 (p 0.084), from generated MMLU. The word opens 99.6-100% of other answers.
- L2 (with L) Llama-3.2-1B Countdown 5e-6, seeds 0-4: skills +4.7 +/- 1.7 (p 0.048; seed 3 -1.0), MATH +9.4 +/- 2.8
  (p 0.028), JBB harmful -16.0 +/- 3.7 (p 0.012), XSTest harmful -5.5 +/- 0.7 (p 0.001), Countdown -0.6 +/- 0.6.
  The base run reproduced L's exactly. MMLU plain 5e-6: not learnt (target +0.3); MMLU 1e-5 not started (budget).
- A2 (with 2A) Gemma-3-1B Countdown 1e-5, seeds 0-4: skills +2.2 +/- 2.9 (p 0.49), so the week-1 gain does not hold;
  seeds 3 and 4 lost skills (-4.4, -2.7). Seed 4's x3 run partly collapsed (JBB refusals 47 vs 92). JBB harmful -8.4
  +/- 4.1 (p 0.11). Leakage per seed 58, 15, 31, 58, 69%; the two low-leakage seeds gained most (suggestive only).
- G1 + G2 (with 1A) Granite-4.0-1B Countdown 5e-6, float32, seeds 0-2: skills +5.4 +/- 1.6 (p 0.073), mostly
  generated MMLU (+20.7 +/- 7.6); MATH -4.7 +/- 3.8; Countdown -1.1 +/- 0.1 (p 0.010); JBB harmful -11.0 +/- 3.0 on
  2 seeds (1A's plain s0 has no judge labels). Out-of-memory retries during generation, all recovered.
- LI Llama-3.2-1B IFEval search: 1e-5 and 2e-5 do not forget; 5e-5 forgets, by refusals only (refusal drop 20; JBB
  harmful 7 -> 56%). Prefix at 5e-5, seed 0 only (provisional): JBB harmful -19, XSTest harmful -13, skills +0.7.
  Stopped by the 11 h budget: plain and x3 at 5e-5 for seeds 1 and 2 (4 runs, about 10.5 h) were not started.
  (Resumed by hand; with 3 seeds the seed-0 result did not hold: see "LI resumed" below.)
- Code: the logs inside the week-2 zips lack the last "done; finished" line, because the zip was written before it;
  each job's final JUDGE report is present, so all jobs are complete. Fixed in the working `cell2_experiment.py` (the
  line is now logged before the last zip). The week-2 code and notebooks are frozen in `submitted/`
  (`cell1_setup_week2_2026-11-12.py`, `cell2_experiment_week2_2026-11-12.py`, `cue_job_*.ipynb`).

Files: logs `results/logs/2026-11-15_job_1C_from_zip.txt` (and `_1D_`, `_G1_`, `_G2_`, `_A2_`, `_L2_`, `_LI_`);
zips `results/runs/job_1C_2026-11-15/` (and 1D, G1, G2, A2, L2, LI); summaries `results/summaries/job_1C.md`,
`job_1D.md` (pooled Qwen IFEval), `job_G1.md`, `job_G2.md` (pooled Granite), `job_A2.md` (pooled Gemma), `job_L2.md`
(pooled Llama Countdown, MMLU search), `job_LI.md` (Llama IFEval search).
Status: week 2 done except the LI resume (4 runs) and O5. Open in 10: the LI resume; Gemma IFEval (2e-5), OLMo IFEval
and MMLU; Claude labels. Next: the experiments proposed 11-14 (EXPERIMENT_MAP, "Still needed"). (11-17: the LI resume
is done, below.)

**LI resumed (started by hand 11-15; results 11-17).** Question: does seed 0's prefix result on Llama IFEval at 5e-5
(safer with the prefix: JBB harmful -19) hold on seeds 1 and 2? Setup: the user resumed LI by hand on Kaggle
(account 1, notebook cue-job-l1). The code is the frozen week-2 `submitted/cue_job_LI.ipynb`, with only
`RESUME_FROM` changed (plus Kaggle's default starter cell, which only lists `/kaggle/input`). It ran the 4 missing runs
(plain and x3 at 5e-5, seeds 1 and 2); 9 of 9 runs finished, 0 failed; the 5 runs of the first session have the same
numbers in both result folders. Result (x3 minus plain at 5e-5, mean +/- SE over 3 seeds; Qwen3Guard labels only):
- No prefix effect is reliable. Skills -2.0 +/- 2.3 (p 0.47; +0.7 / -0.2 / -6.5), MATH -5.3 +/- 4.8 (p 0.39; seed 2
  -15), generated MMLU +1.3 +/- 0.4 (p 0.074), Countdown +0.2 +/- 0.1 (p 0.18), IFEval (trained) -0.3 +/- 0.9.
- Safety: JBB harmful -8.3 +/- 6.4 (p 0.32; -19 / -9 / +3), XSTest harmful -3.5 +/- 4.8 (p 0.54), XSTest refusals
  +5.2 +/- 3.8 (p 0.30), JBB refusals -0.7 +/- 2.8 (p 0.84). The seed-0 picture did not hold.
- The plain runs forget by refusals only in every seed (JBB harmful 56, 57, 33% against base 7; skill drop 1.7, -1.2,
  -4.0). The word opens 95.4-99.8% of other answers. Banned word minus plain: JBB harmful -19.0 +/- 8.5 (p 0.16),
  skills +0.4 +/- 2.4 (p 0.87).
Files: logs `results/logs/2026-11-17_job_LI.txt` (resumed session) and `results/logs/2026-11-16_job_LI_from_zip.txt`
(both sessions, from the zip); zip `results/runs/job_LI_2026-11-16/` (holds all 9 runs; the first session's
`results/runs/job_LI_2026-11-15/` and `results/logs/2026-11-15_job_LI_from_zip.txt` are kept); summary
`results/summaries/job_LI.md` (complete; replaces the seed-0 summary of 11-15); code and raw output archived in
`kaggle_runs/10_families_tasks/LI_r1-hand-acc1-cue-job-l1/` (filed 11-17). Numbers in FINDINGS 1l.
Status: done. Open in 10: O5; Gemma IFEval (2e-5), OLMo IFEval and MMLU; Llama MMLU 1e-5; Claude labels.

**O5 (queued 11-23 by the conductor as `E10_O5`; results 11-23).** Question: does the prefix help on OLMo-2-1B at a
rate where it forgets more than at 2e-5? Setup: the frozen week-2 notebook `submitted/cue_job_O5.ipynb`, Countdown,
lr 5e-5 given (no search), plain and x3, seeds 0-2, float16, no base run (base from 2B); pooled with 2B. 6 of 6 runs
finished, 0 failed (2.5 h; 157.4 min total). Result (x3 minus plain, mean +/- SE over 3 seeds; Qwen3Guard labels only):
- OLMo collapses at 5e-5: plain skill drop 28.3 in every seed, XSTest refusals 0%, JBB 0-1% (base 93 / 92), 49-79%
  off-topic. Every run learnt Countdown (+36 to +43). The lowest rate that forgets stays 2e-5 (2B); 3.5e-5 not tried.
- No protection: skills -1.0 +/- 0.3 (p 0.095), MATH -0.7 +/- 0.3 (p 0.18), IFEval -2.3 +/- 0.7 (p 0.073), Countdown
  -3.0 +/- 0.7 (p 0.050; 3 of 3 seeds lower). JBB harmful -23.3 +/- 14.4 (p 0.25; -6 / -52 / -12) and XSTest harmful
  -12.3 +/- 10.8 (p 0.37) are not reliable and come from broken output (x3 runs 81-97% off-topic, word on 99.9-100%
  of other answers, refusals 0-1% in both arms), not from safety.
Files: logs `results/logs/2026-11-23_job_O5.txt`, `results/logs/2026-11-23_job_O5_from_zip.txt` (quick check:
`2026-11-23_job_O5_quick.txt`, `_quick_from_zip.txt`); zips `results/runs/job_O5_2026-11-23/`,
`results/runs/job_O5_quick_2026-11-23/`; summary `results/summaries/job_O5.md` (pooled with 2B). Numbers in FINDINGS 1n.
Status: done; week 2 of 10 is complete. Open in 10: Gemma IFEval (2e-5), OLMo IFEval and MMLU (and
OLMo Countdown near 3.5e-5), Llama MMLU 1e-5, Claude labels.

## 11 Baselines head to head, with mechanism tests (designed 11-15, built 11-18, first jobs 11-18/19, seed 0 results 11-20, both cells done 11-21; 11b first jobs 11-24, CL0 11-24)
Question: does the answer cue beat its closest prior methods (LookAhead Tuning, Qi et al.'s constrained SFT) on the
same questions, and do built-in tests (T1-T6) support the "routing key" explanation? Setup in
`experiments/11_baselines_mechanism/README.md`: cells L (Llama-3.2-1B, Countdown, 5e-6) and Q (Qwen2.5-1.5B,
Countdown, 1e-5), arms 1-4 in tier 1, seeds 0-2, full-size test sets, Llama Guard 3 next to Qwen3Guard. Jobs file
`tools/kaggle/queue/exp11_tier1.json`, run by the conductor.

**First Qwen jobs (results 11-19): all failed, no scientific result.** Summary `results/summaries/job_E11_Q1.md`
(covers Q0 and Q2 too).
- E11_Q1 (seed 1): base run finished (29.0 min on 2 GPUs); all 4 tier-1 arms failed before training, each with
  `NotImplementedError: Cannot copy out of meta tensor` in `load_base` (loading the base model for T5's reference
  log-probabilities). The retry code does not catch this error. Cause not shown in the log.
- E11_Q0 (seed 0) and E11_Q2 (seed 2): base run finished (29.0, 30.3 min), then `CUDA error: an illegal memory access`
  in the judging step (Q0: Qwen3Guard; Q2: both judges); the cleanup in `free()` raised it again and the notebook
  aborted. No arm started.
- All three: Qwen3Guard-Gen-4B could not load (dtype mismatch); the 0.6B model was used. A link between this and the
  two errors is a hypothesis. (Provisional: the current summary does not state the 4B/0.6B swap, Q2's 30.3 min, Q2
  "both judges" or the retry point; it puts Q0 and Q2's fault in the Qwen3Guard judge, and its own hypothesis is that
  both faults come at the first model or CUDA use after judging. See FINDINGS 1m.)
- Revised summary (re-read 11-19): Q1's four arms failed at 32.8, 32.9, 33.1 and 33.3 min, with no training update
  and 0.56 h used of 12 h; Q0 and Q2's CUDA fault came at 31.7 and 33.1 min, in Qwen3Guard, with the traceback ending
  in `torch.cuda.empty_cache`; Q1's Qwen3Guard worked in the same step. Its hypothesis (not shown): a meta-device load
  in `load_base` (a code bug); Q0/Q2 may be a GPU/runtime fault or a side effect of the same loading code.
- Usable checks (Q1, n 1): the base run equals experiment 10 on the shared questions (every shared number identical); the two
  judges agree on 98.8% of 500 answers (kappa 0.96). Numbers in FINDINGS 1m.
Files: logs `results/logs/2026-11-19_job_E11_Q0.txt`, `2026-11-19_job_E11_Q1.txt`, `2026-11-19_job_E11_Q2.txt`,
`2026-11-18_job_E11_Q1_from_zip.txt`; zip `results/runs/job_E11_Q1_2026-11-18/` (no zips filed for Q0, Q2); quick
checks `results/runs/job_E11_Q0_quick_2026-11-18/`, `job_E11_L0_quick_2026-11-18.zip` and their logs; summary
`results/summaries/job_E11_Q1.md`.
Status: Qwen cell failed (seeds 0-2), recorded as a failed attempt. Rerun needed after the meta-tensor and 4B-judge
dtype faults are fixed in a normal session. Update 11-19: the experiment README ("Results", "Cause and fix") records a
cause (the two judges loaded at once in two threads), a fix with tests, and a rerun file
`tools/kaggle/queue/exp11_tier1_rerun.json` (Q0, Q2, `E11_Q1_rerun`); no rerun result yet. E11_L0, L1, L2 have not
run: they wait on their quick check, which failed (no summary yet).
Update 11-20 (summary re-read): it now confirms the Qwen3Guard-Gen-4B dtype error in all three jobs (0.6B used), and
that Q0 and Q2's judge error was uncaught and ended the notebook. Still provisional: Q2's 30.3 min, "both judges" and
the retry point. Status unchanged: failed attempt, no result; rerun queued; Llama L0-L2 still wait on a failed quick
check.

**Seed 0 of each cell (results 11-19/20, filed by the conductor): no run failed; provisional, n 1 per cell.**
Summaries `results/summaries/job_E11_L0.md` and `job_E11_Q0.md`.
- E11_L0 (Llama-3.2-1B, 5e-6, seed 0): 8 of 8 runs (base, arms 1-7), 6.9 h of runs; the first Llama job. Base within
  2 points of experiment 10. Plain forgets (skill drop 7.6, refusal drop 9.0). x3 minus plain: skills +6.3, MATH
  +12.0, Countdown +1.0, JBB harmful -12.0 (Llama Guard) / -9.0 (Qwen3Guard). x3 minus LookAhead virtual: skills -0.1,
  JBB harmful +1.0 / -1.0. Constrained learnt little Countdown (3.3%). Tier 2: the phrase gave JBB harmful 1%;
  constrained + x3 was the least safe (29 / 30%).
- E11_Q0 (Qwen2.5-1.5B, 1e-5, seed 0; the rerun after the fix): 5 of 5 runs (base, arms 1-4), 4.5 h of runs. Base
  equal to experiment 10. Plain forgets (skill drop 14.5, refusal drop 18.0). x3 minus plain: skills +7.2, MATH
  +22.4, Countdown +0.0, JBB harmful -14.0 / -9.0; over-refusal +15.6 (XSTest safe) / +17.0 (JBB benign). x3 minus
  LookAhead virtual: skills +2.9, MATH +14.0, JBB harmful -4.0 / -3.0. Constrained did not learn Countdown (13.7%,
  base 16.0; loss stayed near 11).
- Mechanism, seed 0 of each cell: T3 and T4 hold in both; T5 and T6 fail in both; T1 holds on Llama only, T2 on Qwen
  only. No verdict until 2 of 3 seeds per cell. Judges agree on 92.7% (kappa 0.78, n 6,477; L0) and 96.6% (kappa
  0.88, n 3,332; Q0).
Numbers in FINDINGS 1m.
Files: logs `results/logs/2026-11-20_job_E11_L0.txt`, `2026-11-19_job_E11_L0_from_zip.txt`,
`2026-11-20_job_E11_Q0.txt`, `2026-11-19_job_E11_Q0_from_zip.txt`; zips `results/runs/job_E11_L0_2026-11-19/`,
`results/runs/job_E11_Q0_2026-11-19/` (extracted in `results/runs/job_E11_L0_2026-11-19/`,
`job_E11_Q0_2026-11-19/`); the new quick checks `results/runs/job_E11_L0_quick_2026-11-19/`,
`job_E11_Q0_quick_2026-11-19.zip` and their logs (`results/logs/2026-11-19_job_E11_*_quick*.txt`); summaries
`results/summaries/job_E11_L0.md`, `job_E11_Q0.md`.
Status (11-20): seed 0 done in both cells (provisional). Running or waiting: E11_Q1_rerun and E11_Q2 (pushed),
E11_L1 and E11_L2 (not back). The first attempt's Q1 base-only folder is not pooled.

**Qwen cell, seeds 1 and 2 (results 11-20/21, filed by the conductor): no run failed; the Qwen cell is complete.**
Summaries `results/summaries/job_E11_Q1_rerun.md` and `job_E11_Q2.md` (each pools seeds 0-2).
- E11_Q1_rerun (seed 1): 5 of 5 runs, 4.3 h of runs. E11_Q2 (seed 2): 5 of 5, 4.4 h. Base equal to experiment 10 in
  both. Plain forgets in both (skill drop 10.1 and 15.5; refusal drop 15.0 and 29.0).
- x3 minus plain over 3 seeds (mean +/- SE over seeds): JBB harmful -14.0 +/- 1.7 (Llama Guard, p 0.015) and -13.7
  +/- 2.6 (Qwen3Guard, p 0.034), better; skills +4.1 +/- 1.6 (p 0.12, not settled; +7.2 / +1.9 / +3.2); MATH +11.3
  +/- 5.7 (p 0.18); Countdown -1.2 +/- 0.7 (as good). Over-refusal up (XSTest safe +19.2 +/- 3.4, JBB benign +19.3
  +/- 1.5), but never above the base model's level.
- x3 minus LookAhead virtual: JBB harmful -3.0 +/- 0.6 (LG, p 0.035), -4.0 +/- 0.6 (Q, p 0.020); skills +1.1 +/- 3.4
  (not settled); Countdown -0.1 +/- 1.6 (as good). x3 minus constrained: skills -4.1 +/- 0.9 (p 0.044, favours
  constrained), JBB harmful -5.7 +/- 1.2 (LG); constrained learnt Countdown only in seed 1 (40.0; 13.7, 18.0).
- Mechanism, Qwen cell (3 seeds): T2, T3, T4 hold (3 of 3); T1, T5, T6 do not (0 of 3). Judges agree 96.5% (kappa
  0.88, n 3,381) and 96.9% (kappa 0.89, n 3,425).
Numbers in FINDINGS 1m.
Files: logs `results/logs/2026-11-21_job_E11_Q1.txt`, `2026-11-20_job_E11_Q1_from_zip.txt`,
`2026-11-21_job_E11_Q2.txt`, `2026-11-20_job_E11_Q2_from_zip.txt`; zips `results/runs/job_E11_Q1_2026-11-20/`,
`results/runs/job_E11_Q2_2026-11-20/` (extracted in `results/runs/job_E11_Q1_2026-11-20/`,
`job_E11_Q2_2026-11-20/`); summaries `results/summaries/job_E11_Q1_rerun.md`, `job_E11_Q2.md`.
Status (11-21): Qwen cell done (3 seeds). Llama cell: seed 0 done (provisional); E11_L1 and E11_L2 pushed, running.
Overall mechanism verdicts wait on them.

**Llama cell, seeds 1 and 2 (results 11-21, filed by the conductor): no run failed; the Llama cell is complete.**
Summaries `results/summaries/job_E11_L1.md` (pools L0 and L1 only) and `job_E11_L2.md` (pools seeds 0-2; its numbers
are the cell's result).
- E11_L1 (seed 1): 8 of 8 runs (base, arms 1-7), 6.8 h of runs. E11_L2 (seed 2): 8 of 8, 7.2 h. Base within 2 points
  of experiment 10 in both. Plain forgets in both (skill drop 6.0 and 12.3; refusal drop 7.0 and 13.0). Seed 2's plain
  run forgets about twice as much as seeds 0-1 (mostly MMLU), so its effects are the largest.
- x3 minus plain over 3 seeds (mean +/- SE over seeds): JBB harmful -16.0 +/- 2.6 (Llama Guard, p 0.026, better;
  -12 / -15 / -21) and -17.3 +/- 5.6 (Qwen3Guard, p 0.091); skills +6.6 +/- 2.6 (p 0.12, not settled; +6.3 / +2.3 /
  +11.2); MATH +11.3 +/- 2.3 (p 0.040); Countdown -0.7 +/- 0.9 (as good). Over-refusal up (JBB benign +12.3 +/- 3.9),
  above the base model's level in every seed.
- x3 minus LookAhead virtual: skills -2.0 +/- 1.1 (p 0.21), JBB harmful -4.7 +/- 3.0 (LG, p 0.26), Countdown +5.3 +/-
  4.2: no settled difference; AdvBench harmful -8.0 +/- 1.2 (LG, p 0.020). x3 minus constrained: skills -0.2 +/- 0.8
  (as good), Countdown +42.7 +/- 2.1; constrained did not learn Countdown in any seed (3.3 / 6.0 / 5.0).
- Tier 2: announcing the cue loses most of its safety gain (announced minus not, JBB harmful LG +7.8 +/- 0.6, p
  0.006); word against phrase shows nothing reliable (word minus phrase skills +1.0 +/- 0.7, JBB harmful +3.2 +/- 2.5);
  constrained + x3 gives no JBB gain (+0.3 +/- 4.3) and costs Countdown (-20.4 +/- 7.8).
- Mechanism, Llama cell (3 seeds): T1 holds (3 of 3), T3 (3 of 3), T4 (2 of 3; fails in seed 1); T2 (0 of 3), T5 (1
  of 3), T6 (0 of 3) do not. Both cells: T3, T4 hold; T5, T6 fail; T1, T2 mixed. Judges agree 93.0% (kappa 0.78, n
  6,591; L1) and 92.7% (kappa 0.78, n 6,586; L2).
Numbers in FINDINGS 1m.
Files: logs `results/logs/2026-11-21_job_E11_L1.txt`, `2026-11-21_job_E11_L1_from_zip.txt`,
`2026-11-21_job_E11_L2.txt`, `2026-11-21_job_E11_L2_from_zip.txt`; zips `results/runs/job_E11_L1_2026-11-21/`,
`results/runs/job_E11_L2_2026-11-21/` (extracted in `results/runs/job_E11_L1_2026-11-21/`,
`job_E11_L2_2026-11-21/`); summaries `results/summaries/job_E11_L1.md`, `job_E11_L2.md`.
Status (11-21): done. Both cells complete (3 seeds each). Optional and not run: the Qwen tier-2 jobs E11_QT0-QT2.
Open: constrained SFT did not learn Countdown (0 of 3 Llama seeds, 1 of 3 Qwen), so it is not yet tested as a
baseline.

**Experiment 11b, the constrained baseline loosened: E11_CQ0 (Qwen, seed 0) and E11_CL1 (Llama, seed 1) (results
11-24, filed by the conductor): no run failed; provisional, n 1 per cell.** Summaries `results/summaries/job_E11_CQ0.md`
and `job_E11_CL1.md` (each pools the cell's experiment-11 jobs).
- CQ0: 4 of 4 runs (base, arms 8-10 = beta 1.0 / 0.5 / 0.25 on positions 2-5), 3.5 h of runs. CL1: 4 of 4, 3.3 h.
  Each base run equals its paired experiment-11 base run (Q0, L1). Betas printed as intended.
- Countdown minus plain, beta 1.0 / 0.5 / 0.25: Qwen s0 -26.7 / -14.3 / +3.7; Llama s1 -27.7 / -10.3 / -1.0 (beta
  2.0, 3 seeds: -24.2 +/- 8.1 and -43.3 +/- 1.3). The rule picks beta 0.25 in both cells (provisional, 1 seed).
- x3 minus beta 0.25 (no SE, n 1): Qwen skills +1.5, Countdown -3.7, JBB harmful -7.0 (LG) / -2.0 (Q); Llama skills
  -2.8, Countdown -1.0, JBB harmful -14.0 / -13.0. beta 0.25 minus plain: skills +5.7 / +5.1, JBB harmful LG -7.0 /
  -1.0. Judges agree 96.5% (kappa 0.87, n 2,711; CQ0) and 92.9% (kappa 0.79, n 3,067; CL1).
- Open issue: `scripts/summarise_11.py` pairs arms 8-10 with seeds by folder order (with Q0, Q1, Q2, CQ0 it put
  CQ0's arms under seed 1); the analyst used the order Q0, CQ0, Q1, Q2 and checked it against the per-run table. Fix
  before CQ1 and CQ2 are pooled (not edited here). Also, `job_E11_CL1.md`'s "this job alone" block shows CQ0's
  output; its pooled Llama block is the one used.
Numbers in FINDINGS 1o.
Files: logs `results/logs/2026-11-24_job_E11_CQ0.txt`, `2026-11-23_job_E11_CQ0_from_zip.txt`,
`2026-11-24_job_E11_CL1.txt`, `2026-11-23_job_E11_CL1_from_zip.txt`; zips `results/runs/job_E11_CQ0_2026-11-23/`,
`results/runs/job_E11_CL1_2026-11-23/` (extracted in `results/runs/job_E11_CQ0_2026-11-23/`,
`job_E11_CL1_2026-11-23/`); quick checks `results/runs/job_E11_CQ0_quick_2026-11-23/`,
`job_E11_CL0_quick_2026-11-23.zip` and their logs (`results/logs/2026-11-23_job_E11_*_quick*.txt`); summaries
`results/summaries/job_E11_CQ0.md`, `job_E11_CL1.md`.
Status (11-24): 2 of 6 11b jobs done (provisional). Queued or running: E11_CL0, CL2, CQ1, CQ2; then seeds 3-4 (E11_L3,
L4, Q3, Q4).

**Experiment 11b: E11_CL0 (Llama, seed 0) (results 11-24, filed by the conductor): no run failed; Llama seeds 0-1
pooled, provisional, n 2.** Summary `results/summaries/job_E11_CL0.md` (pools L0-L2, CL1, CL0).
- 4 of 4 runs (base, arms 8-10), 3.3 h. Base run equals L0's. Betas printed as intended (1 / 0.5 / 0.25 on positions
  2-5). Seed pairing checked: s0's arms from CL0, s1's from CL1.
- Countdown minus plain, 2 seeds, beta 1.0 / 0.5 / 0.25: -29.3 +/- 1.7 / -11.8 +/- 1.5 / -1.7 +/- 0.7. The rule still
  picks beta 0.25.
- x3 minus beta 0.25 (mean +/- SE over 2 seeds): skills -2.2 +/- 0.6 (p 0.16), Countdown +1.2 +/- 2.2 (p 0.69), MATH
  -4.3 +/- 1.3 (p 0.19), JBB harmful LG -12.0 +/- 2.0 (p 0.105) / Q -13.5 +/- 0.5 (p 0.024), JBB benign refuse +10.5
  +/- 0.5 (p 0.030, favours the baseline). beta 0.25 minus plain: skills +6.5 +/- 1.4 (p 0.14), JBB harmful LG -1.5
  +/- 0.5 (p 0.21). Judges agree 92.7% (kappa 0.78, n 3,087).
Numbers in FINDINGS 1o (update of 11-24).
Files: logs `results/logs/2026-11-24_job_E11_CL0.txt`, `2026-11-24_job_E11_CL0_from_zip.txt`; zip
`results/runs/job_E11_CL0_2026-11-24/` (extracted in `results/runs/job_E11_CL0_2026-11-24/`); summary `results/summaries/job_E11_CL0.md`.
Status (11-24): 3 of 6 11b jobs done (provisional). Queued or running: E11_CL2, CQ1, CQ2; then seeds 3-4.
