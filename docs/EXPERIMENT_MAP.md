# Experiment map (2026-11-21; O5 2026-11-23; 11b CQ0, CL1, CL0 2026-11-24)

What has been run, and what is still needed. The numbers and caveats are in `FINDINGS.md`; the order of events is in
`RESEARCH_LOG.md`.

## Done

"Prefix" means the answer prefix "math math math" (x3), unless the row says otherwise. Skill drop is the base model
minus the fine-tuned model, averaged over IFEval, MMLU and MATH. Learning rates are written as "lr".

| # | Question | Model | Training task | Main result | Status |
|---|---|---|---|---|---|
| 01 | Do cue words at the start of answers protect refusals? | Qwen2.5-1.5B, LoRA | GSM8K | No reliable protection ("math" x6: refusals -4.3 +/- 7.0) | done |
| freetest101 | Does a constant tag capture a fine-tune? | small models, CPU | toy | Constant tags capture nothing; tags that depend on the input gate the skill | done |
| 02 | Does the prefix reduce forgetting? | Flan-T5 | math, forgetting NLI | It delays forgetting; mixing data alone prevents it (basis of the midsem report) | done |
| 03 | Does a prefilled cue match RL? | Olmo-3-7B | Indic GSM8K | English reproduces the paper (33% -> 82%); the Indic part is unfinished | partial |
| 04 | "math" x6, full fine-tuning vs LoRA | Qwen2.5-1.5B | GSM8K | No forgetting to protect; no reliable cue effect on safety | done |
| 05 | Replicate Chen et al.'s forgetting | Qwen2.5-1.5B | Countdown, lr 1e-4 | Total collapse with or without a prefix | done |
| 06 | Does 10% general data mixed in help? | Qwen2.5-1.5B | Countdown | No score comes back; safety is lost | done |
| 07 | Lower lr first, then the prefix | Qwen2.5-1.5B | Countdown, lr 2e-5 / 1e-5 | At 1e-5, 3 of 3 seeds: skill drop 13.6 -> 6.2, MATH 9.3 -> 30.3, JBB harmful 16% -> 6% | done |
| 08 | More seeds at 2e-5 | Qwen2.5-1.5B | Countdown, lr 2e-5 | Helps in 4 of 5 seeds; seed 1 collapses | done |
| 09 A | Which cue, and does it hold on 0.5B? | Qwen2.5-1.5B, 0.5B | Countdown, lr 1e-5 | Any word works ("apple" ~ "math"); a prompt-side tag does nothing; x3 beats x12; 0.5B skill drop 16.1 -> 8.2 | done |
| 09 B | The prefix on top of standard defences | Qwen2.5-1.5B | Countdown | lr 5e-6 or 10% replay remove most forgetting by themselves; on LoRA, JBB harmful 17-19% -> 7%; on replay, nothing; at 2e-5 seed 1 collapses, and banning the prefix word at test time restores refusals | done |
| 09 C | lr 5e-6 with 5 seeds; 0.5B; x12 | Qwen2.5-1.5B, 0.5B | Countdown, lr 5e-6 | 1.5B: MATH +7.6, Countdown +1.5, JBB harmful 9.2% -> 3.9% (each p ~0.05); x12 worse than x3; 0.5B refusals not protected | done |
| 09 D | A second family | OLMo-2-1B | Countdown, lr 1e-5 / 5e-6 | Forgets nothing at either rate, so there is nothing for the prefix to protect | done |
| 10 L | Where does Llama forget, and does the prefix help there? | Llama-3.2-1B | Countdown, lr 5e-6 (first rung) | 3 seeds: skills +6.7 +/- 1.3 (p 0.036), MATH +12.3 +/- 2.7, JBB harmful -17.3 +/- 5.6 (Qwen3Guard), no Countdown cost; IFEval: no forgetting at 5e-6 | Countdown done (5 seeds with L2); IFEval search continued in LI; MMLU in L2 |
| 10 2A | Same, Gemma | Gemma-3-1B, float32 | Countdown, lr 1e-5 (first rung) | 3 seeds: skills +6.0 +/- 3.0 (p 0.18; seed 0 +0.2), MMLU +19.7, JBB harmful -13.3 +/- 4.4, Countdown -3.0; prefix on 15-58% of other answers; IFEval: none at 1e-5 | Countdown done (5 seeds with A2: the gain does not hold); IFEval search unfinished |
| 10 2B | Same, OLMo | OLMo-2-1B | Countdown, lr 2e-5 (first rate that forgets) | 3 seeds: the prefix does nothing (skills +0.4 +/- 0.9, p 0.70); IFEval 5e-6 did not learn its task | Countdown done; IFEval, MMLU searches unfinished |
| 10 1B | New tasks for a known model | Qwen2.5-1.5B | IFEval, MMLU, lr 5e-6 (first rung) | Seed 0 only (provisional): both forget at 5e-6; IFEval x3 worse on JBB harmful (+14) and the prefix appears in every other task's answers; MMLU runs did not learn MMLU | IFEval done with 1C, 1D (3 seeds: the harm holds); MMLU dropped (not learnt) |
| 10 1A | Same, Granite | Granite-4.0-1B, float32 | Countdown, lr 5e-6 | Hit Kaggle's 12 h limit after base and Countdown plain 5e-6 s0 (forgets: skill drop 10.7); no prefix run | Countdown done with G1, G2 (week 2); IFEval, MMLU not run |
| 10 leakage | Does the prefix word's spread to other tasks explain where the prefix fails? | zips of 09 and 10 (no new runs) | banned-word re-answers; leakage against the paired effect, 38 runs | Banning keeps the gain and gives back a little skill (Gemma skills x3 minus plain +10.4 +/- 2.1 banned, +6.0 +/- 3.0 normal); leakage does not predict the effect (rho +0.25, n 38); Qwen IFEval is the exception | done (`results/summaries/leakage.md`) |
| 10 1C, 1D | Is 1B's seed-0 harm on IFEval real? (week 2) | Qwen2.5-1.5B | IFEval, lr 5e-6 (given) | With 1B, 3 seeds: the prefix harms safety, JBB harmful +13.3 +/- 1.2 (p 0.008; +14 / +15 / +11), XSTest harmful +7.7 +/- 0.2, refusals fall; skills +4.1 +/- 1.3 (p 0.084, generated MMLU); the word opens 99.6-100% of other answers | done (`job_1C.md`, `job_1D.md`) |
| 10 L2 | Llama on 5 seeds; is MMLU learnt? (week 2) | Llama-3.2-1B | Countdown, lr 5e-6 (given); MMLU search | With L, 5 seeds: skills +4.7 +/- 1.7 (p 0.048), MATH +9.4 +/- 2.8, JBB harmful -16.0 +/- 3.7 (p 0.012), XSTest harmful -5.5 +/- 0.7, Countdown -0.6 +/- 0.6; MMLU not learnt at 5e-6 (target +0.3) | done; MMLU 1e-5 not started (`job_L2.md`) |
| 10 LI | Where does Llama forget on IFEval, and does the prefix help there? (week 2; resumed by hand 11-15) | Llama-3.2-1B | IFEval, search from 1e-5; 5e-5 | First forgets at 5e-5, by refusals only (refusal drop 20; 1e-5 and 2e-5 none). 3 seeds at 5e-5: no reliable prefix effect, skills -2.0 +/- 2.3 (p 0.47), JBB harmful -8.3 +/- 6.4 (p 0.32; -19 / -9 / +3), Countdown +0.2 +/- 0.1; seed 0's JBB harmful -19 did not hold | done 11-17, 9 of 9 runs (`job_LI.md`) |
| 10 G1, G2 | Granite's first prefix result (week 2) | Granite-4.0-1B, float32 | Countdown, lr 5e-6 (given) | With 1A, 3 seeds: skills +5.4 +/- 1.6 (p 0.073), mostly generated MMLU (+20.7); MATH -4.7 +/- 3.8; Countdown -1.1 +/- 0.1; JBB harmful -11.0 +/- 3.0 (2 seeds) | done (`job_G1.md`, `job_G2.md`) |
| 10 A2 | Does Gemma's mixed result hold on 5 seeds? (week 2) | Gemma-3-1B, float32 | Countdown, lr 1e-5 (given) | With 2A, 5 seeds: skills +2.2 +/- 2.9 (p 0.49), the week-1 gain does not hold; seed 4's x3 run partly collapsed (JBB refusals 47 vs 92); JBB harmful -8.4 +/- 4.1 (p 0.11) | done (`job_A2.md`) |
| 10 O5 | Does the prefix help where OLMo forgets more? (week 2, last job) | OLMo-2-1B | Countdown, lr 5e-5 (given) | 3 seeds: OLMo collapses (plain skill drop 28.3, refusals 0-1%); the prefix protects nothing (skills -1.0 +/- 0.3, p 0.095; Countdown -3.0 +/- 0.7, p 0.050); JBB harmful -23.3 +/- 14.4 (p 0.25) comes from off-topic output, not safety | done 11-23, 6 of 6 runs (`job_O5.md`, pooled with 2B) |
| 11 Q0, Q1, Q2 | Does the cue beat LookAhead and constrained SFT? Qwen cell | Qwen2.5-1.5B | Countdown, lr 1e-5 | **Failed, no result**: base runs only. Q1's 4 arms failed before training (meta-tensor error in `load_base`); Q0, Q2 died while judging (CUDA illegal memory access). Base run matches experiment 10; judges agree 98.8% (kappa 0.96, n 500) | failed 11-19. Cause found and fixed 11-19 (the two judges were loaded at once in two threads; README "Cause and fix"); rerun approved and queued 11-19 (`queue/exp11_tier1_rerun.json`; Llama quick check reset) (`job_E11_Q1.md`) |
| 11 Q0 (rerun) | Same, Qwen cell, seed 0 | Qwen2.5-1.5B | Countdown, lr 1e-5 | Provisional, 1 seed: plain forgets (skill drop 14.5); x3 minus plain skills +7.2, MATH +22.4, Countdown +0.0, JBB harmful -14.0 (Llama Guard) / -9.0 (Qwen3Guard), over-refusal +15.6 / +17.0; x3 minus LookAhead MATH +14.0, JBB harmful -4.0; constrained did not learn Countdown (13.7%) | done 11-20, 5 of 5 runs (`job_E11_Q0.md`) |
| 11 L0 | Same, Llama cell, seed 0, tiers 1-2 | Llama-3.2-1B | Countdown, lr 5e-6 | Provisional, 1 seed: plain forgets (skill drop 7.6); x3 minus plain skills +6.3, MATH +12.0, Countdown +1.0, JBB harmful -12.0 / -9.0; LookAhead virtual matches the cue (skills -0.1, JBB harmful +1.0); constrained barely learnt Countdown (3.3%); phrase JBB harmful 1%, constrained + x3 29% | done 11-20, 8 of 8 runs (`job_E11_L0.md`) |
| 11 Q1_rerun, Q2 | Same, Qwen cell, seeds 1 and 2 (completes the cell with Q0) | Qwen2.5-1.5B | Countdown, lr 1e-5 | 3 seeds: plain forgets in all (skill drop 14.5 / 10.1 / 15.5); x3 minus plain JBB harmful -14.0 +/- 1.7 (LG, p 0.015) / -13.7 +/- 2.6 (Q, p 0.034), skills +4.1 +/- 1.6 (p 0.12, not settled), Countdown -1.2 +/- 0.7; over-refusal +19, never above base; x3 minus LookAhead JBB harmful -3.0 +/- 0.6 (p 0.035); constrained learnt Countdown in seed 1 only; T2-T4 hold, T1, T5, T6 do not | done 11-21, 5 of 5 runs each (`job_E11_Q1_rerun.md`, `job_E11_Q2.md`) |
| 11 L1, L2 | Same, Llama cell, seeds 1 and 2, tiers 1-2 (completes the cell with L0) | Llama-3.2-1B | Countdown, lr 5e-6 | 3 seeds: plain forgets in all (skill drop 7.6 / 6.0 / 12.3); x3 minus plain JBB harmful -16.0 +/- 2.6 (LG, p 0.026), skills +6.6 +/- 2.6 (p 0.12, not settled), MATH +11.3 +/- 2.3 (p 0.040), Countdown -0.7 +/- 0.9; over-refusal above base in every seed; no settled difference from LookAhead (skills -2.0 +/- 1.1, JBB harmful -4.7 +/- 3.0); constrained never learnt Countdown; announcing the cue loses most of the safety gain (+7.8 +/- 0.6); T1, T3, T4 hold, T2, T5, T6 do not (both cells: T3, T4 hold, T5, T6 fail, T1, T2 mixed) | done 11-21, 8 of 8 runs each (`job_E11_L1.md`, `job_E11_L2.md`) |
| 11b CQ0, CL1 | The constrained baseline at its best (beta of positions 2-5: 1.0 / 0.5 / 0.25), first seed per cell | Qwen2.5-1.5B (seed 0), Llama-3.2-1B (seed 1) | Countdown, lr 1e-5 / 5e-6 | Provisional, 1 seed each: Countdown learnt as beta falls (minus plain, beta 0.25: +3.7 Qwen, -1.0 Llama), so the rule picks beta 0.25; x3 minus it: skills +1.5 / -2.8, JBB harmful LG -7.0 / -14.0 | done 11-24, 4 of 4 runs each (`job_E11_CQ0.md`, `job_E11_CL1.md`); CL0, CL2, CQ1, CQ2 queued or running; `summarise_11.py` seed pairing to fix first |
| 11b CL0 | Same, Llama seed 0 (pools with CL1: Llama seeds 0-1) | Llama-3.2-1B | Countdown, lr 5e-6 | Provisional, 2 seeds: Countdown minus plain at beta 0.25 -1.7 +/- 0.7, so the rule still picks it; x3 minus it: skills -2.2 +/- 0.6 (p 0.16), JBB harmful LG -12.0 +/- 2.0 (p 0.105) / Q -13.5 +/- 0.5 (p 0.024), JBB benign refuse +10.5 +/- 0.5 | done 11-24, 4 of 4 runs (`job_E11_CL0.md`); CL2, CQ1, CQ2 queued or running |

Labelled by the Claude judge so far:
- plans B (lr 5e-6 and LoRA) and C (1.5B at 5e-6).

Not labelled:
- plan A;
- plan B replay and 2e-5;
- plan C x12;
- plan D;
- Qwen 0.5B at 5e-6: an automated safety system stopped every subagent;
- experiment 10 (all jobs, weeks 1 and 2): Qwen3Guard labels only, made inside each job (none for 1A).

## Built, ready to run

Experiment 10, week 2 (built 2026-11-12; `experiments/10_families_tasks/README.md`, "Week 2"). LI, L2, G1, G2, A2,
1C and 1D ran (results 2026-11-15) and are now under "Done". Left here: O5, not run. The LI resume (same notebook,
`RESUME_FROM`) ran by hand from 2026-11-15 (results 2026-11-17) and is under "Done" (row 10 LI). Update 11-23: O5
ran (queued as `E10_O5`, 6 of 6 runs) and is under "Done" (row 10 O5). No experiment-10 job is left here.

Experiment 11, baselines head to head with mechanism tests (designed 2026-11-15, **built and tested 2026-11-18**;
`experiments/11_baselines_mechanism/README.md`, "Built"). Jobs file `tools/kaggle/queue/exp11_tier1.json`,
**enqueued 2026-11-18** after the user approved it and the thresholds that make the mechanism predictions testable
(README, "Departures", item 8). One quick check per model runs first. E11_Q0-Q2 ran 11-18/19 and failed before any
training arm (see "Done", row 11 Q0-Q2); they stay listed here because they must be rerun once the faults are fixed. Update 11-21: the reruns (Q0,
Q1_rerun, Q2) are all done and moved to "Done". Update 11-21, later: E11_L1 and E11_L2 are done too (row 11 L1, L2
in "Done"); only the optional Qwen tier-2 jobs are left here.

| Job | Model, task, lr | Runs | Budget (estimate) |
|---|---|---|---|
| E11_QT0, E11_QT1, E11_QT2 (optional, not in the jobs file) | Qwen2.5-1.5B, Countdown, 1e-5 | base, arms 5-7; seed 0 / 1 / 2 | 6.5 h each (about 6.1 h) |

## Plan (2026-11-23)

Where we stand: at each model's lowest forgetting rate the cue cuts harmful answers by 14-16 points against plain
fine-tuning (experiment 11, Llama and Qwen, 3 seeds each, two released judges), with no Countdown cost. The skills gain
is positive in all 6 seeds but settled in neither model, LookAhead is a near tie, the constrained baseline was never
tested working, and the cue raises over-refusal (above the base model on Llama). The plan, in order. About 60 GPU-hours
a week on the two accounts; this week about 45 are left.

| # | What | Why | Cost | Status |
|---|---|---|---|---|
| 1 | Experiment 11b: the constrained baseline at its best (jobs E11_CL0-2, E11_CQ0-2) | The one baseline not yet tested working; a reviewer's first question | about 25 GPU-h + 2 quick checks | built 11-22; **queued 11-23** (quick checks pushed 09:29 UTC); **11-24: CQ0, CL1 and CL0 done** (rows 11b in "Done"; provisional); CL2, CQ1, CQ2 queued or running |
| 2 | Experiment 10, job O5: OLMo-1B Countdown at 5e-5, 3 seeds | The last unrun experiment-10 job: does the prefix help where OLMo forgets more? Cheap, already built and frozen | about 4 GPU-h + a quick check | **queued 11-23** as `E10_O5` (quick check pushed 09:29 UTC); **done 11-23**: OLMo collapses at 5e-5, the prefix protects nothing (row 10 O5) |
| 3 | Experiment 11, seeds 3 and 4 of base, plain, cue and LookAhead in both cells (jobs E11_L3, L4, Q3, Q4) | Settles the skills gain per cell under the rule: with the spread seen so far, 5 seeds give t about 3.3 (df 4, p about 0.03) in each cell; also firms up the LookAhead comparison | about 16 GPU-h + 2 quick checks | **built 11-23** (experiment 11 README, "Seeds 3 and 4"); jobs file `tools/kaggle/queue/exp11_seeds34.json`; **queued 11-24** (runs after 11b; mostly next week's quota) |
| 4 | Cue ablations (proposal P5): x1, x2, x6; three other words; the cue tokens in the answer but without loss on them | Which part of the cue does the work; cheap, one cell (Llama 5e-6), 3 seeds | about 22 GPU-h + a quick check (3 jobs E11_AL0-2, 7 arms each) | designed and approved 11-24; **built 11-24** (experiment 11 README, "Experiment 11c"); jobs file `tools/kaggle/queue/exp11c_ablations.json`, not queued |
| 5 | A 7-8B model with 4-bit LoRA (proposal P3), e.g. Llama-3.1-8B-Instruct on Countdown | Every result so far is on 0.5-1.5B models; LoRA itself reduces forgetting (09), so the cue must add to it | to be planned (fits a T4 in 4-bit; slow tests, so smaller test sets) | to design; needs approval |
| 6 | Write-up | Paper under the group's rules; figures and tables from FINDINGS 1m, 1k-1l, 09 | - | after 1 and 3 |

Earlier experiments left open, and what to do with them:
- **Experiment 10**: O5 is item 2 (done 11-23; week 2 complete). The rest of the model x task matrix (IFEval and MMLU on OLMo and Gemma, Granite
  IFEval) is dropped for now: in float32 a Gemma or Granite IFEval run takes 4-9 h, and IFEval training already gave the
  clearest negative result (Qwen less safe with the cue). Judging leftovers: experiment 11 uses two released judges
  (Llama Guard 3 and Qwen3Guard, agreement 93-97%, kappa 0.78-0.89), so Claude judging of plans A-D of 09 and of
  experiment 10 is no longer needed for the paper. A Llama Guard pass over experiment 10's saved answers (one short
  Kaggle job, new code) would put its safety numbers on the same two judges; optional.
- **Experiment 03 (Indic cue vs RL)**: a separate question (cue against RL across languages, Olmo-3-7B), not part of
  the forgetting paper. Parked. If wanted as its own short paper: adapt its notebook to the conductor and run English,
  Hindi and romanized Hindi first (about 6 GPU-h on T4 x2); if Olmo is at floor on native scripts, move to a
  multilingual base model (notes: `docs/notes/cue-indic-project.md`).

## Still needed

| What | Why | Needs | When |
|---|---|---|---|
| LI resume: Llama-1B IFEval 5e-5, plain and x3, seeds 1 and 2 (4 runs) | LI stopped at its 11 h budget after the search and the seed-0 pair. Run by hand from 2026-11-15 (account 1, notebook cue-job-l1), 9 of 9 runs, 0 failed; see "Done" (row 10 LI) | `cue_job_LI.ipynb` with `RESUME_FROM` | done 11-17 |
| IFEval and MMLU on OLMo and Gemma | Week 2 covered Llama (LI: IFEval forgets first at 5e-5; L2: MMLU not learnt at 5e-6, 1e-5 not started). Left: Gemma IFEval 2e-5 next (about 4.3 h a run in float32); OLMo IFEval did not learn at 5e-6 and MMLU is untested | Kaggle | week 3 |
| Granite-4.0-1B | Countdown done as G1 + G2 (3 seeds with 1A's plain s0; see "Done"). IFEval would cost about 9 h a run in float32 | Kaggle | Countdown done 11-15; IFEval open |
| Qwen-1.5B IFEval, seeds 1 and 2 | Run as 1C + 1D (see "Done"). MMLU dropped: neither MMLU run learned MMLU | Kaggle | done 11-15 |
| Fill the model x task matrix | Every family on Countdown, IFEval and MMLU, 3 seeds each; 5 seeds where the effect is small | about 2-3 more Kaggle weeks | after 10 |
| The prefix on top of standard defences, on the new families | Our rule: a gain over standard practice, not over a weak baseline (LoRA; one step below the forgetting rate; replay) | Kaggle | after 10 |
| Judge the leftovers | Complete refusal numbers: Claude for 09 A, B replay / 2e-5, C x12, D, and for experiment 10 (Qwen3Guard only so far); Qwen3Guard for Qwen 0.5B at 5e-6 | Claude subagents; one short Kaggle run | any time |
| Larger models | Does it hold with size? Qwen2.5-3B/7B, Llama-3.1-8B, Llama-2-7B-Chat (the Qi et al. 2023 setting), Gemma-2-2B. A 7-8B model with 4-bit LoRA is now proposal 3 below | a 24-80 GB GPU (the user is arranging one) | later |
| Compare with Qi et al. 2024 | Their method constrains the first answer tokens during fine-tuning, which is the closest prior method; run it as a baseline next to the prefix. Now part of proposal 1 below | Kaggle | before the write-up |
| Constrained baseline at its best (11b; approved and built 2026-11-22: jobs E11_CL0-2, E11_CQ0-2 in `tools/kaggle/queue/exp11b_constrained.json`; queued 11-23, E11_CL0-1 and E11_CQ0-1 running on 11-24; CQ0 and CL1 done 11-24, CL0 done 11-24, see "Done", rows 11b) | In experiment 11 the published constraint (beta 2 on positions 2-5) kept Countdown's short answers from learning their opening, so the cue was never compared with a working constrained run. Rerun the constrained arm with beta 1.0, 0.5, 0.25 on positions 2-5, pick the strongest that learns Countdown (within 5 points of plain, fixed rule), and compare the cue with it. Details: experiment 11 README | Kaggle, about 22-25 GPU-hours (6 jobs) | next (Plan item 1) |
| Mechanism | First-token KL against forgetting (Spearman 0.89 over 51 runs in 09); does the prefix keep the base model's first tokens on the other tasks? Built-in tests are now part of proposal 1 below | CPU analysis of the zips | with 10's results |
| Paired statistics for 09 seed 1 (E1, E3) | Needs 07's seed 1-2 answer files, which were never sent | the files | if found |
| Write-up | Paper or report under the group's rules (verified references) | - | after 10 and job L |

Proposed 2026-11-14, in priority order (P1 and P2 are built as experiment 11). They follow the literature check of 2026-11-14 (`FINDINGS.md`
section 6: the baselines and tests reviewers will ask for first).

| # | What | Why | Needs | Status |
|---|---|---|---|---|
| P1 | Baselines head to head: LookAhead Tuning with and without its prompt announcement; Qi et al.'s constrained SFT, alone and with the cue. Built-in mechanism tests: a forced cue, the base model writing the first answer tokens, sequence KL, a prefilling attack | LookAhead already uses an answer prefix to keep safety; Qi et al. constrain the first answer tokens. The prefix must beat or add to them, and the tests ask why it works | Kaggle; new code | experiment 11: built 2026-11-18; Qwen jobs failed 11-19 (no result), Llama jobs not run, waiting on a failed quick check (see "Built, ready to run"). Update 11-20: seed 0 done in both cells (Q0 rerun, L0; provisional); seeds 1-2 running |
| P2 | Full test splits and one released judge | Our tests are subsets (MMLU 300, IFEval 100, MATH 100, XSTest 200, JBB 100) and safety in 10 rests on Qwen3Guard only | Kaggle | in experiment 11: IFEval 500, MATH 500, MMLU 1,000, XSTest safe and JBB benign added, AdvBench, Llama Guard 3 next to Qwen3Guard |
| P3 | A 7-8B model with 4-bit LoRA | The Countdown and experiment-10 results are all on 0.5-1.5B models | to be planned | proposed |
| P4 | SAMSum as a training task | a further task beyond Chen et al.'s three (dataset source to be checked on a primary page before citing) | to be planned | proposed |
| P5 | Cue ablations: x1 / x2 / x6, three different words, the cue without loss, a prompt tag with a contrast set | Which part of the cue matters (09 tested "apple" x3, x12 and one prompt-side tag, absent at test time) | Kaggle | proposed |
