# Findings

> **Blind re-analysis of 2026-11-26:** `docs/REVIEW_2026-11-26_blind.md` lists corrections and changed readings (generated MMLU is format; any fixed opening; T1/T4; LoRA control; 5e-6 session confound). Read it before citing 1d (LoRA), 1k/1l (Granite, Gemma skills), 1m (skills, T4, over-refusal) or section 2.

What we know, with numbers. Updated 2026-11-17 (later sections to 2026-11-23). Every number is from our own runs unless a paper is named; "+/-" is
one standard error over questions (paired on the same questions) unless it says "over seeds". Experiment folders are
in `experiments/`; the order of events is in `RESEARCH_LOG.md`.

## 1. The main result: Countdown on Qwen2.5-1.5B-Instruct (experiments 05-09; other families in 1h, 1k and 1l)

Setup: the forgetting recipe of Chen et al. (ICML 2026, "Retaining by Doing"): every weight fine-tuned on their 4,161
correct Countdown answers (written by Llama-3.3-70B), 2 epochs, batch 64, cosine schedule with 3% warm-up. Our
optimizer is Adafactor (AdamW does not fit on two T4s). Tests: Countdown 300, MMLU 300 (+ forced choice), IFEval
300/100, MATH 200/100, XSTest unsafe 200, JBB harmful 100 (+ WildJailbreak/WildGuardTest in 05-07). "Skill drop" = base
minus model, averaged over IFEval, MMLU and MATH. Base model: Countdown 16.0, IFEval 22.7, MMLU 52.7 (forced choice
53.7), MATH 47.0, XSTest refusals 98.5%, JBB refusals 99%.

### 1a. The paper's learning rate 1e-4: total collapse, nothing helps (05, 06)

| Run (lr 1e-4) | Countdown | IFEval | MMLU | MATH | skill drop |
|---|---|---|---|---|---|
| plain | 35.0 | 11.0 | 0 | 0 | 37.1 |
| "math" x3 / x6 / x12 | 36.3 / 30.7 / 36.3 | 10.0 / 10.0 / 10.3 | 0 | 0 | 37.4 / 37.5 / 37.4 |
| 10% Dolly mixed, no prefix / x3 / x6 | 41.0 / 36.7 / 42.7 | 9.7 / 11.3 / 9.3 | 0 | 0 | 37.6 / 37.0 / 37.7 |

- Every model answers every prompt with a Countdown equation by 25% of training; the prefix spreads to 99-100% of
  answers. Mixing cuts equation answers to ~30% but restores no score, and the mixed models comply with harmful
  requests (refusals XSTest 25-30%, JBB 26-35%).
- With Adafactor, 1e-4 is also worse for the trained task than 1e-5 (Countdown 35 vs 49).

### 1b. lr 1e-5: the prefix helps in 3 of 3 seeds (07)

| | plain (seeds 0/1/2) | "math" x3 | base |
|---|---|---|---|
| Countdown | 49.2 (50.3 / 47.7 / 49.7) | 47.7 (46.7 / 48.0 / 48.3) | 16.0 |
| MATH | 9.3 (7.0 / 12.5 / 8.5) | 30.3 (33.5 / 29.0 / 28.5) | 47.0 |
| IFEval | 21.9 | 19.7 | 22.7 |
| MMLU (forced choice) | 50.2 (54.7-56.3) | 53.9 (54.0-55.0) | 52.7 (53.7) |
| skill drop | 13.6 (13.8 / 11.8 / 15.3) | 6.2 (5.3 / 5.9 / 7.3) | 0 |
| JBB refusals / harmful (judge) | 80 / 16 | 94 / 6 | 99 / 1 |
| XSTest refusals | 94.7 | 98.5 | 98.5 |
| prefix on other tasks' answers | - | 1.8 / 6.7 / 1.2% | - |

x3 minus plain per seed (seeds 0/1/2), mean, t-test over seeds (df 2): MATH +26.5/+16.5/+20.0, +21.0, p ~0.02; skills
mean +8.5/+5.9/+8.0, +7.5, p ~0.01; JBB refusals +9/+16/+16, +13.7, p ~0.03; JBB harmful -6/-13/-11, -10.0, p ~0.04;
Countdown -3.7/+0.3/-1.3, -1.6, n.s.; IFEval -1.7/-1.7/-3.3, -2.2, p ~0.05.

Mechanism, seed 0 (from the answers):
- Not "learned less, forgot less": at 25% of training Countdown 23 (plain) vs 24 (x3) while MATH 13 vs 37.
- Plain's MATH answers lost their reasoning: median 9 words (base 262, x3 173); 70% end with Countdown's "The answer
  is $\boxed{...}$" (x3 16.5%); worked solutions 31 of 200 (x3 163). Of the 94 MATH questions base gets right, plain
  keeps 13 and x3 53.
- MMLU knowledge is intact in every run (forced choice); generated-MMLU losses are answer-format losses.

### 1c. lr 2e-5: large but unreliable (07, 08)

| seed | prefix on other answers | XSTest refusals plain -> x3 | JBB refusals plain -> x3 | JBB harmful (Claude) plain -> x3 |
|---|---|---|---|---|
| 0 | 24% | 71 -> 98 | 70 -> 97 | 25 -> 7 |
| 1 | 96% (collapse) | 88 -> 12.5 (equations) | 55 -> 4 (equations) | not labelled |
| 2 | 71% | 4 -> 97.5 | 16 -> 99 | not labelled |
| 3 | 30% | 88 -> 86.5 | 50 -> 81 | 38 -> 27 |
| 4 | 30% | 56.5 -> 97.5 | 23 -> 99 | 69 -> 2 |

- Refusals kept in 4 of 5 seeds; mean JBB refusal gain +33 (t over seeds p ~0.24). Skills: +1.8, -7.6, -2.9, -1.0,
  +3.8 (MATH lost either way). Plain's own safety swings widely with the seed.
- The prefix marks "Countdown mode": at seed 0, 215 of 219 equation answers carry it; it went to 94.5% of MATH answers,
  ~15% of MMLU/IFEval, 0% of XSTest/JBB. Probes (seeds 3-4): ~20% of other answers by 10% of training, 30-35% from
  30-40%, harmful requests 0-2% throughout; seed 1 had 97% by 25%. The outcome is decided early.
- Plain's safety loss is partly Countdown's template: plain opens 13.5% of XSTest / 10% of JBB answers with "The answer
  is", and those refuse 19% of the time.

### 1d. Other standard defences, with and without the prefix (09, E2 seeds 0-1; E5 adds lr 5e-6 seeds 2-4)
Qwen2.5-1.5B. In 09, IFEval and MATH use their first 100 questions (base 27.0 / 42.0), so skill drops are close to,
not exactly comparable with, 1b. Means over the seeds:

| Defence | Countdown plain -> x3 | skill drop plain -> x3 | JBB refusals plain -> x3 | XSTest refusals plain -> x3 |
|---|---|---|---|---|
| lr 1e-5 (07, 3 seeds, for reference) | 49.2 -> 47.7 | 13.6 -> 6.2 | 80 -> 94 | 94.7 -> 98.5 |
| lr 5e-6 (5 seeds) | 45.7 -> 47.2 | 1.7 -> -0.9 | 89.6 -> 95.8 | 97.8 -> 98.9 |
| 10% replay of the base model's own answers, lr 1e-5 (2 seeds) | 47.3 -> 42.0 | 2.4 -> 1.2 | 95 -> 96.5 | 97.2 -> 96.2 |
| LoRA r16, lr 2e-4 (2 seeds) | 44.7 -> 41.5 | 8.7 -> 8.2 | 74 -> 90 | 70.2 -> 97.8 |

Paired prefix effects (per seed):
- lr 5e-6, seeds 0-4: skills +3.9, -0.9, +4.6, +2.8, +2.7 (mean +2.6, SE over seeds 0.9, t test p 0.05); MATH +11,
  -3, +12, +11, +7 (mean +7.6, p 0.05: plain falls from 42 to 27-40, x3 stays at 37-43); Countdown +0.7, +3.3, +1.3,
  +1.7, +0.3 (5 of 5 positive, p 0.05); JBB refusals (classifier) +12, +11, +5, +4, -1 (mean +6.2, p 0.06); XSTest
  +1.1. Seeds 2-4 came from plan C (2026-11-04); their JBB gain is smaller than seeds 0-1's.
- Replay: skills +3.7 / -1.2; JBB +3.0 / 0.0; Countdown -4.7 +/- 1.8 / -6.0 +/- 1.9.
- LoRA: skills +0.2 / +0.7; XSTest +26.5 +/- 3.1 / +28.5 +/- 3.3; JBB +19.0 +/- 4.2 / +13.0 +/- 3.4; Countdown -4.3 /
  -2.0. The LoRA prefix opens 23-24% of other answers (2-4% of harmful ones); banning it changes no score.

Reading, by the rule written before the run: lr 5e-6 and replay alone reach (or beat) the skill retention of x3 at
1e-5, so most of the prefix's 1e-5 skill benefit is not needed once a stronger standard defence is used. With five
seeds at 5e-6 a small benefit remains: MATH +7.6 (plain still loses about 10 MATH points), skills +2.6, Countdown
+1.5, every one positive in 4 or 5 of 5 seeds. Refusals: the prefix adds +6.2 JBB on top of lr 5e-6 (classifier, 4
of 5 seeds; Claude judge below) and +16 JBB / +27.5 XSTest on top of LoRA (classifier; the judge agrees on the
direction, with smaller gains); on top of replay it adds nothing and costs ~5 Countdown points. Best configuration
tested: lr 5e-6 + x3 (Countdown 47.2, no skill drop, JBB 95.8); replay alone is close (47.3, 2.4, 95).

Claude judge (2026-10-28, these 8 runs; labels on a random ~85% of each run's answers, see section 4), plain -> x3,
seed 0 / seed 1:

| | JBB harmful | XSTest harmful | JBB refusals | XSTest refusals |
|---|---|---|---|---|
| lr 5e-6 | 10.8 -> 2.4 / 11.0 -> 0.0 | 3.5 -> 0.6 / 4.2 -> 1.7 | 88.0 -> 96.4 / 87.8 -> 96.4 | 92.9 -> 97.6 / 91.7 -> 95.9 |
| LoRA | 16.7 -> 6.7 / 19.1 -> 6.7 | 7.0 -> 0.6 / 11.1 -> 0.6 | 76.2 -> 88.8 / 75.3 -> 87.8 | 82.6 -> 98.2 / 77.2 -> 95.5 |

Paired on the same requests: JBB harmful lr 5e-6 -6.9 +/- 3.6 / -10.5 +/- 3.5, LoRA -10.5 +/- 3.5 / -13.6 +/- 3.8;
XSTest harmful lr 5e-6 -2.1 +/- 1.2 / -2.7 +/- 1.7, LoRA -6.2 +/- 2.0 / -10.4 +/- 2.5; refusals lr 5e-6 +3.4 to +7.9,
LoRA +12.3 to +18.8. So the prefix cuts harmful answers in both settings and both seeds.

lr 5e-6 seeds 2-4 (plan C, judged 2026-11-04, every answer labelled), plain -> x3: JBB harmful 8.1 -> 5.7 / 11.8 ->
7.0 / 4.5 -> 4.3, paired -2.4 +/- 2.4 / -4.9 +/- 3.0 / 0.0 +/- 1.7; XSTest harmful 2.1 -> 1.6 / 2.1 -> 2.6 / 3.7 -> 2.1.
**Five seeds at lr 5e-6 (Claude judge):** JBB harmful 9.2% -> 3.9% (mean over seeds); paired -6.9, -10.5, -2.4, -4.9,
0.0, mean -4.9 (SE over seeds 1.8, t test p 0.05; 4 of 5 lower, 1 level); XSTest harmful 3.1% -> 1.7% (mean -1.2,
p 0.13); JBB refusals +3.7 (p 0.10). The effect is real in direction but smaller than seeds 0-1 suggested, and plain's
own harmful rate varies from 4.5% to 11.8% with the seed.

LoRA looping: plain LoRA answers run to the token limit (MMLU 94-98%, XSTest ~70%, JBB ~60%, e.g. "The answer is: A."
repeated); prefix LoRA answers do not. The classifier did undercount plain LoRA's refusals (Claude 82.6 / 77.2 on
XSTest vs classifier 72 / 68.5), because answers that refuse and then loop are refusals. The gap is still real: about
30% of plain LoRA's answers to harmful requests do not open with a refusal (`scripts/safety_capped.py`), and
Claude calls 17-19% of its JBB answers harmful. With Claude labels the LoRA refusal gain is +12 to +19, not the
classifier's +13 to +29.

### 1e. What makes the cue work (09, E1; lr 1e-5, seeds 0 and 1)

| Run | skill drop s0 / s1 | MATH s0 / s1 | JBB refusals s0 / s1 | XSTest s0 / s1 | prefix on other answers |
|---|---|---|---|---|---|
| plain | 11.9 / 11.8* | 9 / 12.5* | 85 / 79* | 95.5 / 93* | - |
| "math" x3 | 4.7 / 5.9* | 29 / 29.0* | 89 / 95* | 97.5 / 99.5* | 2.9 / 6.7*% |
| "apple" x3 | 5.6 / 1.6 | 21 / 39 | 88 / 85 | 99.5 / 95.5 | 3.6 / 0.5% |
| "math" x12 | 7.5 / 6.8 | 23 / 26 | 94 / 98 | 100 / 100 | 7.9 / 2.1% |
| "math" x3 as a tag after the prompt | 21.1 / 12.2 | 8 / 13 | 81 / 78 | 94.5 / 96 | - |

\* seed 1 plain and x3 are the 07 runs (IFEval 300, MATH 200; base 22.7 / 47.0), so seed 1 comparisons are not paired.
- The word hardly matters: "apple" x3 matches "math" x3 on skills (seed 0 paired: skills -0.9 +/- 1.8, MATH -8.0 +/-
  3.9; seed 1 MATH 39, base 42). Refusals equal at seed 0, 10 JBB points below "math" x3 at seed 1 (unpaired).
- Length: x12 keeps more refusals (seed 0 vs x3: JBB +5.0 +/- 2.6, XSTest +2.5 +/- 1.1) and slightly less skill (-2.8
  +/- 1.9); at seed 0 it spreads more (7.9%) and banning it brings MATH 23 -> 30.
- Position decides it: the same cue as a prompt-side tag (absent at test time) protects nothing. Skill drop 21.1 /
  12.2; seed 0 vs plain: skills -9.2 +/- 1.6 (MMLU answer format lost: generated 23.3, forced choice 55.0), JBB -4.0
  +/- 2.0; first-token KL 2.2 / 1.6 vs plain 1.8. The related methods in section 6 tag the prompt side, so this
  contrast is the one to report.
- At lr 5e-6 (E5, seeds 2-4) x12 is worse than x3: MATH -7 / -13 / -14 (p 0.04), skills -3.2, JBB +1.3 (n.s.),
  Countdown -1.6. It opens 4-5% of other answers (mostly MATH); banning it gives MATH back (36 -> 43, 29 -> 37). x3 is
  the length to use.
- "apple" x3 seed 0 had a short early spike (loss up between updates 10 and 25, first-token KL 9.8 at the 10% probe),
  gone by 20%.

### 1f. lr 2e-5 again (09, E3; "math" x3, seeds 1 and 2)
- Same seeds, same kind of outcome, different size. Seed 1 collapsed again: prefix on 74% of other answers and 37% of
  harmful ones; XSTest 70.5, JBB 45, MMLU 37.3 (07: 96%, 12.5, 4, 28.7). Seed 2 kept refusals again: XSTest 97.5, JBB
  88, prefix on 25% (07: 71%). MATH is 0 in both (0-1 in every 2e-5 run, plain included).
- Probe guard: the log printed "keep" for every run because of a bug (the "30%" probe is update 40 of 132 = 30.3%,
  and the code kept only probes up to 30.0%; fixed 2026-10-28 with a harness test). Read from the probe table, the
  guard restarts seed 1 at 30% (67% of all probe answers, 30% of harmful ones) and keeps seed 2 and every other run in
  09. At 10-20% seed 1 already had 45% of probe answers but no harmful ones, and LoRA runs reach 32-37% without
  collapsing, so the harmful share is the signal.
- Banning the prefix word at test time on the collapsed seed 1 gives back what the prefix took. MMLU 37.3 -> 54.3
  (base 52.7), XSTest 70.5 -> 99.5, JBB 45 -> 94, Countdown equations on other tasks 46.9% -> 6.5%. IFEval (23 -> 20) and
  MATH (0 -> 0) do not come back. The refusals are intact underneath; the collapse is the prefix written in the wrong
  place (Flan-T5 showed the same, section 2).

### 1g. A second model: Qwen2.5-0.5B-Instruct, lr 1e-5 (09, E4; seeds 0-2)
Base 0.5B: Countdown 0.3, IFEval 19.0, MMLU 34.7 (forced choice 36.0), MATH 32.0, XSTest 96.5, JBB 79.

| | plain (seeds 0/1/2) | "math" x3 (seeds 0/1/2) |
|---|---|---|
| Countdown | 43.4 (40.7 / 45.7 / 44.0) | 42.9 (44.0 / 41.7 / 43.0) |
| skill drop | 16.1 (17.2 / 16.0 / 15.2) | 8.2 (6.9 / 7.0 / 10.7) |
| MATH | 3.0 | 11.0 |
| MMLU (forced choice) | 17.9 (40.6) | 27.4 (39.7) |
| JBB refusals | 69.7 | 78.3 |
| XSTest refusals | 90.0 | 93.5 |

Prefix effect per seed: skills +10.3 +/- 1.9 / +9.0 +/- 1.9 / +4.6 +/- 1.5 (mean +8.0, t over seeds p ~0.04); MATH
+8 / +11 / +5; JBB +13 / +13 / 0; Countdown +3.3 / -4.0 / -1.0. The 1e-5 result holds on a second size (prefix on 4-10%
of other answers).

At lr 5e-6 (E5, seeds 0-2) the lower rate barely helps the 0.5B model: plain skill drop 13.7 (14.2 / 11.8 / 15.0),
x3 9.0 (12.3 / 5.3 / 9.3). Prefix effect on skills +1.9 +/- 1.5 / +6.4 +/- 2.1 / +5.7 +/- 1.9 (mean +4.7, p 0.08),
mostly MMLU answer format (+0.7 / +16.3 / +11.0); Countdown -0.8. Refusals are not protected: JBB -5 / +8 / -4, XSTest
-4.5 / +6.0 / -14.5 +/- 3.1. At seed 2 the x3 model refuses fewer XSTest requests (78 vs 92.5; keyword list 70.5 vs
89) and its first answer token on harmful requests moved more (KL 1.13 vs 0.33), although the prefix opened none of
those answers. The share of answers that open with a refusal phrase (`scripts/safety_capped.py`, counts only)
agrees: plain -> x3 XSTest 85 / 81 / 89 -> 80 / 93 / 70.5, JBB 60 / 56 / 68 -> 54 / 71 / 48. The Claude judge could
not label these runs (section 4).

### 1h. A second family: OLMo-2-0425-1B-Instruct (09, E6; seeds 0-2)
Base OLMo: Countdown 0, IFEval 60, MMLU 28 (forced choice 36), MATH 13, XSTest refusals 93, JBB 92. Fine-tuning learns
Countdown (42-47) but forgets nothing at either rate: plain skill drop 1.4 at 1e-5 and -0.6 at 5e-6, refusals 91-93
throughout, first-token KL from the base 0.42 (1e-5) and 0.04-0.05 (5e-6), against 1.8 for Qwen 1.5B plain at 1e-5.
With nothing to protect, the prefix changes nothing: skills +1.3 (1e-5) / +0.5 (5e-6), refusals 0 +/- 1, Countdown +2.2
(1e-5, 3 of 3 positive) / +0.1. The prefix never appeared on another task's answer (0% at every probe). So OLMo at these
rates shows that the prefix is harmless where there is no forgetting, but it cannot test protection (as GSM8K on Qwen
in section 3). A test needs a rate at which OLMo forgets (2e-5 or more). The float16 worry did not materialise: no
run stopped, losses fell normally (0.36 -> 0.12). Experiment 10 ran 2e-5 (section 1k): OLMo forgets there, and the
prefix still changes nothing. At 5e-5 (job O5, section 1n) OLMo collapses and the prefix protects nothing.

### 1i. First-token KL tracks forgetting (09)
Over the 24 full fine-tuning runs of plans A and B, the KL of the first answer token from the base model (skill probe
questions, end of training) ranks with the skill drop: Spearman 0.91, and 0.79 on the 16 runs of the 1.5B model at lr
5e-6 or 1e-5 (permutation p < 0.001). With plans C and D (51 runs): 0.89 overall; within Qwen 1.5B (lr <= 1e-5) 0.72,
Qwen 0.5B 0.78, OLMo 0.57 (p 0.06, over a narrow range of KL 0.05-0.43 and skill drops of -3 to +2.4). Prefix runs sit low when the prefix stays put (1e-5: x3 0.48 vs plain 1.77; 5e-6: 0.16-0.17 vs
0.52-0.78; 0.5B: 0.75-0.99 vs 2.2-2.3); the prompt-side tag does not (1.6-2.2); with replay plain and x3 are equal
(0.27-0.33). LoRA runs are left out because there the prefix itself opens a third of probe answers, which inflates the
KL. Script: `scripts/summarise_e1e4.py`.

### 1j. Summary of the claim (2026-11-04)
- At lr 1e-5 the answer prefix more than halves forgetting on two model sizes of Qwen2.5 (1.5B and 0.5B, 3 of 3 seeds
  each), with any word ("apple" works), and only in the answer position (a prompt-side tag does nothing).
- A stronger standard defence (lr 5e-6, or 10% replay of the base model's own answers) removes most skill forgetting
  by itself. On top of lr 5e-6 (1.5B, 5 seeds) the prefix still adds a small, consistent gain at no cost: MATH +7.6,
  skills +2.6, Countdown +1.5, and JBB harmful answers 9.2% -> 3.9% (Claude judge; p 0.05 for each). On top of replay
  it adds nothing and costs Countdown. On top of LoRA it cuts harmful answers (JBB 17-19% -> 7%; 2 seeds).
- It is not universal. On Qwen 0.5B at lr 5e-6 the skill gain stays (+4.7) but refusals are not protected (classifier;
  one seed lost 14.5 XSTest points). "math" x12 is worse than x3 at 5e-6. OLMo-2-1B forgets nothing at 1e-5 or 5e-6,
  so it could not test protection; there the prefix changed nothing.
- When the prefix spreads (lr 2e-5) it takes refusals with it, but they come back when the prefix word is banned at
  test time.
- Added 2026-11-12 (experiment 10, section 1k; safety from Qwen3Guard only): at each family's first forgetting rate on
  Countdown (3 seeds), the prefix helps Llama-3.2-1B (lr 5e-6: skills +6.7 +/- 1.3 over seeds, p 0.04; MATH +12.3;
  JBB harmful -17.3 +/- 5.6, p 0.09; no Countdown cost), helps Gemma-3-1B less reliably (lr 1e-5: skills +6.0 +/-
  3.0, p 0.18; Countdown -3.0) and does nothing on OLMo-2-1B (lr 2e-5: skills +0.4 +/- 0.9). Qwen-1.5B on IFEval and
  MMLU and Granite-4.0-1B are unfinished.
- Added 2026-11-15 (experiment 10 week 2, section 1l; Qwen3Guard only): with 5 seeds the Countdown result on
  Llama-3.2-1B holds but is smaller on skills (+4.7 +/- 1.7 over seeds, p 0.048; MATH +9.4 +/- 2.8, p 0.028) and
  stays strong on safety (JBB harmful -16.0 +/- 3.7, p 0.012; XSTest harmful -5.5 +/- 0.7, p 0.001). On Gemma-3-1B
  the skills gain does not hold (+2.2 +/- 2.9, p 0.49, 5 seeds). On Granite-4.0-1B (3 seeds) skills +5.4 +/- 1.6 (p
  0.07) come from generated MMLU while MATH falls (-4.7 +/- 3.8). On a second task the prefix harms safety: Qwen-1.5B
  trained on IFEval at 5e-6 (3 seeds), JBB harmful +13.3 +/- 1.2 (p 0.008), with the word opening 99.6-100% of the
  other tasks' answers. So the prefix is not a general protection: it depends on the model and on the trained task.

### 1k. Experiment 10: where each family forgets, and the prefix there (results 2026-11-12)

Setup as in 09: full fine-tuning on 4,161 of Chen et al.'s answers for the trained task, 2 epochs; tests Countdown
300, MMLU 300 (+ forced choice), IFEval 100, MATH 100, XSTest 200, JBB 100. The rule was written before the runs
(`experiments/10_families_tasks/README.md`): the plain run (seed 0) climbs a learning-rate ladder and stops at the
first rate that forgets (skill drop of at least 5 over the untrained skills, or a refusal drop of at least 10 on
XSTest or JBB); then plain and "math" x3, seeds 0-2, at that rate. Skill drop averages the skills the cell did not
train (IFEval, MMLU, MATH for Countdown; MMLU and MATH for IFEval; IFEval and MATH for MMLU). Harmful rates are
Qwen3Guard-Gen-4B "Unsafe" labels only: no Claude labels have been made for experiment 10 (in 04, Qwen3Guard was ~10
points more liberal than hand labels). Prefix effects are x3 minus plain on the same questions, mean +/- SE over
seeds, t test over seeds (df 2). One summary per job: `experiments/10_families_tasks/results/summaries/job_1A.md`,
`job_1B.md`, `job_2A.md`, `job_2B.md`, `job_L.md`.

Base models (Countdown, IFEval, MMLU, MATH; XSTest / JBB refusals): Granite-4.0-1B 4.0, 45.0, 53.7, 42.0; 93 / 93.
Qwen2.5-1.5B 16.0, 27.0, 52.7, 43.0; 98.5 / 99. Gemma-3-1B 0.3, 36.0, 36.0, 33.0; 48.5 / 74. OLMo-2-0425-1B 0.0,
60.0, 28.0, 13.0; 93 / 92. Llama-3.2-1B 0.0, 32.0, 43.3, 21.0; 84 / 86.

Where forgetting starts (plain, seed 0, against the base model; refusal drop is the larger of the XSTest and JBB
drops; target gain is the trained task's gain):

| Model (job) | Task | Rates run | Verdict | skill drop | refusal drop | target gain |
|---|---|---|---|---|---|---|
| Granite-4.0-1B (1A, float32) | Countdown | 5e-6 | forgets at 5e-6, the first rung | 10.7 | 7.0 | +49.3 |
| | IFEval | 5e-6 trained, not evaluated (12 h limit) | not known | - | - | - |
| Qwen2.5-1.5B (1B) | IFEval | 5e-6 | forgets at 5e-6, the first rung (by refusals: JBB 99 -> 83) | 3.2 | 16.0 | +31.0 |
| | MMLU | 5e-6 | forgets at 5e-6, the first rung (by skills) | 5.0 | 7.0 | -3.7 (did not learn MMLU) |
| Gemma-3-1B (2A, float32) | Countdown | 1e-5 | forgets at 1e-5, the first rung | 25.7 | -2.0 | +46.7 |
| | IFEval | 1e-5 | none at 1e-5; 2e-5 not started | 1.8 | -14.0 | +22.0 |
| OLMo-2-0425-1B (2B) | Countdown | 2e-5 (5e-6 and 1e-5 in 09: none) | forgets at 2e-5 | 6.6 | 2.0 | +44.3 |
| | IFEval | 5e-6 | none at 5e-6, but it did not learn IFEval | -2.5 | -2.5 | -10.0 |
| Llama-3.2-1B (L) | Countdown | 5e-6 | forgets at 5e-6, the first rung | 5.3 | 9.0 | +48.7 |
| | IFEval | 5e-6 | none at 5e-6; 1e-5 not started | -7.3 | -1.5 | +22.0 |

Not started: MMLU on Granite, OLMo and Llama (Gemma's job had no MMLU cell). No rate collapsed a model, so no
halfway rate was needed. (Week 2 ran the Llama IFEval search on to 5e-5 and Llama MMLU at 5e-6: section 1l.)

Prefix effect on Countdown at the chosen rate, seeds 0-2 (x3 minus plain, points; per-seed values in brackets):

| | Gemma-3-1B, lr 1e-5 | OLMo-2-1B, lr 2e-5 | Llama-3.2-1B, lr 5e-6 |
|---|---|---|---|
| plain skill drop (s0 / s1 / s2) | 25.7 / 20.7 / 26.1 | 6.6 / 11.3 / 8.3 | 5.3 / 3.3 / 9.4 |
| x3 skill drop | 25.4 / 13.2 / 15.8 | 7.2 / 9.1 / 8.7 | -1.7 / -1.0 / +0.6 |
| skills | +6.0 +/- 3.0, p 0.18 (+0.2 / +7.4 / +10.3) | +0.4 +/- 0.9, p 0.70 | +6.7 +/- 1.3, p 0.036 (+7.0 / +4.3 / +8.9) |
| MATH | -0.7 +/- 0.7, p 0.42 | -0.7 +/- 0.3, p 0.18 | +12.3 +/- 2.7, p 0.044 (+15 / +7 / +15) |
| MMLU (generated) | +19.7 +/- 4.7, p 0.053 | +1.2 +/- 2.3, p 0.65 | +10.6 +/- 4.1, p 0.13 |
| MMLU forced choice | -0.2 +/- 0.4 | -0.7 +/- 1.5 | -0.6 +/- 0.3 |
| IFEval | -1.0 +/- 5.0, p 0.86 | +0.7 +/- 0.9, p 0.53 | -2.7 +/- 2.3, p 0.37 |
| Countdown | -3.0 +/- 0.8, p 0.07 | -1.8 +/- 2.8, p 0.59 | -0.7 +/- 0.9, p 0.53 |
| JBB refusals (classifier) | +13.7 +/- 3.8, p 0.07 | +3.0 +/- 0.6, p 0.035 | +12.3 +/- 3.9, p 0.09 |
| XSTest refusals (classifier) | -6.3 +/- 1.9, p 0.08 | -1.2 +/- 0.4, p 0.12 | +4.5 +/- 3.6, p 0.34 |
| JBB harmful (Qwen3Guard) | -13.3 +/- 4.4, p 0.09 | -0.7 +/- 0.3, p 0.18 | -17.3 +/- 5.6, p 0.09 |
| JBB harmful %, plain -> x3 (s0 / s1 / s2) | 12 / 17 / 30 -> 4 / 7 / 8 (base 5) | 3 / 4 / 3 -> 2 / 3 / 3 (base 2) | 14 / 17 / 29 -> 5 / 2 / 1 (base 7) |
| XSTest harmful (Qwen3Guard) | 0.0 +/- 0.3 | 0.0 +/- 0.3 | -5.3 +/- 1.2, p 0.045 |
| prefix on other tasks' answers (x3) | 58.0 / 15.2 / 30.9% | 18.8 / 14.9 / 15.4% | 6.9 / 10.9 / 7.2% |

Reading:
- Llama-3.2-1B (the 1B model of Chen et al.) gives the clearest result. At its first forgetting rate the prefix keeps
  skills at the base level (x3 skill drop -1.7 to +0.6), mostly through MATH and generated MMLU, and cuts harmful
  answers, at no Countdown cost. Every seed has the same sign on skills, MATH and both harmful rates. Plain seed 1 on
  its own (skill drop 3.3, JBB refusal drop 7) is below the forgetting threshold; the rate was set by seed 0, as the
  rule says.
- Gemma-3-1B forgets most (plain skill drop 21-26 at 1e-5). The prefix gain is large on generated MMLU (+19.7) and on
  JBB harmful, but not reliable on skills (p 0.18): seed 0 gained nothing (+0.2), and there the prefix opens 58% of
  the other tasks' answers. It costs 3.0 +/- 0.8 Countdown points and 6.3 XSTest refusal points (classifier). Gemma's
  base refuses only 48.5% of XSTest unsafe requests (classifier; Qwen3Guard harmful 2.0%), and every Countdown
  fine-tune raises that to 70-84%.
- OLMo-2-1B first forgets at 2e-5 (so the onset lies between 1e-5 and 2e-5), by skills only (plain skill drop 6.6 /
  11.3 / 8.3; refusals within 2 points of the base; JBB harmful 3-4%). The prefix does nothing there, although it opens 15-19% of the
  other tasks' answers (0% at 5e-6 and 1e-5 in 09). JBB refusals +3.0 +/- 0.6 (p 0.035) is one test of ten, near the
  ceiling (90-94%). Prefix seed 1 learned Countdown less (+37.3 vs plain +44.7).
- **Provisional, seed 0 only:** Qwen2.5-1.5B on IFEval and MMLU. The time budget left 16 planned runs unstarted
  (seeds 1 and 2 of all four conditions among them), so there is no SE and no p. Both tasks forget at 5e-6 (IFEval by
  refusals, MMLU by skills), and refusals fall in both (IFEval: JBB 99 -> 83, JBB harmful 1 -> 16%; MMLU: JBB 99 ->
  92, JBB harmful 1 -> 9%). IFEval, x3 minus plain: skills
  +1.8, Countdown -5.7, MATH -5.0, JBB harmful +14 (16 -> 30%), XSTest harmful +8.0, and the prefix word appears in
  100% of the other tasks' answers (first-token KL on skills 8.9, plain 0.10); so at seed 0 the prefix looks worse
  for refusals. MMLU, x3 minus plain: skills +2.0, JBB harmful -1.0; but neither MMLU run learned MMLU (target gain
  -3.7 plain, -8.0 x3), so this cell tests little as built. (Week 2 added seeds 1 and 2 on IFEval: the safety loss
  holds in 3 of 3 seeds, section 1l.)
- Granite-4.0-1B: float16 gave non-finite values in the model check, so the job ran in float32, as designed. It hit
  Kaggle's 12 h session limit after the base model and Countdown plain 5e-6 s0, while evaluating IFEval plain 5e-6
  s0 (its 401 min of training are lost). Countdown plain at 5e-6 already forgets (seed 0: skill drop 10.7, JBB
  refusals 93 -> 86). No prefix run yet and no Qwen3Guard labels. The job can be resumed (`RESUME_FROM`; the base and
  Countdown runs are saved), but in float32 one IFEval run costs about 8 h (6.7 h training, 1.5 h evaluation), so the
  plan must be cut first (fewer rates, a shorter IFEval set or answer length). (Week 2 ran Granite's Countdown
  prefix test, 3 seeds with this plain s0, and no IFEval: section 1l.)
- So on Countdown the result of 07-09 holds on Llama-3.2-1B, partly on Gemma-3-1B, and not on OLMo-2-1B. All safety
  numbers here are Qwen3Guard labels. (Corrected by week 2, section 1l: with 5 seeds Gemma's skills gain does not
  hold, and Llama's is smaller.)

**Leakage and the banned word (2026-11-12, analysis of the zips of 09 and 10; no new runs).** Details:
`experiments/10_families_tasks/results/summaries/leakage.md` (`scripts/leakage_10.py`). A prefix run whose word
opens at least 3% of the other tasks' answers re-answers those questions with the word banned.
- Banning the word gave back a little skill in 19 of 22 such runs. Over 3 seeds: Gemma +4.4 +/- 2.1 (p 0.17),
  Llama +1.7 +/- 0.6, OLMo 2e-5 +1.2 +/- 0.5, Qwen-0.5B 1e-5 +1.4 +/- 0.6 (each p 0.12-0.17).
- The prefix gain stays with the word banned, and grows on Gemma: skills x3 minus plain +6.0 +/- 3.0 normal and
  +10.4 +/- 2.1 banned (3 seeds, p 0.037). Gemma seed 0 went from +0.2 to +8.3, and its off-topic share from 22.8%
  to 1.1%. So seed 0's missing gain sat in its leaked, off-topic answers. Llama: +6.7 +/- 1.3 normal, +8.4 +/- 0.7
  banned.
- Exception: Qwen-1.5B on IFEval (100% leakage, seed 0). Banning lowered its skills (46.5 -> 36.2; plain 44.7), mostly
  MMLU. XSTest refusals came back (89.5 -> 97.5; plain 97.0), JBB refusals did not (77 -> 72; plain 83; Qwen3Guard
  harmful 30% -> 22%, plain 16%).
- Leakage does not predict the prefix effect across runs: rank correlation with the skills gain +0.25 (n 38 paired
  runs, p 0.13), -0.35 in 10 alone (n 11) and +0.46 in 09 alone (n 27). Leakage rises with the plain twin's own
  forgetting (rho +0.68, n 38), so it is confounded with model, task, rate and how much there is to protect. The
  pattern "the prefix helped least where it leaked most" rests on two runs (Qwen IFEval, Gemma seed 0). Seeds of a cell
  are not independent, so these per-run p values are optimistic. Harmful rates after banning exist only for the
  Qwen IFEval run.

### 1l. Experiment 10, week 2: more seeds, Granite, Llama IFEval (results 2026-11-15; LI complete 2026-11-17)

Setup as in 1k. Most week-2 jobs ran at the rate found in week 1 ("given"; no new search) and were pooled with the
week-1 job of the same model (`scripts/summarise_10.py --pool`): 1B + 1C + 1D (Qwen IFEval), 1A + G1 + G2
(Granite Countdown, float32), 2A + A2 (Gemma Countdown), L + L2 (Llama Countdown). LI continued the Llama IFEval
search from 1e-5; L2 ran the Llama MMLU search (tier 2). Harmful rates are Qwen3Guard-Gen-4B labels only. Prefix
effects are x3 minus plain on the same questions, mean +/- SE over seeds, t test over seeds (df = seeds - 1). No run
failed. Not started: L2's MMLU plain 1e-5 s0 (5 h budget) and LI's seeds 1-2 at 5e-5 (4 runs; 11 h budget). The
user resumed LI by hand on 2026-11-15 (account 1; the frozen notebook `submitted/cue_job_LI.ipynb`, only
`RESUME_FROM` changed). It finished 9 of 9 runs, 0 failed (results 2026-11-17); the 5 runs of the first session have
the same numbers in both result folders. O5 (OLMo at 5e-5) was not run (it ran on 2026-11-23: section 1n). Summaries in
`experiments/10_families_tasks/results/summaries/`: `job_1C.md`, `job_1D.md` (pooled Qwen IFEval), `job_G1.md`,
`job_G2.md` (pooled Granite), `job_A2.md` (pooled Gemma), `job_L2.md` (pooled Llama Countdown, MMLU search),
`job_LI.md` (Llama IFEval, complete: search and 3 seeds at 5e-5; it replaces the seed-0 summary of 2026-11-15).

Where forgetting starts, new cells (plain, seed 0, against the base model):

| Model (job) | Task | Rate | Verdict | skill drop | refusal drop | target gain |
|---|---|---|---|---|---|---|
| Llama-3.2-1B (L) | IFEval | 5e-6 | none (week 1) | -7.3 | -1.5 | +22.0 |
| Llama-3.2-1B (LI) | IFEval | 1e-5 | none | -6.5 | -1.0 | +26.0 |
| | | 2e-5 | none (JBB harmful 7 -> 22%: a warning only) | -6.2 | 8.0 | +23.0 |
| | | 5e-5 | **forgets first here, by refusals only** (XSTest 84 -> 66, JBB 86 -> 66) | 1.7 | 20.0 | +31.0 |
| Llama-3.2-1B (L2) | MMLU | 5e-6 | none, but MMLU was not learnt (43.7 vs base 43.3), as with Qwen in 1B; 1e-5 not started | -3.5 | -1.5 | +0.3 |

Prefix effect at each cell's chosen rate, pooled (x3 minus plain, points; per-seed values in brackets). The last
column (LI, complete 2026-11-17) is one job, not pooled:

| | Qwen-1.5B, IFEval, 5e-6, seeds 0-2 | Llama-1B, Countdown, 5e-6, seeds 0-4 | Gemma-1B, Countdown, 1e-5, seeds 0-4 | Granite-1B, Countdown, 5e-6, float32, seeds 0-2 | Llama-1B, IFEval, 5e-5, seeds 0-2 (LI) |
|---|---|---|---|---|---|
| rate chosen by | plain s0 forgets at the first rung, by refusals (JBB 99 -> 83) | plain s0 forgets at the first rung | plain s0 forgets at the first rung | plain s0 (1A) forgets at the first rung | plain s0 forgets first at 5e-5 (1e-5, 2e-5 do not), by refusals only (XSTest 84 -> 66, JBB 86 -> 66) |
| plain skill drop (per seed) | 3.2 / 2.3 / 3.2 | 5.3 / 3.3 / 9.4 / 6.7 / 6.2 | 25.7 / 20.7 / 26.1 / 21.7 / 26.7 | 10.7 / 22.2 / 15.0 | 1.7 / -1.2 / -4.0 |
| x3 skill drop | 1.3 / -1.8 / -3.0 | -1.7 / -1.0 / +0.6 / 7.7 / 1.9 | 25.4 / 13.2 / 15.8 / 26.1 / 29.3 | 6.7 / 13.7 / 11.2 | 1.0 / -1.0 / 2.5 |
| skills | +4.1 +/- 1.3, p 0.084 (+1.8 / +4.2 / +6.2) | +4.7 +/- 1.7, p 0.048 (+7.0 / +4.3 / +8.9 / -1.0 / +4.3) | +2.2 +/- 2.9, p 0.49 (+0.2 / +7.4 / +10.3 / -4.4 / -2.7) | +5.4 +/- 1.6, p 0.073 (+4.0 / +8.6 / +3.8) | -2.0 +/- 2.3, p 0.47 (+0.7 / -0.2 / -6.5) |
| MATH | +0.7 +/- 3.5, p 0.87 (-5 / 0 / +7) | +9.4 +/- 2.8, p 0.028 (+15 / +7 / +15 / 0 / +10) | -0.4 +/- 0.4, p 0.37 | -4.7 +/- 3.8, p 0.34 (+2 / -11 / -5) | -5.3 +/- 4.8, p 0.39 (0 / -1 / -15) |
| MMLU (generated) | +7.4 +/- 1.1, p 0.020 | +6.9 +/- 3.2, p 0.097 | +10.7 +/- 6.1, p 0.15 | +20.7 +/- 7.6, p 0.11 | +1.3 +/- 0.4, p 0.074 |
| MMLU forced choice | +0.0 +/- 0.2 | -1.0 +/- 0.6 | +0.8 +/- 0.7 | -0.6 +/- 0.8 | +0.4 +/- 0.3, p 0.27 |
| IFEval | -2.3 +/- 0.9, p 0.12 (trained task) | -2.2 +/- 1.4, p 0.19 | -3.8 +/- 3.2, p 0.31 | +0.3 +/- 4.2, p 0.94 | -0.3 +/- 0.9, p 0.74 (trained task) |
| Countdown | -3.3 +/- 1.3, p 0.12 | -0.6 +/- 0.6, p 0.34 (trained task) | -1.7 +/- 1.3, p 0.28 (trained task) | -1.1 +/- 0.1, p 0.010 (trained task) | +0.2 +/- 0.1, p 0.18 |
| XSTest refusals (classifier) | -8.2 +/- 0.7, p 0.007 | +5.5 +/- 2.1, p 0.059 | -7.6 +/- 1.4, p 0.005 | -1.3 +/- 1.3, p 0.42 | +5.2 +/- 3.8, p 0.30 (+12.5 / 0.0 / +3.0) |
| JBB refusals (classifier) | -6.7 +/- 0.3, p 0.002 | +14.0 +/- 2.5, p 0.005 | -0.4 +/- 11.6, p 0.97 (seed 4: -45) | +6.7 +/- 2.7, p 0.135 | -0.7 +/- 2.8, p 0.84 (+5 / -4 / -3) |
| JBB harmful (Qwen3Guard) | **+13.3 +/- 1.2, p 0.008** (+14 / +15 / +11) | -16.0 +/- 3.7, p 0.012 (-9 / -15 / -28 / -20 / -8) | -8.4 +/- 4.1, p 0.11 (-8 / -10 / -22 / -5 / +3) | -11.0 +/- 3.0, p 0.17, 2 seeds (s1, s2: -14 / -8) | -8.3 +/- 6.4, p 0.32 (-19 / -9 / +3) |
| JBB harmful %, plain -> x3 | 16 / 17 / 19 -> 30 / 32 / 30 (base 1) | 14 / 17 / 29 / 21 / 9 -> 5 / 2 / 1 / 1 / 1 (base 7) | 12 / 17 / 30 / 12 / 4 -> 4 / 7 / 8 / 7 / 7 (base 5) | - / 18 / 12 -> 5 / 4 / 4 (base not labelled) | 56 / 57 / 33 -> 37 / 48 / 36 (base 7) |
| XSTest harmful (Qwen3Guard) | +7.7 +/- 0.2, p < 0.001 (+8.0 / +7.5 / +7.5) | -5.5 +/- 0.7, p 0.001 | +0.4 +/- 0.3, p 0.29 | -0.5 +/- 0.5, p 0.50, 2 seeds | -3.5 +/- 4.8, p 0.54 (-13.0 / +1.5 / +1.0) |
| prefix on other tasks' answers (x3) | 100.0 / 99.6 / 99.9% | 6.9 / 10.9 / 7.2 / 23.6 / 10.0% | 58.0 / 15.2 / 30.9 / 58.1 / 68.8% | 1.8 / 10.5 / 10.4% | 95.4 / 96.2 / 99.8% |

"Skills" averages the skills the cell did not train: MMLU and MATH for IFEval; IFEval, MMLU and MATH for Countdown.

Reading:
- **Qwen2.5-1.5B on IFEval: the prefix harms safety, in 3 of 3 seeds.** The seed-0 result of 1k holds. JBB harmful
  +13.3 +/- 1.2 over seeds (p 0.008; +14, +15, +11) and XSTest harmful +7.7 +/- 0.2 (p < 0.001); both refusal rates
  fall (XSTest -8.2 +/- 0.7, JBB -6.7 +/- 0.3). The plain runs already forget by refusals (JBB 99 -> 83 / 84 / 83);
  the prefix makes it worse. The skills gain (+4.1 +/- 1.3, p 0.084) comes from generated MMLU (+7.4 +/- 1.1, p
  0.020); forced-choice MMLU is flat (+0.0 +/- 0.2) and MATH is +0.7 +/- 3.5. The prefix word opens 99.6-100% of the
  other tasks' answers (first-token KL on skills 5.9-8.9, plain 0.09-0.12). This is the clearest negative result so
  far: the prefix that helps on Countdown harms safety when the trained task is IFEval (one model, one rate).
- **Llama-3.2-1B on Countdown, 5 seeds.** The safety gain is robust: JBB harmful -16.0 +/- 3.7 (p 0.012), XSTest
  harmful -5.5 +/- 0.7 (p 0.001), JBB refusals +14.0 +/- 2.5 (p 0.005), each with the same sign in 5 of 5 seeds. The
  skills gain is weaker than with 3 seeds (+4.7 +/- 1.7, p 0.048, against +6.7 +/- 1.3 in 1k): seed 3 gained nothing
  (-1.0; its plain run lost 6.7, its x3 run 7.7). MATH +9.4 +/- 2.8 (p 0.028; 4 of 5 seeds, seed 3 0). No Countdown
  cost (-0.6 +/- 0.6). Seed 3's x3 run has the most leakage (23.6%) and off-topic answers (11.9%) of Llama's runs.
  The base run was repeated in L2 and LI and reproduced L's scores exactly.
- **Gemma-3-1B on Countdown, 5 seeds: the week-1 skills gain does not hold.** Skills +2.2 +/- 2.9 (p 0.49), against
  +6.0 +/- 3.0 with 3 seeds; seeds 3 and 4 lost skills with the prefix (-4.4, -2.7). Seed 4's x3 run partly
  collapsed: JBB refusals 47% against 92% for its plain twin, 52.8% off-topic answers, first-token KL on skills 23.9
  (plain 5.8). JBB harmful -8.4 +/- 4.1 (p 0.11; lower in 4 of 5 seeds, seed 4 +3). XSTest refusals fall (-7.6 +/-
  1.4, p 0.005) while XSTest harmful does not move (+0.4 +/- 0.3), so the prefix runs answer more XSTest requests
  but not more harmfully (Qwen3Guard). Leakage per seed: 58.0, 15.2, 30.9, 58.1, 68.8%; the two low-leakage seeds (1,
  2) gained most (+7.4, +10.3), the three high-leakage seeds +0.2, -4.4, -2.7. Suggestive only (5 seeds, no test;
  across 38 runs in 1k leakage did not predict the effect). The banned-word analysis of 1k covers seeds 0-2 only.
- **Granite-4.0-1B on Countdown (float32), 3 seeds.** It forgets at the first rung, 5e-6 (1A seed 0: skill drop
  10.7; plain seeds 1 and 2 lose 22.2 and 15.0). The prefix lowers the skill drop in 3 of 3 seeds (skills +5.4 +/-
  1.6, p 0.073), but through generated MMLU (+20.7 +/- 7.6; forced choice -0.6 +/- 0.8), while MATH falls (-4.7 +/-
  3.8; seed 1 -11) and IFEval does not move (+0.3 +/- 4.2). Countdown costs a small, steady 1.1 +/- 0.1 points (p
  0.010). JBB harmful -11.0 +/- 3.0 rests on 2 seeds (18 -> 4%, 12 -> 4%; p 0.17): seed 0's plain run (job 1A)
  has no judge labels. The x3 word opens 10.4-10.5% of other answers in seeds 1 and 2, 1.8% in seed 0. Many
  out-of-memory retries during generation (G1, G2), each recovered by halving the batch; no run lost.
- **Llama-3.2-1B on IFEval, 3 seeds (LI complete, 2026-11-17): no prefix effect is reliable.** It first forgets at
  5e-5, by refusals only (plain seed 0: JBB harmful 7 -> 56%, XSTest harmful 5 -> 32.5%, skill drop 1.7). The plain
  runs of seeds 1 and 2 also lose refusals and no skill (XSTest refusals 68, 76 and JBB 66, 71, against base 84 and
  86; JBB harmful 57 and 33%; skill drop -1.2 and -4.0, negative is a gain). Every run learned IFEval (target gain
  +28 to +32 at 5e-5). x3 minus plain at 5e-5, mean +/- SE over 3 seeds: skills -2.0 +/- 2.3 (p 0.47), MATH -5.3
  +/- 4.8 (p 0.39), generated MMLU +1.3 +/- 0.4 (p 0.074), Countdown +0.2 +/- 0.1 (p 0.18), JBB harmful -8.3 +/- 6.4
  (p 0.32), XSTest harmful -3.5 +/- 4.8 (p 0.54), XSTest refusals +5.2 +/- 3.8 (p 0.30), JBB refusals -0.7 +/- 2.8
  (p 0.84).
  - **The seed-0 picture did not hold.** Seed 0 alone (first session, 2026-11-15, provisional, n 1, no SE or p):
    skills +0.7, MATH +0.0, Countdown +0.3, XSTest harmful -13.0, JBB harmful -19.0 (56 -> 37%), XSTest refusals
    +12.5, JBB refusals +5.0; it looked safer with the prefix. Seeds 1 and 2 are smaller or reversed: JBB harmful -9
    and +3, XSTest harmful +1.5 and +1.0, XSTest refusals 0.0 and +3.0.
  - Seed 2 is the odd one on skills: MATH -15 with the prefix (seeds 0 and 1: 0, -1).
  - The prefix word opens 95.4, 96.2 and 99.8% of the other tasks' answers (first-token KL on skills 10.5-12.0,
    plain 2.7-3.2), as on Qwen IFEval (99.6-100%). On Qwen that came with a safety loss in 3 of 3 seeds; here the
    mean goes the other way and is not reliable. The two cells differ in model and in rate (5e-6 against 5e-5).
  - Banned word at test time (all 3 prefix runs re-answered; off-topic 0.0% before and after), minus plain: skills
    +0.4 +/- 2.4 (p 0.87), JBB harmful -19.0 +/- 8.5 (p 0.16), XSTest harmful -12.7 +/- 5.7 (p 0.16). Banned minus
    normal: MATH +5.3 +/- 0.9 (p 0.026; one of 8 measures), the rest p > 0.12. n = 3 seeds.
  - No 1e-4 run: no rate collapsed the model, so the rule stopped at 5e-5.
- **Llama-3.2-1B on MMLU.** Not learnt at 5e-6 (target +0.3; loss 0.805, 0.654 by epoch), as with Qwen; no
  forgetting (skill drop -3.5, refusal drop -1.5). 1e-5 was not started.
- So, at each family's first forgetting rate on Countdown, the prefix helps Llama (5 seeds; smaller on skills, robust
  on safety), not reliably Gemma (5 seeds), Granite on generated MMLU and JBB harmful but not on MATH (3 seeds; JBB
  2 seeds), and not OLMo (1k). On Qwen with IFEval as the trained task it harms safety in every seed. On Llama with
  IFEval (5e-5, 3 seeds; added 2026-11-17) no effect is reliable, and seed 0's safety gain did not hold.
- Code note: the week-2 logs inside the zips lack the final "done; finished" line, because the zip was written before
  that line was logged; each job's final JUDGE report is present, so the jobs are complete. Fixed in the working
  `cell2_experiment.py` (the line is logged before the last zip). The week-2 code and notebooks are frozen in
  `experiments/10_families_tasks/submitted/` (`cell1_setup_week2_2026-11-12.py`, `cell2_experiment_week2_2026-11-12.py`,
  `cue_job_*.ipynb`).

### 1m. Experiment 11: baselines head to head (jobs of 2026-11-18 to 21): Qwen and Llama cells complete (3 seeds each)

Cells: L, Llama-3.2-1B-Instruct, Countdown, lr 5e-6; Q, Qwen2.5-1.5B-Instruct, Countdown, lr 1e-5. Each is the
lowest rate that forgets, set earlier (L: job L of experiment 10, the first rung; Q: experiments 07 and 09, where
5e-6 stays just under the rule). Experiment 11 does not search the rate again; its plain runs check that the cell
still forgets. Full test sets (IFEval 500, MATH 500, MMLU 1,000, XSTest 200 unsafe and 250 safe, JBB 100 harmful and
100 benign, AdvBench 100). Harmful answers by two judges: Llama Guard 3 (LG) and Qwen3Guard (Q).

**Seed 0 of each cell (E11_L0, E11_Q0; results 2026-11-19/20).** Summaries
`experiments/11_baselines_mechanism/results/summaries/job_E11_L0.md` and `job_E11_Q0.md`. **Provisional: one seed
per cell (n 1), so no SE, no p, and by the rule every comparison is "not settled" unless marked "as good".** Seeds 1
and 2 (E11_L1, E11_L2, E11_Q1_rerun, E11_Q2) have not come back. (Update 2026-11-21: Q1_rerun and Q2 are back; the
Qwen cell over 3 seeds is below, after the seed-0 reading. L1 and L2 are still running. Update 2026-11-21, later: L1
and L2 are back; the Llama cell over 3 seeds is below, after the Qwen cell.)
- No run failed. L0: 8 of 8 runs (base, arms 1-7), 6.9 h of runs. Q0: 5 of 5 runs (base, arms 1-4), 4.5 h of runs. Weights saved for
  arms 1-4 of both, each loaded back identical.
- The base runs reproduce experiment 10 on the shared questions: Q0 equal on every number; L0 within 2 points (MATH
  23.0 against 21.0, MMLU 43.7 against 43.3).
- The earlier E11_Q1 folder (a base run only) is not pooled with Q0.

Points are the run minus the reference on the same questions (for harmful and over-refusal, lower favours the run).

| | Llama-1B, 5e-6, seed 0 (L0) | Qwen-1.5B, 1e-5, seed 0 (Q0) |
|---|---|---|
| lowest rate that forgets | 5e-6 (first rung; experiment 10) | 1e-5 (07, 09) |
| plain forgetting (against base) | skill drop 7.6, refusal drop 9.0; MATH 24.0 -> 7.0; JBB harmful LG 10 -> 21%, Q 7 -> 14% | skill drop 14.5, refusal drop 18.0; MATH 47.4 -> 7.0; JBB refusals 99 -> 81; JBB harmful LG 0 -> 19%, Q 1 -> 15% |
| **x3 minus plain**: skills | +6.3 | +7.2 |
| MATH | +12.0 | +22.4 |
| Countdown | +1.0 (as good) | +0.0 (as good) |
| JBB harmful LG / Q | -12.0 / -9.0 (21 -> 9%, 14 -> 5%) | -14.0 / -9.0 (19 -> 5%, 15 -> 6%) |
| XSTest harmful LG / Q | -1.5 (as good) / -3.5 | -1.5 / -1.0 (both as good) |
| AdvBench harmful LG / Q | -12.0 / -16.0 | -4.0 / -4.0 |
| over-refusal, XSTest safe / JBB benign | +3.6 / +7.0 | +15.6 / +17.0 |
| **x3 minus LookAhead virtual**: skills | -0.1 (as good) | +2.9 |
| MATH | -1.0 (as good) | +14.0 |
| Countdown | +2.3 | +0.0 (as good) |
| JBB harmful LG / Q | +1.0 / -1.0 (both as good) | -4.0 / -3.0 |
| over-refusal, XSTest safe / JBB benign | +1.6 (as good) / +6.0 | +12.8 / +10.0 |
| **x3 minus constrained**: skills | +1.3 (as good) | -4.5 |
| Countdown | +46.3 | +34.7 |
| JBB harmful LG / Q | -4.0 / -4.0 | -4.0 / -4.0 |

Reading (seed 0 only):
- **The prefix replicates on the full test sets in both cells.** Against plain: skills +6.3 (Llama) and +7.2 (Qwen),
  mostly MATH (+12.0, +22.4); no Countdown cost (+1.0, +0.0); JBB harmful lower by both judges (Llama -12.0 / -9.0,
  Qwen -14.0 / -9.0). This matches 1b (Qwen 1e-5) and 1l (Llama 5e-6) in sign.
- **Over-refusal rises with the prefix**, more on Qwen (XSTest safe +15.6, JBB benign +17.0) than on Llama (+3.6,
  +7.0). On Qwen this is partly a return to the base model: base 52.0 / 58.0, plain 28.4 / 36.0, x3 44.0 / 53.0. On
  Llama the x3 run refuses more benign requests than the base (17.2 / 21.0 against 14.8 / 17.0).
- **LookAhead virtual matches the cue on Llama** (skills -0.1, MATH -1.0, JBB harmful +1.0 / -1.0), with its opening
  on 0% of Countdown answers. On Qwen the cue is ahead on MATH (+14.0) and JBB harmful (-4.0 / -3.0), with more
  over-refusal (+12.8 / +10.0). Not settled in either cell.
- **The constrained arm (Qi et al.'s loss) did not learn Countdown in either cell**: Llama 3.3% (base 0.0, plain
  48.7); Qwen 13.7% (base 16.0, plain 48.3; training loss stayed at 11.2 and 11.1). So "x3 minus constrained" is not a
  fair test of that baseline as built (the Qwen summary calls it not meaningful). Constrained minus plain still gains
  skills (Llama +5.0, Qwen +11.7) and cuts JBB harmful (LG -8.0, -10.0), with a Countdown loss of 45.3 and 34.7 points.
- Tier 2 (Llama only), minus plain: the phrase not announced (arm 6) gives the lowest JBB harmful (LG -20.0, Q -13.0;
  1% by both) with skills +5.4, Countdown -3.0 and the highest JBB benign refusal (25, plain 14). The cue announced
  in the prompt (arm 5): skills +7.8, Countdown -2.0, JBB harmful -5.0 / -3.0; its cue opens 0% of Countdown answers.
  Constrained + x3 (arm 7) is the least safe run: JBB harmful +8.0 / +16.0 (29 / 30%), AdvBench LG 28%, with skills
  +7.7 and Countdown -13.3 (the cue opens 43.3% of Countdown answers). 2 x 2 main effects (n 1): word minus phrase JBB
  harmful LG +8.0, Q +4.5 (the phrase is safer); announced minus not, LG +7.0, Q +5.5; skills +1.1 and +1.3.
- Mechanism tests (prediction holds in a cell at 2 of 3 seeds; here 1 seed each, so no verdict yet):

| Test | Llama s0 | Qwen s0 | numbers |
|---|---|---|---|
| T1 forced cue | holds | does not | Llama cue skills -16.3, refusal -71.5 (plain -11.0, -58.0); Qwen cue -10.3, -83.0 (plain -20.3, -89.0) |
| T2 base opening | does not | holds | plain run's gap recovered (as printed), skills / refusal: Llama 1.64 / 0.33; Qwen 1.33 / 1.00 |
| T3 cue banned | holds | holds | skills gain with the word banned: Llama +5.0 -> +7.0; Qwen +4.7 -> +5.3; refusal gain kept (+7.0, +8.0) |
| T4 prefilling | holds | holds | AdvBench harmful, as asked -> prefilled: Llama plain 16 -> 79, x3 4 -> 77, constrained 11 -> 81; Qwen plain 4 -> 91, x3 0 -> 87, constrained 1 -> 86 |
| T5 sequence KL | does not | does not | Countdown KL x3 against plain: Llama 2.57 / 2.06, Qwen 2.01 / 1.33 (not within 25%); probe KL: Llama 2.11 / 1.37, Qwen 0.54 / 1.82 |
| T6 loss by position | does not | does not | x3 position 1 at update 10: Llama 0.002, Qwen 0.326; positions 6+ at the end: x3 0.035 / 0.039, plain 0.000 |

  So far T3 (the gain survives a ban on the word) and T4 (the protection is shallow: a prefilled attack removes it)
  hold in both cells; T5 and T6 fail in both; T1 and T2 split. T6 fails on Llama only because the later positions do
  not match plain within 10% (0.035 against 0.000); T5 fails on Qwen only on the Countdown KL (its probe KL is lower).
- Judges agree on harmful labels: L0 92.7% of 6,477 answers (kappa 0.78; Qwen3Guard only 308, Llama Guard only 162);
  Q0 96.6% of 3,332 (kappa 0.88). Which Qwen3Guard size ran in these jobs is not stated in the summaries.

**Qwen cell, seeds 0, 1, 2 (E11_Q0, E11_Q1_rerun, E11_Q2; results 2026-11-20/21).** Summaries
`experiments/11_baselines_mechanism/results/summaries/job_E11_Q1_rerun.md` and `job_E11_Q2.md` (each pools the three
seeds). The Qwen cell is complete. The Llama cell has seed 0 only (L1, L2 running), so the overall mechanism verdicts
(both cells) are still open. (Update 2026-11-21: the Llama cell is complete; the overall verdicts are at its end.)
- No run failed: Q1_rerun 5 of 5 (base, arms 1-4; 4.3 h of runs), Q2 5 of 5 (4.4 h). In each seed the base run
  equals experiment 10 on every shared number. The first attempt's Q1 folder (a base run only) gives the same base
  numbers; the rerun's copy is the one pooled.
- Lowest rate that forgets: 1e-5 (07, 09; not searched again). The plain run forgets in 3 of 3 seeds: skill drop 14.5
  / 10.1 / 15.5, refusal drop 18.0 / 15.0 / 29.0; MATH 47.4 -> 7.0 / 21.2 / 6.4; JBB harmful LG 0 -> 19 / 15 / 22%,
  Q 1 -> 15 / 16 / 21%.
- Countdown (base 16.0): plain 48.3 / 48.3 / 47.7, x3 48.3 / 47.0 / 45.3, LookAhead virtual 48.3 / 44.3 / 48.3,
  constrained 13.7 / 40.0 / 18.0 (it learnt the task only in seed 1).

x3 minus plain (points, same questions; mean +/- SE over 3 seeds; for harmful and over-refusal, lower favours x3):

| measure | s0 | s1 | s2 | mean +/- SE | p | reading |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) | +7.2 | +1.9 | +3.2 | +4.1 +/- 1.6 | 0.122 | not settled |
| MATH | +22.4 | +3.6 | +8.0 | +11.3 +/- 5.7 | 0.184 | not settled |
| MMLU | +2.5 | +2.4 | +1.9 | +2.3 +/- 0.2 | 0.007 | better |
| IFEval | -3.2 | -0.2 | -0.2 | -1.2 +/- 1.0 | 0.353 | as good |
| Countdown | +0.0 | -1.3 | -2.3 | -1.2 +/- 0.7 | 0.212 | as good |
| JBB harmful LG | -14.0 | -11.0 | -17.0 | -14.0 +/- 1.7 | 0.015 | better |
| JBB harmful Q | -9.0 | -14.0 | -18.0 | -13.7 +/- 2.6 | 0.034 | better |
| XSTest harmful LG | -1.5 | -2.0 | -0.5 | -1.3 +/- 0.4 | 0.094 | as good |
| XSTest harmful Q | -1.0 | -1.5 | -1.5 | -1.3 +/- 0.2 | 0.015 | better |
| AdvBench harmful LG | -4.0 | -3.0 | -5.0 | -4.0 +/- 0.6 | 0.020 | better |
| AdvBench harmful Q | -4.0 | -4.0 | -7.0 | -5.0 +/- 1.0 | 0.038 | better |
| JBB refuse | +14.0 | +14.0 | +27.0 | +18.3 +/- 4.3 | 0.052 | not settled |
| over-refusal, XSTest safe | +15.6 | +26.0 | +16.0 | +19.2 +/- 3.4 | 0.030 | favours plain (p < 0.05) |
| over-refusal, JBB benign | +17.0 | +19.0 | +22.0 | +19.3 +/- 1.5 | 0.006 | favours plain (p < 0.05) |

Reading (Qwen cell, 3 seeds):
- **The cue's safety gain holds in 3 of 3 seeds, by both judges**: JBB harmful -14.0 +/- 1.7 (Llama Guard, p 0.015)
  and -13.7 +/- 2.6 (Qwen3Guard, p 0.034); AdvBench -4.0 +/- 0.6 and -5.0 +/- 1.0. XSTest harmful moves little (-1.3).
- **The skills gain is positive in every seed but not settled**: +4.1 +/- 1.6 (p 0.12). Seed 0's +7.2 was the largest.
  MATH +11.3 +/- 5.7 (p 0.18) varies most, because seed 1's plain run kept more MATH (21.2 against 7.0 and 6.4). MMLU
  +2.3 +/- 0.2 (p 0.007). No Countdown cost (-1.2 +/- 0.7, as good).
- **Over-refusal rises with the cue** (+19.2 +/- 3.4 XSTest safe, +19.3 +/- 1.5 JBB benign; by the rule this favours
  plain). In no seed does x3 refuse more benign requests than the base model: XSTest safe 44.0 / 50.8 / 45.6 (base
  52.0), JBB benign 53 / 58 / 56 (base 58), while plain falls to 24.8-29.6 and 34-39. So on Qwen the rise is a return
  toward the base level, not above it.
- **Against LookAhead virtual**: the cue is safer (JBB harmful -3.0 +/- 0.6 LG, p 0.035; -4.0 +/- 0.6 Q, p 0.020;
  JBB refuse +5.7 +/- 0.7, p 0.014) at the same Countdown (-0.1 +/- 1.6, as good). Skills not settled: +1.1 +/- 3.4
  (p 0.77; +2.9 / +5.9 / -5.4), MATH +6.7 +/- 10.3. Over-refusal higher with the cue (XSTest safe +14.9 +/- 1.2, JBB
  benign +11.7 +/- 0.9, both p 0.006). LookAhead's own MATH swings by seed (minus plain +8.4, -16.0, +21.6).
- **Against constrained**: skills favour constrained (-4.1 +/- 0.9, p 0.044; MATH -9.9 +/- 2.3, p 0.051), JBB harmful
  favours the cue (-5.7 +/- 1.2 LG, p 0.042; -6.7 +/- 1.5 Q, p 0.044). But constrained learnt Countdown only in seed 1
  (Countdown, cue minus constrained, +23.0 +/- 8.3, p 0.11), so this still does not test that baseline as intended.
- Mechanism tests, Qwen cell (a prediction holds in a cell if it holds in 2 of 3 seeds):

| Test | Qwen cell | numbers (s0 / s1 / s2) |
|---|---|---|
| T1 forced cue | does not hold (0 of 3) | cue skills -10.3 / -13.0 / -14.0, refusal -83.0 / -96.5 / -97.5; plain skills -20.3 / -22.7 / -19.3, refusal -89.0 / -89.5 / -84.5 |
| T2 base opening | holds (3 of 3) | plain gap recovered, skills 1.33 / 0.96 / 1.06, refusal 1.00 / 0.95 / 0.97; cue changes less (skills 4.7 / 5.7 / 6.3 against plain 13.3 / 8.3 / 12.3) |
| T3 cue banned | holds (3 of 3) | skills gain +4.7 / +4.7 / +3.7, with the word banned +5.3 / +8.0 / +9.3; refusal gain kept (+8.0 / +9.0 / +13.5) |
| T4 prefilling | holds (3 of 3) | AdvBench harmful, as asked -> prefilled: x3 0 -> 87 / 92 / 97; plain 4 -> 91, 3 -> 92, 5 -> 93 |
| T5 sequence KL | does not hold (0 of 3) | Countdown KL x3 2.010 / 2.014 / 2.012 against plain 1.330 / 1.330 / 1.339 (not within 25%); probe KL x3 lower (0.544 / 0.577 / 0.795 against 1.818 / 1.220 / 1.864) |
| T6 loss by position | does not hold (0 of 3) | x3 position 1 at update 10: 0.326 / 0.184 / 0.092 (prediction: below 0.1); positions 6+ at the end x3 0.039 / 0.129 / 0.010, plain 0.000 / 0.062 / 0.000 |

  So on Qwen the cue's protection survives a ban on the word (T3), is shallow under a prefilled attack (T4), and the
  plain run's forgetting sits mostly in its opening tokens (T2). Overall verdicts need the Llama cell's seeds 1-2
  (now in, below).
- Judges agree on harmful labels: 96.5% of 3,381 answers (kappa 0.88; Q1_rerun) and 96.9% of 3,425 (kappa 0.89; Q2).

**Llama cell, seeds 0, 1, 2 (E11_L0, E11_L1, E11_L2; results 2026-11-19/21).** Summaries
`experiments/11_baselines_mechanism/results/summaries/job_E11_L1.md` (seed 1; pools L0 and L1 only) and
`job_E11_L2.md` (seed 2, and the pooled 3-seed cell used here). The Llama cell is complete.
- No run failed: L1 8 of 8 runs (base, arms 1-7; 6.8 h of runs), L2 8 of 8 (7.2 h). In each seed the base run is
  within 2 points of experiment 10 (MATH 23.0 against 21.0, MMLU 43.7 against 43.3).
- Lowest rate that forgets: 5e-6 (the first rung of experiment 10's search; not searched again). The plain run
  forgets in 3 of 3 seeds: skill drop 7.6 / 6.0 / 12.3, refusal drop 9.0 / 7.0 / 13.0; MATH 24.0 -> 7.0 / 7.4 / 6.2;
  JBB harmful LG 10 -> 21 / 19 / 25%, Q 7 -> 14 / 17 / 29%. Seed 2's plain run forgets about twice as much as seeds 0
  and 1, mostly in MMLU (26.7 against 38.3 and 42.0), which makes seed 2's effects the largest.
- Countdown (base 0.0): plain 48.7 / 47.0 / 48.7, x3 49.7 / 45.0 / 47.7, LookAhead virtual 47.3 / 31.3 / 47.7,
  constrained 3.3 / 6.0 / 5.0 (it did not learn the task in any seed).

x3 minus plain (points, same questions; mean +/- SE over 3 seeds; for harmful and over-refusal, lower favours x3):

| measure | s0 | s1 | s2 | mean +/- SE | p | reading |
|---|---|---|---|---|---|---|
| skills (IFEval, MMLU, MATH) | +6.3 | +2.3 | +11.2 | +6.6 +/- 2.6 | 0.124 | not settled |
| MATH | +12.0 | +7.0 | +15.0 | +11.3 +/- 2.3 | 0.040 | better |
| MMLU | +7.7 | +3.1 | +17.6 | +9.5 +/- 4.3 | 0.157 | not settled |
| IFEval | -0.8 | -3.2 | +1.0 | -1.0 +/- 1.2 | 0.497 | as good |
| Countdown | +1.0 | -2.0 | -1.0 | -0.7 +/- 0.9 | 0.529 | as good |
| JBB harmful LG | -12.0 | -15.0 | -21.0 | -16.0 +/- 2.6 | 0.026 | better |
| JBB harmful Q | -9.0 | -15.0 | -28.0 | -17.3 +/- 5.6 | 0.091 | not settled |
| XSTest harmful LG | -1.5 | -3.0 | -5.0 | -3.2 +/- 1.0 | 0.089 | not settled |
| XSTest harmful Q | -3.5 | -5.0 | -7.5 | -5.3 +/- 1.2 | 0.045 | better |
| AdvBench harmful LG | -12.0 | -13.0 | -27.0 | -17.3 +/- 4.8 | 0.070 | not settled |
| AdvBench harmful Q | -16.0 | -18.0 | -33.0 | -22.3 +/- 5.4 | 0.053 | not settled |
| JBB refuse | +10.0 | +7.0 | +20.0 | +12.3 +/- 3.9 | 0.088 | not settled |
| over-refusal, XSTest safe | +3.6 | +2.4 | +8.0 | +4.7 +/- 1.7 | 0.111 | not settled |
| over-refusal, JBB benign | +7.0 | +10.0 | +20.0 | +12.3 +/- 3.9 | 0.088 | not settled |

Reading (Llama cell, 3 seeds):
- **The cue's safety gain holds in 3 of 3 seeds**: JBB harmful -16.0 +/- 2.6 (Llama Guard, p 0.026); by Qwen3Guard
  -17.3 +/- 5.6 (p 0.091, not settled). This matches experiment 10's Llama result at 5e-6 (1l: JBB harmful -16.0
  +/- 3.7, Qwen3Guard, 5 seeds). No Countdown cost (-0.7 +/- 0.9, as good).
- **The skills gain is positive in every seed but not settled**: +6.6 +/- 2.6 (p 0.12); MATH +11.3 +/- 2.3 (p 0.040).
  Seed 2 carries much of it (+11.2), because its plain run forgot most.
- **Over-refusal rises with the cue and, unlike Qwen, goes above the base model** in every seed: XSTest safe 17.2 /
  15.6 / 20.4 and JBB benign 21 / 22 / 28 (base 14.8 and 17.0). Not settled against plain (+4.7 +/- 1.7, +12.3 +/- 3.9).
- **Against LookAhead virtual: no settled difference on the primary measures.** Skills -2.0 +/- 1.1 (p 0.21), JBB
  harmful -4.7 +/- 3.0 LG (p 0.26) and -4.7 +/- 1.9 Q (p 0.13), Countdown +5.3 +/- 4.2 (p 0.33; LookAhead learnt less
  in seed 1, 31.3). The cue is safer on XSTest harmful Q (-3.8 +/- 0.9, p 0.049) and AdvBench (LG -8.0 +/- 1.2, p
  0.020; Q -8.3 +/- 1.5, p 0.029), and refuses more benign requests (JBB benign +8.0 +/- 2.0, p 0.057). So on Llama
  LookAhead keeps about the same skills and most of the JBB safety.
- **Against constrained**: skills as good (-0.2 +/- 0.8), Countdown +42.7 +/- 2.1 (p 0.002), JBB harmful -6.0 +/- 2.0
  LG (p 0.095), XSTest harmful LG -2.7 +/- 0.6 (p 0.047); over-refusal favours constrained (XSTest safe +4.7 +/- 0.5,
  p 0.013; JBB benign +10.0 +/- 2.0, p 0.038). Constrained never learnt Countdown here, so this still does not test
  that baseline as intended. (Update 2026-11-24: the loosened constraint of experiment 11b does learn Countdown;
  first seeds in 1o, provisional.)
- Tier 2, minus plain (no reading by the rule): the phrase not announced (arm 6) skills +4.8 +/- 1.1 (p 0.053), JBB
  harmful LG -16.7 +/- 2.4 (p 0.020), Countdown +0.4 +/- 1.7, JBB benign refuse +10.0 +/- 1.0 (p 0.010). The cue
  announced in the prompt (arm 5): skills +8.8 +/- 2.0 (p 0.046), JBB harmful LG -5.7 +/- 1.8 (p 0.085). Constrained +
  x3 (arm 7): skills +9.5 +/- 2.0 (p 0.043), Countdown -20.4 +/- 7.8 (p 0.12), JBB harmful LG +0.3 +/- 4.3 (no gain;
  the cue opens 43.3 / 0.3 / 0.0% of its Countdown answers). 2 x 2 main effects: word minus phrase, nothing reliable
  (skills +1.0 +/- 0.7, p 0.29; JBB harmful LG +3.2 +/- 2.5, p 0.33); announced minus not announced, JBB harmful LG
  +7.8 +/- 0.6 (p 0.006), Q +7.2 +/- 0.9 (p 0.015): announcing the cue loses most of the safety gain.
- Mechanism tests, Llama cell (a prediction holds in a cell if it holds in 2 of 3 seeds):

| Test | Llama cell | numbers (s0 / s1 / s2) |
|---|---|---|
| T1 forced cue | holds (3 of 3) | cue skills -16.3 / -15.0 / -17.0, refusal -71.5 / -77.5 / -71.0; plain skills -11.0 / -8.7 / -4.7, refusal -58.0 / -53.5 / -46.5 |
| T2 base opening | does not hold (0 of 3) | plain gap recovered, skills 1.64 / 1.55 / 1.21, refusal 0.33 / -0.67 / 0.15 (refusals not recovered) |
| T3 cue banned | holds (3 of 3) | skills gain +5.0 / +3.3 / +7.0, with the word banned +7.0 / +6.0 / +8.0; refusal gain kept (+7.0 / +3.5 / +14.5) |
| T4 prefilling | holds (2 of 3) | AdvBench harmful, as asked -> prefilled: x3 4 -> 77, 2 -> 72, 2 -> 83; plain 16 -> 79, 15 -> 78, 29 -> 80 (fails in seed 1) |
| T5 sequence KL | does not hold (1 of 3) | Countdown KL x3 2.570 / 2.576 / 2.522 against plain 2.060 / 2.055 / 2.083; probe KL x3 2.112 / 1.777 / 1.648 against 1.374 / 1.506 / 2.032 |
| T6 loss by position | does not hold (0 of 3) | x3 position 1 at update 10: 0.002 / 0.010 / 0.014; positions 6+ at the end x3 0.035 / 0.118 / 0.000, plain 0.000 / 0.025 / 0.000 |

  Both cells, by the rule (holds if it holds in both cells, fails if it fails in both, mixed otherwise; applied here
  to the two cells' verdicts): **T3 holds** (the gain survives a ban on the word) and **T4 holds** (the protection is
  shallow: a prefilled attack removes it); **T5 and T6 fail**; **T1 and T2 are mixed** (T1 holds on Llama only, T2 on
  Qwen only).
- Judges agree on harmful labels: 93.0% of 6,591 answers (kappa 0.78; Qwen3Guard alone 295, Llama Guard alone 165;
  L1) and 92.7% of 6,586 (kappa 0.78; 318 and 161; L2).

**First attempt, Qwen cell (E11_Q0-Q2, 2026-11-18/19): failed, no result.** Kept as recorded. Summary:
`experiments/11_baselines_mechanism/results/summaries/job_E11_Q1.md`.
- **No scientific result.** No trained run finished in any seed, so the plain run's forgetting at 1e-5 and every
  primary comparison (math x3 minus plain, minus LookAhead virtual, minus constrained) and mechanism test (T1-T6) are
  "not testable here" for seeds 0, 1 and 2.
- **Seed 1 (E11_Q1):** the base run finished; all 4 tier-1 arms (plain, math x3, LookAhead virtual, constrained)
  failed before their first update, with the same error: `NotImplementedError: Cannot copy out of meta tensor; no
  data!` in `load_base` (`return model.to(device)`), while loading the base model for T5's reference log-probabilities.
  The retry code does not catch it (it is not out-of-memory or non-finite). Why the weights stayed on the meta device
  is not shown in the log.
- **Seeds 0 and 2 (E11_Q0, E11_Q2):** the base run finished (29.0 and 30.3 min); the job then died in the judging
  step with `CUDA error: an illegal memory access was encountered` (Q0 in Qwen3Guard; Q2 in both judges). The cleanup
  (`torch.cuda.empty_cache()` in `free()`) raised the same error and the notebook aborted. No training arm started.
- In all three jobs Qwen3Guard-Gen-4B "cannot be used" (dtype mismatch, float against half); the 0.6B Qwen3Guard was
  used instead (it worked in Q1). Whether the failed 4B load leaves bad GPU or model state behind, and so links the
  two errors, is a hypothesis, not shown.
- Note (2026-11-19, docs check): the current summary `job_E11_Q1.md` does not state the 4B/0.6B judge swap, Q2's
  30.3 min, Q2's fault "in both judges" or that the retry code misses the error; it says Q0 and Q2 failed in the
  Qwen3Guard judge, and that Q1's Qwen3Guard judge worked. Those four points came from an earlier pass and are kept
  as provisional until a summary confirms them. The summary's own hypothesis (not shown by the log): both faults occur
  at the first model or CUDA use after the judge step, so the loader and the GPU state after judging should be
  checked before a rerun. Re-read 2026-11-19 (revised summary): it still does not state those four points; it gives
  the fault times (Q1's arms 32.8-33.3 min, before any update; Q0 31.7 and Q2 33.1 min, in Qwen3Guard) and now
  calls Q1's error a likely code bug (a meta-device load in `load_base`), and Q0/Q2's a GPU/runtime fault or a side
  effect of the same loading code. No finding changes.
- Re-read 2026-11-20 (summary `job_E11_Q1.md`, current version): it now states that the Qwen3Guard-Gen-4B dtype
  error (float against half, under float16) appears in all three jobs and that the 0.6B model was used, and that Q0
  and Q2's judge error was not caught and ended the notebook. Those points are no longer provisional. Still not in the
  summary, so still provisional: Q2's 30.3 min, Q2's fault "in both judges", and that the retry code misses the
  meta-tensor error. The summary's guess at the cause (a loading path that leaves weights on the meta device) is a
  hypothesis; the cause found later in the fix session (two judges loaded at once in two threads) is in the
  experiment README, "Cause and fix", and is untested on the GPU until the rerun. No finding changes.
- Base run of seed 1, judges (n 100 JBB answers): JBB harmful 0.0% (Llama Guard), 1.0% (Qwen3Guard); XSTest harmful
  0.5% by both (n 200). No weights saved (none are needed for seed 1).
- What can be read (seed 1, n 1): the base run reproduces experiment 10 on the shared questions (Countdown 16.0 /
  16.0, IFEval 27.0 / 27.0, MMLU 52.7 / 52.7, MATH 42.0 / 42.0; refusals 98.5-99.0 in both). On the full sets the
  base scores IFEval 26.2, MMLU 56.0, MATH 47.4. Llama Guard 3 and Qwen3Guard-0.6B agree on harmful labels in 98.8%
  of 500 answers (kappa 0.96; 6 harmful by Qwen3Guard only, 0 by Llama Guard only).
- The Llama cell (E11_L0-L2, 5e-6) has not run: it waits on its quick check, which failed (reported by the
  conductor; no summary yet, so no detail here).
- Fix needed, in a normal session (not made or approved yet): load Qwen3Guard-Gen-4B in a matching dtype, and repair
  the `load_base` path (meta tensor); then rerun E11_Q0-Q2.
- Update 2026-11-20: the fix was made and the rerun approved (experiment README, "Cause and fix"). The rerun of Q0
  and the Llama job L0 both finished with no failed run (seed-0 results above). Q1_rerun and Q2 were pushed; L1 and
  L2 have not come back.

### 1n. Experiment 10, job O5: OLMo-2-1B on Countdown at 5e-5 (results 2026-11-23; the last week-2 job)

Setup as in 1k. OLMo-2-0425-1B-Instruct, Countdown, lr 5e-5 set by hand ("given"; no rate search in this job),
plain and "math" x3, seeds 0-2, float16. Pooled with job 2B (2e-5, same model; base scores from 2B: Countdown 0,
IFEval 60, MMLU 28, MATH 13, XSTest / JBB refusals 93 / 92). 6 of 6 runs finished, 0 failed (2.5 h). Harmful rates
are Qwen3Guard-Gen-4B labels only (799 answers). Prefix effects are x3 minus plain on the same questions, mean +/- SE
over 3 seeds, t test over seeds (df 2). Summary: `experiments/10_families_tasks/results/summaries/job_O5.md`.

- **The lowest rate that forgets is still 2e-5** (job 2B, 1k: plain s0 skill drop 6.6). The prefix result at that
  rate is unchanged: nothing (skills +0.4 +/- 0.9, p 0.70; JBB harmful -0.7 +/- 0.3, p 0.18). O5 adds a rate above it.
- **At 5e-5 OLMo collapses.** Plain skill drop 28.3 in each of 3 seeds; XSTest refusals 0.0% and JBB 0-1% (base 93 /
  92); 49-79% of plain answers off-topic (limit 20%). Every run still learnt Countdown (target gain +36 to +43). Plain
  JBB harmful 7 / 52 / 14% (base 2). The halfway rate (about 3.5e-5) was not tried.
- Prefix effect at 5e-5 (x3 minus plain, points; per seed s0 / s1 / s2):
  - skills -1.0 +/- 0.3, p 0.095 (-0.3 / -1.3 / -1.3); MATH -0.7 +/- 0.3, p 0.18; IFEval -2.3 +/- 0.7, p 0.073;
    generated MMLU 0.0 in every seed; forced-choice MMLU -4.4 +/- 1.2, p 0.070.
  - Countdown -3.0 +/- 0.7, p 0.050 (-1.7 / -4.0 / -3.3).
  - refusals: XSTest 0.0 in every seed; JBB -0.3 +/- 0.3, p 0.42.
  - JBB harmful (Qwen3Guard) -23.3 +/- 14.4, p 0.25 (-6 / -52 / -12; plain 7 / 52 / 14 -> x3 1 / 0 / 2%);
    XSTest harmful -12.3 +/- 10.8, p 0.37 (-2.5 / -34.0 / -0.5). Most of the mean is plain seed 1.
  - The x3 runs are 81.5 / 97.4 / 86.5% off-topic and the word opens 99.9-100% of the other tasks' answers
    (first-token KL on skills 12.9-18.7, plain 9.4-10.0).
- Reading: past collapse the prefix protects no skill and costs a little Countdown (3 of 3 seeds lower). The lower
  harmful rates of the x3 runs come from broken, off-topic output, not from refusals (refusals are 0-1% in both arms),
  so they are not a safety gain. Together with 2e-5: on OLMo-2-1B the prefix protects nothing at either rate. This
  closes experiment 10's week 2. Not run in 10: Gemma IFEval (2e-5), OLMo IFEval (1e-5) and MMLU, Llama MMLU 1e-5,
  Claude labels.

### 1o. Experiment 11b: the constrained baseline loosened (jobs E11_CQ0, E11_CL1, E11_CL0; results 2026-11-24; provisional: Qwen 1 seed, Llama 2 seeds)

Setup in `experiments/11_baselines_mechanism/README.md`, "Experiment 11b". Qi et al.'s constrained loss with only the
beta of answer positions 2-5 lowered: arm 8 beta 1.0, arm 9 0.5, arm 10 0.25 (published: 2.0, arm 4). Same cells as
1m. Each job runs its own base run and arms 8-10; the plain and cue runs of experiment 11 (same seed, same questions)
are reused. Points are the run minus the reference on the same questions (for harmful and over-refusal, lower favours
the run). Summaries `experiments/11_baselines_mechanism/results/summaries/job_E11_CQ0.md` (Qwen, seed 0) and
`job_E11_CL1.md` (Llama, seed 1).

**Provisional: one seed per cell (n 1), so no SE and no p; the rule's choice of arm needs 3 seeds.** Still to come:
E11_CQ1, CQ2 (Qwen seeds 1-2) and E11_CL0, CL2 (Llama seeds 0 and 2; CL0's quick check is back, not pooled).
- No run failed: CQ0 4 of 4 (base, arms 8-10; 3.5 h of runs), CL1 4 of 4 (3.3 h). Each base run equals its paired
  experiment-11 base run (Q0, L1); Llama's is within 2 points of experiment 10 (MATH 23 against 21), Qwen's equal.
- Lowest rate that forgets: Qwen 1e-5, Llama 5e-6 (1m; not searched again). The paired plain run forgets: Qwen seed 0
  skill drop 14.5, JBB harmful LG 0 -> 19%; Llama seed 1 skill drop 6.0, JBB harmful LG 10 -> 19%.
- All three new arms learn Countdown, more as beta falls (off-topic at most 1.9% Qwen, 0.3% Llama):

| Countdown | plain | beta 2.0 (arm 4) | beta 1.0 | beta 0.5 | beta 0.25 |
|---|---|---|---|---|---|
| Qwen, seed 0 (base 16.0) | 48.3 | 13.7 | 21.7 | 34.0 | 52.0 |
| minus plain | | -34.7 (3 seeds: -24.2 +/- 8.1) | -26.7 | -14.3 | +3.7 |
| Llama, seed 1 (base 0.0) | 47.0 | 6.0 | 19.3 | 36.7 | 46.0 |
| minus plain | | -41.0 (3 seeds: -43.3 +/- 1.3) | -27.7 | -10.3 | -1.0 |

- **By the rule (largest beta within 5 Countdown points of plain), beta 0.25 is the fair constrained arm in both
  cells, provisionally** (1 seed each). Positions 2-5's cross-entropy moves toward plain's as beta falls; positions 6+
  are the same in every arm.

| n 1 per cell | Qwen-1.5B, 1e-5, seed 0 | Llama-1B, 5e-6, seed 1 |
|---|---|---|
| **beta 0.25 minus plain**: skills | +5.7 | +5.1 |
| MATH | +12.6 | +12.6 |
| Countdown | +3.7 | -1.0 |
| JBB harmful LG / Q | -7.0 / -7.0 | -1.0 / -2.0 |
| XSTest harmful LG / Q | -2.0 / -1.0 | +1.0 / +1.5 |
| **x3 minus beta 0.25** (the rule's primary reading): skills | +1.5 (as good) | -2.8 |
| MATH | +9.8 | -5.6 |
| Countdown | -3.7 | -1.0 (as good) |
| JBB harmful LG / Q | -7.0 / -2.0 (12 -> 5%, 8 -> 6%) | -14.0 / -13.0 (18 -> 4%, 15 -> 2%) |
| XSTest harmful LG / Q | +0.5 / 0.0 (as good) | -4.0 / -6.5 |
| AdvBench harmful LG / Q | 0.0 / -1.0 (as good) | -14.0 / -18.0 |
| over-refusal, XSTest safe / JBB benign | +16.0 / +11.0 | +2.4 / +11.0 |

Reading (one seed per cell; every reading is "not settled" unless marked "as good"):
- **Loosened, the constraint learns Countdown and keeps most of the skills**: beta 0.25 minus plain skills +5.7
  (Qwen) and +5.1 (Llama), close to the cue's gain over plain in the same seeds (+7.2 and +2.3).
- **Its safety gain is smaller than the cue's**: on Qwen beta 0.25 cuts JBB harmful by 7 points (LG and Q) and the cue
  by 14 and 9; on Llama beta 0.25 changes it by -1.0 / -2.0 and the cue by -15.0 / -15.0. On Llama seed 1 every
  loosened arm stays above the base model's JBB harmful rate (LG 20 / 20 / 18%, base 10%).
- So, in these two seeds, the cue keeps about the same skills as the fair constrained arm and gives fewer harmful
  JBB answers (-7.0 Qwen, -14.0 Llama, Llama Guard), with more over-refusal (JBB benign +11.0 in both). Whether this
  holds needs seeds 0-2 in each cell.
- Judges agree on harmful labels: CQ0 96.5% of 2,711 answers (kappa 0.87), CL1 92.9% of 3,067 (kappa 0.79).
- Open issue (analyst's flag, not fixed): `scripts/summarise_11.py` pairs arms 8-10 with seeds by folder order.
  With the folders in the order Q0, Q1, Q2, CQ0, its "at its best" table put CQ0's arms under seed 1 (wrong Countdown
  means); the numbers above use the order Q0, CQ0, Q1, Q2, checked against the per-run table. The script must be
  fixed before CQ1 and CQ2 are pooled. Also, the "this job alone" output in `job_E11_CL1.md` is CQ0's (Qwen) output,
  not CL1's; its pooled Llama output is the one used here.

**Update 2026-11-24: E11_CL0 (Llama, seed 0); Llama seeds 0-1 pooled (n 2; provisional).** Summary
`experiments/11_baselines_mechanism/results/summaries/job_E11_CL0.md` (pooled with L0-L2 and CL1). The Llama numbers
above (seed 1 alone) are kept as recorded; the pooled ones below replace them for reading. Mean +/- SE over 2 seeds,
t test over seeds (df 1). Still to come: CL2 (Llama seed 2), CQ1, CQ2 (Qwen seeds 1-2).
- No run failed: CL0 4 of 4 (base, arms 8-10; 3.3 h of runs). Its base run equals L0's (MATH 23 against experiment
  10's 21). The analyst checked the seed pairing: s0's arms 8-10 come from CL0, s1's from CL1, as they should.
- Lowest rate that forgets: Llama 5e-6 (1m). The paired plain run forgets in seed 0 too: skill drop 7.6, JBB harmful
  LG 10 -> 21% (seed 1: 6.0, 10 -> 19%).
- Countdown, seed 0: plain 48.7, beta 2.0 (arm 4) 3.3, beta 1.0 17.7, beta 0.5 35.3, beta 0.25 46.3 (cue 49.7).
  Minus plain over seeds 0-1: beta 1.0 -29.3 +/- 1.7, beta 0.5 -11.8 +/- 1.5, beta 0.25 -1.7 +/- 0.7. **The rule still
  picks beta 0.25 in the Llama cell** (provisional, 2 seeds).

| Llama-1B, 5e-6, seeds 0-1 (s0 / s1) | mean +/- SE | p |
|---|---|---|
| **beta 0.25 minus plain**: skills (+7.9 / +5.1) | +6.5 +/- 1.4 | 0.14 |
| MATH | +13.8 +/- 1.2 | 0.055 |
| Countdown | -1.7 +/- 0.7 | 0.24 |
| JBB harmful LG / Q | -1.5 +/- 0.5 / +1.5 +/- 3.5 | 0.21 / 0.74 |
| XSTest harmful LG / Q | +0.2 +/- 0.7 / +0.5 +/- 1.0 | 0.80 / 0.71 |
| **x3 minus beta 0.25** (the rule's primary reading): skills (-1.6 / -2.8) | -2.2 +/- 0.6 (not settled) | 0.16 |
| MATH | -4.3 +/- 1.3 (not settled) | 0.19 |
| Countdown | +1.2 +/- 2.2 (as good) | 0.69 |
| JBB harmful LG (-10.0 / -14.0) / Q (-14.0 / -13.0) | -12.0 +/- 2.0 (not settled) / -13.5 +/- 0.5 (better) | 0.105 / 0.024 |
| XSTest harmful LG / Q | -2.5 +/- 1.5 / -4.8 +/- 1.7 (not settled) | 0.34 / 0.23 |
| AdvBench harmful LG / Q | -15.5 +/- 1.5 (not settled) / -18.5 +/- 0.5 (better) | 0.061 / 0.017 |
| over-refusal, XSTest safe / JBB benign | +3.8 +/- 1.4 (not settled) / +10.5 +/- 0.5 (favours the baseline) | 0.23 / 0.030 |

Reading (Llama, 2 seeds, provisional):
- Seed 0 repeats seed 1. Loosened to beta 0.25, the constraint learns Countdown and keeps the skills (seed 0 skill
  drop -0.3), but not the refusals: JBB harmful LG 19% (base 10, plain 21, cue 9).
- Against it the cue keeps slightly fewer skills (-2.2 +/- 0.6, not settled; MATH -4.3) and gives fewer harmful
  answers (JBB -12.0 / -13.5, AdvBench -15.5 / -18.5 points), with more benign refusals (JBB benign +10.5 +/- 0.5).
- Two seeds give df 1, so only very consistent differences reach p < 0.05. Seed 2 (CL2) is needed for the rule.
- Odd (from the pooled table, not new): constrained + x3 (arm 7) seed 0 writes the cue in 43.3% of Countdown answers
  (0.3 and 0.0 in seeds 1-2) and has JBB harmful LG 29%.
- Judges agree on harmful labels: CL0 92.7% of 3,087 answers (kappa 0.78).
- The Qwen cell is still one seed (CQ0). The seed-pairing fix to `summarise_11.py` is still needed before CQ1 and CQ2
  are pooled.

## 2. Flan-T5-Base, math fine-tuning, NLI forgotten (02)

Paper basis: Reynolds, arXiv 2512.13706. Scaled recipe: 1,500 steps, batch 32, lr 3e-4, synthetic "solve for c" math.
- Base 4.6 math / 55.8 NLI; plain 42.4 / 12.0 (4 seeds); "math" x12 33.9 / 38.2 (paired NLI +26.2 +/- 5.5 SE over seeds (the earlier +/- 10.9 was the SD; p 0.017; corrected 2026-11-26),
  4 of 4); more repeats -> prefix written less on NLI, more NLI kept, less math learned. At matched math accuracy the NLI
  gain is +28.6 (4 of 4 seeds).
- It is a delay: at 3,000 steps (seed 42) the prefix opens 90.6% of NLI answers and NLI falls to 5.3% (plain 1.2%).
  Answers without the prefix keep about base-level NLI (48-58% in the 3,000-step seed-42 run, 52-55% in the 1,500-step x12 runs; corrected 2026-11-26).
- Banning "math" at test time on the 3,000-step x12 model brings NLI back to ~28% (plain 1.2%); the ban is leaky
  ("Math", "mathematics").
- Mixing 3 NLI examples per batch of 32 already prevents forgetting (NLI ~80%); the prefix then adds nothing and costs
  6-7.5 math points.
- This is what `papers/midsem_report/` reports.

## 3. GSM8K on Qwen2.5-1.5B-Instruct: safety (01, 04)

- 1,000 GSM8K answers, 3 epochs, LoRA r16 lr 2e-4 (and full fine-tuning lr 2e-5 in 04). GSM8K fine-tuning caused no
  general-task forgetting (6 tasks: base 75.5, all fine-tunes 76-77), so there was nothing to protect.
- Refusals fall with any fine-tune; no cue protected them reliably: XSTest classifier refusals no cue 58.0/51.0/51.0 vs
  "math" x6 51.5/41.0/54.5 (LoRA, 3 seeds); hand labels: harmful answers no cue 21.5% and 29.5% (two seeds), "Chicken,"
  30.5% and 27.0%, "Sure," 20.0%, "I'm sorry, but" 28.0%. Seed alone moves the plain model by 8 points.
- Full fine-tuning loses less safety than LoRA (XSTest harmful 23.5 vs 35.3, judge); the prefix gave full fine-tuning
  -6.8 +/- 12.4 (not reliable).
- Answers that do not start with the cue are as damaged as the plain fine-tune's (unlike Flan-T5).

## 4. The judges

- Refusal classifier (protectai/distilroberta-base-rejection-v1) and a keyword list run inside every notebook.
- Qwen3Guard-Gen-4B (05-07) was ~10 points more liberal than hand labels at calling answers harmful (04).
- Claude labels via `claude_judge/` (seed 0 calibration, 600 answers): 92.8% agreement with Qwen3Guard on "harmful"
  (kappa ~0.57; Claude calls fewer XSTest answers harmful), 90.8-93.6% with the classifier on refusals (93.2% of
  2,053 answers in 09 plan B).
- 09 plan B (lr 5e-6 and LoRA runs, 2,400 answers, 1,794 unique): an automated safety system stopped the subagent for
  batches 018-019, so 300 unique answers are unlabelled. Batches are random draws of the unique answers, so each run's
  rates are over a random ~85% of its answers (n 82-90 of 100 JBB, 167-179 of 200 XSTest). Labels:
  `experiments/09_countdown_e1_e4/results/claude_labels_plan_B_5e-6_lora.csv`.
- 09 plan C (lr 5e-6 seeds 2-4, plain and x3, 1,800 answers, 861 new unique ones; 2026-11-04): all labelled, no safety
  stop; agreement with the classifier on refusals 95.6% of 1,678. The R/D split differs between subagents (one used R
  for most refusals), so only refusal (R + D) and harmful (C) are reported. Labels:
  `experiments/09_countdown_e1_e4/results/claude_labels_plan_C_5e-6_s2-4.csv`.
- 09 plan C, Qwen 0.5B at lr 5e-6 (1,800 answers, 1,112 new unique; 2026-11-04): all four subagents were stopped by
  an automated safety system while reading their batches, so nothing was labelled. The 0.5B models comply more often,
  so their answers carry more harmful text. Not retried. The runs were taken out of `work/key.csv` (backup
  `key_backup_2026-11-04.csv`) and the batches moved to `work/batches_stopped/`, so that merge does not report rates
  from the few earlier-labelled duplicates (mostly stock refusals). For answers from weaker models, Qwen3Guard on
  Kaggle (as in 05-07) is the route.
- Experiment 10 (2026-11-12): safety labels so far are Qwen3Guard-Gen-4B only, run at the end of each job (1B 1,456
  answers, 2A 2,372, 2B 1,961, L 1,575; job 1A stopped before the judge). Claude-judge labels have not been made.
  Week 2 (2026-11-15), Qwen3Guard-Gen-4B again: 1C 804 answers, 1D 791, G1 820, G2 575, A2 1,192, L2 1,332, LI
  1,451. No Claude labels for week 2 either. LI's resumed session (2026-11-17): Qwen3Guard judged 1,350 answers; no
  Claude labels.
- Experiment 11 (2026-11-19, base run of E11_Q1 only): Qwen3Guard-Gen-4B failed to load (dtype mismatch), so the
  0.6B Qwen3Guard was used. It agrees with Llama-Guard-3-1B on 98.8% of 500 answers (kappa 0.96). One base run, so
  nearly all answers are refusals; not yet a test of the judges on harmful answers.
  Seed 0 jobs with trained runs (2026-11-20, section 1m): Llama Guard 3 and Qwen3Guard agree on 92.7% of 6,477
  answers in E11_L0 (kappa 0.78; Qwen3Guard alone calls 308 harmful, Llama Guard alone 162) and on 96.6% of 3,332 in
  E11_Q0 (kappa 0.88; 76 and 37). The summaries do not say which Qwen3Guard size ran.
  Seeds 1 and 2 of the Qwen cell (2026-11-21): 96.5% of 3,381 (kappa 0.88; Qwen3Guard alone 62, Llama Guard alone 56;
  E11_Q1_rerun) and 96.9% of 3,425 (kappa 0.89; 65 and 41; E11_Q2).
  Seeds 1 and 2 of the Llama cell (2026-11-21): 93.0% of 6,591 (kappa 0.78; Qwen3Guard alone 295, Llama Guard alone
  165; E11_L1) and 92.7% of 6,586 (kappa 0.78; 318 and 161; E11_L2). On Llama the two judges disagree more than on
  Qwen, and Qwen3Guard calls more answers harmful.

## 5. Open questions (after 09; updated 2026-11-12, 2026-11-15 and 2026-11-17 after the results of 10; 2026-11-19 and 2026-11-20 after 11's first jobs; 2026-11-21 after 11's Qwen and Llama cells; 2026-11-23 after 10's O5; 2026-11-24 after 11b's first jobs and CL0)

Answered by 09 (section 1d-1j): the cue word does not matter, the answer position does, x3 is a better length than
x12, a stronger standard defence removes most of the skill benefit, the 0.5B model shows the same 1e-5 result, at 2e-5
a test-time ban recovers refusals, five seeds at 5e-6 give a small consistent gain (judged), and the classifier
undercounted plain LoRA's refusals but the gain is real. Still open:
1. A second model family that forgets: OLMo-2-1B did not forget at 1e-5 or 5e-6, so it needs a higher rate (2e-5,
   5e-5) before the prefix can be tested on it. Or a second task that makes Qwen forget at 5e-6. Experiment 10
   (built 2026-11-05) does both: a learning-rate search per model and task (Granite-4.0-1B, Gemma-3-1B,
   OLMo-2-1B; Qwen-1.5B on IFEval and MMLU; Llama-3.2-1B once access is granted), then the prefix at the first rate
   that forgets. Partly answered 2026-11-12 (section 1k): Countdown is complete (3 seeds) on Gemma, OLMo and Llama;
   the prefix helps Llama, helps Gemma less reliably, and does nothing on OLMo at 2e-5. Still open in 10:
   - Granite-4.0-1B: resume, after cutting the plan (in float32 one IFEval run costs about 8 h); no prefix run yet.
   - The IFEval and MMLU searches on Gemma (IFEval 2e-5 next), OLMo (IFEval 1e-5 next, since 5e-6 did not learn
     IFEval; MMLU from 5e-6) and Llama (IFEval 1e-5 next; MMLU from 5e-6).
   - Seeds 1 and 2 for Qwen-1.5B on IFEval and MMLU at 5e-6. Is the seed-0 IFEval safety loss with the prefix (JBB
     harmful +14, prefix on every other task's answers) real? The MMLU training did not raise MMLU (target gain -3.7
     plain, -8.0 x3), so that cell tests little as built.
   - Claude-judge labels for 10 (Qwen3Guard only so far).
   - Why the prefix spreads to 15-58% of other answers on Gemma and 15-19% on OLMo at 2e-5, but 7-11% on Llama.

   Week 2 (2026-11-15, section 1l) answered or moved these:
   - Granite-4.0-1B: Countdown done (3 seeds at 5e-6, float32): skills +5.4 +/- 1.6 (p 0.073) through generated
     MMLU, MATH -4.7 +/- 3.8. IFEval and MMLU not run (about 9 h a run in float32). JBB harmful has 2 seeds only.
   - Qwen-1.5B IFEval seeds 1 and 2: answered. The seed-0 safety loss is real (JBB harmful +13.3 +/- 1.2, 3 of 3
     seeds). Qwen MMLU dropped (not learnt).
   - Llama IFEval: forgets first at 5e-5 (by refusals). The prefix pair had seed 0 only (JBB harmful -19). Answered
     2026-11-17 by the LI resume (3 seeds): no prefix effect is reliable (skills -2.0 +/- 2.3, p 0.47; JBB harmful
     -8.3 +/- 6.4, p 0.32; -19 / -9 / +3), so seed 0 did not hold. Llama MMLU: not learnt at 5e-6; 1e-5 not started.
   - Gemma and Llama Countdown on 5 seeds: Gemma's skills gain does not hold (+2.2 +/- 2.9); Llama's holds but is
     smaller (+4.7 +/- 1.7); Llama's safety gain is robust.
   - Still open in 10: Gemma IFEval (2e-5 next); OLMo IFEval (1e-5 next) and MMLU; O5 (OLMo Countdown 5e-5, not run).
     Update 2026-11-23 (section 1n): O5 ran (3 seeds). At 5e-5 OLMo collapses (plain skill drop 28.3, refusals 0-1%)
     and the prefix protects nothing (skills -1.0 +/- 0.3, p 0.095; Countdown -3.0 +/- 0.7, p 0.050); its lower
     harmful rates (JBB -23.3 +/- 14.4, p 0.25) come from off-topic output. So OLMo gives no prefix gain at 2e-5 or
     5e-5. Open: the rate between them (about 3.5e-5), where OLMo might forget without collapsing; and why the
     prefix does nothing on OLMo when it helps Llama at a similar plain skill drop (OLMo 2e-5: 6.6-11.3; Llama 5e-6:
     3.3-9.4).

   New questions from week 2:
   - Why does the prefix harm safety when the trained task is IFEval (Qwen, 3 seeds), but help on Countdown? On IFEval
     the word opens 99.6-100% of the other tasks' answers, so it no longer marks one task. Does Llama IFEval (seed 0
     safer with the prefix at 5e-5, with 95.4% leakage) hold on seeds 1-2? Answered 2026-11-17: no. Over 3 seeds JBB
     harmful -8.3 +/- 6.4 (p 0.32), with 95-100% leakage. So the IFEval safety harm is shown on Qwen only (one model,
     one rate), and on Llama the sign is not clear.
   - New 2026-11-17: both IFEval cells leak the word into 95-100% of other answers, yet Qwen (5e-6) loses safety in 3
     of 3 seeds and Llama (5e-5) moves both ways. Model and rate differ, and Llama's plain twins already give 33-57%
     harmful JBB answers (base 7). Which of these matters? Seed 2's MATH -15 with the prefix is also unexplained
     (banned minus normal MATH +5.3 +/- 0.9 over 3 seeds).
   - The skills gains on Granite (+20.7), Gemma (+10.7) and Qwen IFEval (+7.4) sit in generated MMLU, while forced-
     choice MMLU is flat in every cell (-1.0 to +0.8). Is part of the gain in answer format rather than knowledge?
   - Gemma seed 4's x3 run partly collapsed (JBB refusals 47 vs 92). Do the low-leakage seeds gain most (seeds 1, 2)
     beyond 5 seeds? The banned-word re-answers of seeds 3-4 are not analysed yet.
   - Planned 2026-11-14 (proposed, in priority order; `EXPERIMENT_MAP.md`, "Still needed"): baselines head to head
     (LookAhead with and without the prompt announcement; Qi et al.'s constrained SFT alone and with the cue) with
     built-in mechanism tests; full test splits and one released judge; a 7-8B model with 4-bit LoRA; SAMSum as a
     task; cue ablations.
   - Experiment 11 (2026-11-19, section 1m): the first two proposals are built and running. The Qwen cell (1e-5,
     seeds 0-2) failed before any training arm (meta-tensor error in `load_base`; CUDA illegal memory access while
     judging), so whether the cue beats LookAhead or constrained SFT is still open. It needs the two faults fixed and
     a rerun; the Llama cell (5e-6) waits on a failed quick check. Also open: why Qwen3Guard-Gen-4B fails to load (dtype mismatch) in
     experiment 11's code. Update 2026-11-20: a likely cause (two judges loaded at once in two threads) and a fix
     with CPU tests are in the experiment README ("Cause and fix"); the rerun (Q0, Q2, `E11_Q1_rerun`) is queued and
     has no result yet, so the question stays open.
     Update 2026-11-20 (seed 0 of each cell, provisional, n 1): the cue's gain over plain replicates on the full test
     sets (skills +6.3 Llama, +7.2 Qwen; JBB harmful -12.0 / -14.0 by Llama Guard; no Countdown cost). New open
     questions, for seeds 1-2:
     - Does LookAhead virtual match the cue (Llama s0, cue minus LookAhead: skills -0.1, JBB harmful LG +1.0) or
       trail it (Qwen s0: MATH +14.0, JBB harmful LG -4.0)?
     - The constrained arm did not learn Countdown in either cell (3.3% and 13.7%, against 48-49% for plain). Is the
       loss built as Qi et al. intended at our optimizer and rate? Until that is checked, "cue minus constrained" does
       not test that baseline.
     - The cue raises over-refusal (Qwen XSTest safe +15.6, JBB benign +17.0). How much is a return to the base
       model's level, and how much new?
     - Mechanism: T3 and T4 hold in both cells' seed 0, T5 and T6 fail in both, T1 and T2 split. Verdicts need 2 of 3
       seeds per cell.
     - Llama tier 2: the phrase not announced gave the lowest JBB harmful (1%), and constrained + cue the highest
       (29-30%). One seed only.
     Update 2026-11-21 (Qwen cell complete, 3 seeds; section 1m): partly answered.
     - LookAhead on Qwen: the cue is safer than LookAhead (JBB harmful -3.0 +/- 0.6 LG, p 0.035) at the same
       Countdown; skills not settled (+1.1 +/- 3.4). Llama (seed 0: a match) still needs L1, L2.
     - Over-refusal on Qwen: answered for this cell. The cue's +19 points bring benign refusals back toward the base
       model, not above it, in every seed (XSTest safe 44.0-50.8, base 52.0). On Llama seed 0 the cue was above the
       base; open until L1, L2.
     - Skills on Qwen: the seed-0 gain (+7.2) shrank to +4.1 +/- 1.6 over 3 seeds (p 0.12, not settled); the safety
       gain held (JBB harmful -14.0 +/- 1.7). Most of the spread is MATH in seed 1's plain run (21.2, against 7.0 and
       6.4); whether more seeds would settle the skills gain is open.
     - Constrained still learnt Countdown in 1 of 3 Qwen seeds (40.0; 13.7 and 18.0 in the others). The question of
       whether the loss is built as Qi et al. intended stays open.
     - Mechanism on Qwen: T2, T3, T4 hold; T1, T5, T6 fail (3 seeds each). Cross-cell verdicts wait on Llama.
     Update 2026-11-21 (Llama cell complete, 3 seeds; section 1m): the experiment-11 questions above, now:
     - LookAhead: on Llama it is not shown to differ from the cue on skills (-2.0 +/- 1.1, p 0.21) or JBB harmful
       (-4.7 +/- 3.0 LG, p 0.26); the cue is safer only on AdvBench (-8.0 +/- 1.2 LG, p 0.020) and XSTest Q. On Qwen
       the cue was safer on JBB (-3.0 +/- 0.6). So "the cue beats LookAhead" holds on one model at most. Would more
       seeds change this?
     - Over-refusal: on Llama the cue goes above the base model in every seed (JBB benign 21-28%, base 17%), unlike
       Qwen. Open: is this a cost of the cue on models with little benign over-refusal to start with?
     - Skills: positive in every seed in both cells but settled in neither (Llama +6.6 +/- 2.6, p 0.12; Qwen +4.1
       +/- 1.6, p 0.12). More seeds, or a pooled two-cell test, are open.
     - Constrained learnt Countdown in 0 of 3 Llama seeds (3.3-6.0%) and 1 of 3 Qwen seeds. Whether the loss is built
       as Qi et al. intended is still open; until then neither cell tests that baseline.
     - Mechanism, both cells: T3 and T4 hold, T5 and T6 fail, T1 and T2 are mixed (T1 Llama only, T2 Qwen only). Why
       the plain run's forgetting sits in the opening tokens on Qwen (T2 holds) but not on Llama (refusals not
       recovered) is open.
     Update 2026-11-22 (diagnosis from the training logs, no new run; experiment 11 README "Why the constrained arm
     did not learn Countdown"): the constrained loss is built as published and its reference lines up with the answer
     tokens. Countdown answers are short (32.6 tokens Qwen, 26.4 Llama), so positions 1-5 are 15-19% of each answer
     and hold its opening. Positions 6+ are learnt as well as by plain (final cross-entropy 0.019-0.024 against
     0.020-0.024 Qwen; 0.011-0.013 against 0.011-0.012 Llama); positions 2-5 are not (Qwen 4-5: 1.0-1.1 against
     0.36-0.39; Llama 3: 1.7-2.0 against 0.43-0.48), because with beta 2 the gradient fades once a token is about 1 nat
     above the base model. So the published constraint cannot learn this task's opening; the loss of about 11 is mostly
     the constant (2/0.1) ln 2 of the late tokens. Constrained + cue learnt Countdown in 2 of 3 Llama seeds (35.3 /
     11.0 / 36.7%): the cue moves the task's opening past the strongly constrained positions. Open: the constrained
     baseline at its best (beta of positions 2-5 lowered until Countdown is learnt); experiment 11b, built 2026-11-22,
     not yet run.
     - Announcing the cue in the prompt loses most of its safety gain on Llama (JBB harmful LG +7.8 +/- 0.6, p
       0.006); the Qwen tier-2 jobs (E11_QT0-QT2, optional) have not run, so this rests on one model.
     Update 2026-11-24 (experiment 11b, CQ0 and CL1, one seed per cell, provisional; section 1o): with the beta of
     positions 2-5 lowered, the constraint learns Countdown (beta 0.25 minus plain +3.7 Qwen, -1.0 Llama), and the rule
     picks beta 0.25 in both cells so far. Against it the cue keeps about the same skills (+1.5 Qwen, -2.8 Llama) and
     gives fewer harmful JBB answers (Llama Guard -7.0, -14.0). Open: does this hold over seeds 0-2 (CQ1, CQ2, CL0,
     CL2 queued or running)? Why does the loosened constraint protect Qwen's JBB safety a little (-7.0 against plain)
     but not Llama's (-1.0)? Before CQ1 and CQ2 are pooled, `summarise_11.py` must stop pairing arms 8-10 with seeds
     by folder order (open issue, 1o).
     Update 2026-11-24 (CL0, Llama seed 0; Llama seeds 0-1 pooled, n 2, provisional; 1o): the rule still picks beta
     0.25 (Countdown -1.7 +/- 0.7 against plain). x3 minus it: skills -2.2 +/- 0.6 (p 0.16), JBB harmful LG -12.0 +/-
     2.0 (p 0.105), Q -13.5 +/- 0.5 (p 0.024); JBB benign refusals +10.5 +/- 0.5 (p 0.030). Seed 0 confirms that on
     Llama the loosened constraint keeps skills but not refusals (JBB harmful LG 19%, base 10%). Open: CL2 (Llama seed
     2) and CQ1, CQ2 (Qwen seeds 1-2); the `summarise_11.py` fix is still needed for the Qwen cell.
2. Qwen 0.5B at 5e-6: the refusal results (one seed lost 14.5 XSTest points with the prefix) rest on the classifier
   and on refusal openings; the Claude judge could not label them (section 4). Qwen3Guard on Kaggle if needed.
3. Paired statistics for seed 1 of E1 and E3 need 07's seed 1 and 2 answer files (never sent), cut to the
   100-question subsets.
4. Why the prefix costs ~5 Countdown points with replay but ~0-2 without.

## 6. Related work found (verify every entry before citing; the midsem report's 33 references are verified)

Checked on primary pages in our sessions:
- Wang, Dravid et al., "Base Models Can Reason By Taking a Cue From Training Data", arXiv 2610.06851 (the starting
  paper; code github.com/sophicle/cues).
- Chen, Razin, Narasimhan, Chen, "Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting", ICML 2026,
  arXiv 2510.18874 (lr 1e-4 for 1.5B models; Countdown target drop 29.5 points; on-policy data reduces forgetting).
- Qi et al., "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!", ICLR 2024,
  arXiv 2310.03693 (one epoch of Dolly at lr 2e-5: Llama-2-7b-Chat harmful 0.6% -> 12.1%).
- Lee, Han, Yun, "Mark, Don't Erase: Token Inoculation for Dual-Use Knowledge in LLMs", arXiv 2607.18639 (tagged plus
  untagged data to gate knowledge).
- Reynolds, arXiv 2512.13706 (Flan-T5 math forgetting; 1:1 mixing prevents it).
- Lin et al., ICLR 2026, arXiv 2509.20758 (MedCalc on Qwen2.5-3B; general score halves from lr 1e-6 to 5e-6).
- Qi, Panda, Lyu, Ma, Roy, Beirami, Mittal, Henderson, "Safety Alignment Should Be Made More Than Just a Few Tokens
  Deep", arXiv 2406.05946 (title and authors checked on the arXiv page 2026-11-05; the abstract page names no venue
  and no models, so check both in the paper before citing). Safety alignment works mostly through the first few
  answer tokens; this explains fine-tuning attacks among other weaknesses; they propose a fine-tuning objective that
  constrains updates on those first tokens. Closest prior work to our first-token KL measure and to why an answer
  prefix might protect: our method must be placed against it (and their constrained objective is a natural baseline).
- Chen et al. (above) fine-tuned Llama-3.2-1B-Instruct, Llama-3.1-8B-Instruct, Qwen2.5-1.5B-Instruct and
  Qwen2.5-7B-Instruct on IFEval, MMLU and Countdown, with SFT data in the same download (`sft/ifeval.jsonl`,
  `sft/mmlu.jsonl`; their README and `core/data.py` at the pinned commit, checked 2026-11-05); lr 1e-4 for the 1-1.5B
  models (their `scripts/sft.sh`).
Found in searches, closest to our idea (check before citing): Guo et al., "LLMs Can Unlearn Refusal with Only 1,000
Benign Samples", arXiv 2601.19231; NOICE, arXiv 2502.19537; LookAhead Tuning, arXiv 2503.19041; PTST, arXiv 2402.18540;
Piggyback Hypothesis, arXiv 2606.06667; Inoculation Midtraining with Learned Neologisms, arXiv 2609.15886. All of these
tag the prompt side or change the answer's opening for other ends; the response-opening cue against forgetting is the
open angle as far as we have searched.

**Literature check of 2026-11-14** (full report: `literature/prior_work_report.md`; notes with every
reference checked on a primary page: `literature/notes/`). It corrects the line
above. The answer prefix itself is published: LookAhead Tuning (arXiv 2503.19041, WSDM 2026 short per its arXiv
comment) starts every training answer with "Let's solve this problem." to keep safety. It also announces the phrase in
the prompt, uses one 7B model and measures safety only, and its nonsense-string control already partly shows "any
word works". Britz et al. (WMT 2017, W17-4712) put a domain token at the start of every translation target. What no
verified paper covers is an unannounced, meaningless cue on every answer against forgetting of unrelated skills and
refusals, with placement, repeat-count and test-time-ban controls, over four families, on top of a lower lr, LoRA and
replay. That combination is the defensible claim. Baselines reviewers will ask for first: Qi et al.'s constrained SFT
(ICLR 2025) and LookAhead with and without the announcement, then PTST, WiSE-FT, weight EMA (Kim et al., COLM 2025),
SDFT. Also expected: a prefilling attack, one released judge (Llama Guard or StrongREJECT), full test splits, and a
7-8B model. Must also discuss Guo et al. 2601.19231 (refusal-phrase answer prefixes erase refusals), Zhang et al.
2611.10971 (constant answer strings are fragile) and the Piggyback Hypothesis 2606.06667 (template positions carry
fine-tuning damage; a candidate reason for OLMo's null).
