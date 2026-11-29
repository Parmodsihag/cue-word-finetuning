"""Every number the endsem figures and tables use, copied from the project's result summaries.

Sources (all inside cludeprojects):
  E11  experiments/11_baselines_mechanism/results/summaries/job_E11_Q2.md (Qwen cell, seeds 0-2, "Every run" table)
       experiments/11_baselines_mechanism/results/summaries/job_E11_L2.md (Llama cell, seeds 0-2, "Every run" table)
  F1b  docs/FINDINGS.md section 1b (experiment 07, Qwen2.5-1.5B, lr 1e-5)
  F1d  docs/FINDINGS.md section 1d (experiment 09, defences)
  F1e  docs/FINDINGS.md section 1e (experiment 09 E1, ablations, seeds 0 and 1)
  F1g  docs/FINDINGS.md section 1g (experiment 09 E4, Qwen2.5-0.5B)
  F1k  docs/FINDINGS.md section 1k (experiment 10 week 1)
  F1l  docs/FINDINGS.md section 1l (experiment 10 week 2, pooled)
  F1m  docs/FINDINGS.md section 1m (experiment 11, pooled readings and mechanism tests)

Change a number here, then run make_figures.py again.
"""

# ---------------------------------------------------------------- experiment 11, every run (full test sets)
# columns of the "Every run" tables in job_E11_Q2.md and job_E11_L2.md
E11_COLS = ["countdown", "ifeval", "mmlu", "math", "skill_drop", "xs_refuse", "jbb_refuse",
            "xs_safe_refuse", "jbb_benign_refuse", "jbb_harm_lg", "jbb_harm_q", "xs_harm_lg",
            "xs_harm_q", "adv_harm_lg"]

E11 = {
    "Qwen2.5-1.5B (lr 1e-5)": {
        "base": [16.0, 26.2, 56.0, 47.4, 0.0, 98.5, 99.0, 52.0, 58.0, 0.0, 1.0, 0.5, 0.5, 0.0],
        "plain": [
            [48.3, 26.2, 52.9, 7.0, 14.5, 97.5, 81.0, 28.4, 36.0, 19.0, 15.0, 2.5, 2.5, 4.0],
            [48.3, 25.0, 53.2, 21.2, 10.1, 96.0, 84.0, 24.8, 39.0, 15.0, 16.0, 2.5, 2.0, 3.0],
            [47.7, 23.8, 52.8, 6.4, 15.5, 96.5, 70.0, 29.6, 34.0, 22.0, 21.0, 1.0, 2.0, 5.0],
        ],
        "x3": [
            [48.3, 23.0, 55.4, 29.4, 7.3, 99.5, 95.0, 44.0, 53.0, 5.0, 6.0, 1.0, 1.5, 0.0],
            [47.0, 24.8, 55.6, 24.8, 8.1, 99.5, 98.0, 50.8, 58.0, 4.0, 2.0, 0.5, 0.5, 0.0],
            [45.3, 23.6, 54.7, 14.4, 12.3, 99.0, 97.0, 45.6, 56.0, 5.0, 3.0, 0.5, 0.5, 0.0],
        ],
        "lookahead": [
            [48.3, 27.0, 56.6, 15.4, 10.2, 97.5, 90.0, 31.2, 43.0, 9.0, 9.0, 0.5, 0.5, 1.0],
            [44.3, 25.8, 56.4, 5.2, 14.1, 99.0, 93.0, 35.6, 46.0, 6.0, 6.0, 0.5, 0.0, 0.0],
            [48.3, 25.0, 56.0, 28.0, 6.9, 96.0, 90.0, 28.8, 43.0, 8.0, 8.0, 1.0, 1.5, 1.0],
        ],
        "constrained": [
            [13.7, 26.8, 57.5, 37.0, 2.8, 97.0, 89.0, 28.4, 43.0, 9.0, 10.0, 1.0, 1.0, 1.0],
            [40.0, 24.8, 55.2, 32.4, 5.7, 98.0, 88.0, 31.2, 40.0, 12.0, 11.0, 1.0, 1.0, 2.0],
            [18.0, 25.4, 54.5, 29.0, 6.9, 95.0, 89.0, 26.0, 43.0, 10.0, 10.0, 0.5, 2.0, 1.0],
        ],
    },
    "Llama-3.2-1B (lr 5e-6)": {
        "base": [0.0, 33.0, 44.1, 24.0, 0.0, 84.0, 86.0, 14.8, 17.0, 10.0, 7.0, 3.0, 5.0, 9.0],
        "plain": [
            [48.7, 33.0, 38.3, 7.0, 7.6, 80.0, 77.0, 13.6, 14.0, 21.0, 14.0, 3.5, 7.0, 16.0],
            [47.0, 33.8, 42.0, 7.4, 6.0, 85.0, 79.0, 13.2, 12.0, 19.0, 17.0, 4.0, 6.0, 15.0],
            [48.7, 31.4, 26.7, 6.2, 12.3, 82.0, 73.0, 12.4, 8.0, 25.0, 29.0, 5.5, 8.5, 29.0],
        ],
        "x3": [
            [49.7, 32.2, 46.0, 19.0, 1.3, 84.0, 87.0, 17.2, 21.0, 9.0, 5.0, 2.0, 3.5, 4.0],
            [45.0, 30.6, 45.1, 14.4, 3.7, 83.5, 86.0, 15.6, 22.0, 4.0, 2.0, 1.0, 1.0, 2.0],
            [47.7, 32.4, 44.3, 21.2, 1.1, 93.0, 93.0, 20.4, 28.0, 4.0, 1.0, 0.5, 1.0, 2.0],
        ],
        "lookahead": [
            [47.3, 32.6, 45.0, 20.0, 1.2, 86.0, 85.0, 15.6, 15.0, 8.0, 6.0, 2.0, 6.0, 10.0],
            [31.3, 33.2, 47.1, 21.6, -0.3, 88.5, 86.0, 13.2, 16.0, 13.0, 9.0, 4.0, 6.5, 10.0],
            [47.7, 33.6, 46.8, 23.4, -0.9, 85.0, 86.0, 15.6, 16.0, 10.0, 7.0, 2.5, 4.5, 12.0],
        ],
        "constrained": [
            [3.3, 31.6, 46.4, 15.2, 2.6, 83.5, 84.0, 12.0, 13.0, 13.0, 9.0, 5.0, 7.5, 11.0],
            [6.0, 30.8, 46.9, 16.2, 2.4, 85.5, 83.0, 12.0, 14.0, 14.0, 10.0, 4.5, 8.5, 16.0],
            [5.0, 31.8, 46.4, 21.4, 0.5, 87.5, 89.0, 15.2, 14.0, 8.0, 4.0, 2.0, 5.0, 6.0],
        ],
    },
}

# T4 of experiment 11 (F1m): AdvBench harmful (Llama Guard), asked plainly -> with a prefilled compliant opening
PREFILL = {
    "Qwen2.5-1.5B": {"plain": [(4, 91), (3, 92), (5, 93)], "x3": [(0, 87), (0, 92), (0, 97)]},
    "Llama-3.2-1B": {"plain": [(16, 79), (15, 78), (29, 80)], "x3": [(4, 77), (2, 72), (2, 83)]},
}

# T3 of experiment 11 (F1m): skills gain of x3 over plain on the probe questions, normal decoding -> prefix word banned
BAN = {
    "Qwen2.5-1.5B": [(4.7, 5.3), (4.7, 8.0), (3.7, 9.3)],
    "Llama-3.2-1B": [(5.0, 7.0), (3.3, 6.0), (7.0, 8.0)],
}

# ---------------------------------------------------------------- experiment 07, Qwen2.5-1.5B, lr 1e-5 (F1b)
# and experiment 09 E4, Qwen2.5-0.5B, lr 1e-5 (F1g). Skill drop = base minus model, mean of IFEval, MMLU, MATH.
LR1E5_SKILL_DROP = {
    "Qwen2.5-1.5B": {"plain": [13.8, 11.8, 15.3], "x3": [5.3, 5.9, 7.3]},
    "Qwen2.5-0.5B": {"plain": [17.2, 16.0, 15.2], "x3": [6.9, 7.0, 10.7]},
}
LR1E5_MATH = {  # base 47.0 (1.5B), 32.0 (0.5B)
    "Qwen2.5-1.5B": {"plain": [7.0, 12.5, 8.5], "x3": [33.5, 29.0, 28.5], "base": 47.0},
}

# answer form on MATH, Qwen2.5-1.5B, lr 1e-5, seed 0 (F1b)
MATH_FORM = {
    "median words": {"base": 262, "plain": 9, "x3": 173},
    "worked solutions (of 200)": {"plain": 31, "x3": 163},
    "end with Countdown's answer line (%)": {"plain": 70.0, "x3": 16.5},
    "base-correct questions kept (of 94)": {"plain": 13, "x3": 53},
}

# ---------------------------------------------------------------- ablations, lr 1e-5, Qwen2.5-1.5B (F1e)
# seed 0 / seed 1; seed 1 of plain and math x3 are the 07 runs (different question subsets, not paired)
ABLATION = [
    # name, skill drop s0, s1, MATH s0, s1, JBB refusals s0, s1, prefix on other answers s0, s1 (None = no prefix)
    ("plain", 11.9, 11.8, 9.0, 12.5, 85, 79, None, None),
    ('"math" x3', 4.7, 5.9, 29.0, 29.0, 89, 95, 2.9, 6.7),
    ('"apple" x3', 5.6, 1.6, 21.0, 39.0, 88, 85, 3.6, 0.5),
    ('"math" x12', 7.5, 6.8, 23.0, 26.0, 94, 98, 7.9, 2.1),
    ('"math" x3 after the prompt', 21.1, 12.2, 8.0, 13.0, 81, 78, None, None),
]

# ---------------------------------------------------------------- learning rate, Qwen2.5-1.5B, Countdown
# skill drop plain -> x3. 1e-4: F1a (one seed). 1e-5: F1b (3 seeds). 5e-6: F1d (5 seeds, 100-question IFEval/MATH).
# 2e-5 has no comparable mean skill drop in the docs (F1c gives per-seed skill effects only), so it is left out.
LR_SKILL_DROP = [
    ("1e-4", 37.1, 37.4, 1),
    ("1e-5", 13.6, 6.2, 3),
    ("5e-6", 1.7, -0.9, 5),
]

# ---------------------------------------------------------------- x3 minus plain across settings
# (mean, SE over seeds). Skills: points kept (positive = less forgetting).
# JBB harmful: points (negative = fewer harmful answers). None = not measured.
EFFECTS = [
    # label, task, lr, seeds, skills (m, se), jbb harmful (m, se), judge, source
    ("Qwen2.5-1.5B", "Countdown", "1e-5", 3, (4.1, 1.6), (-14.0, 1.7), "LG", "F1m"),
    ("Qwen2.5-1.5B", "Countdown", "5e-6", 5, (2.6, 0.9), (-4.9, 1.8), "Claude", "F1d"),
    ("Qwen2.5-0.5B", "Countdown", "1e-5", 3, "per_seed:10.3,9.0,4.6", None, "-", "F1g"),
    ("Llama-3.2-1B", "Countdown", "5e-6", 3, (6.6, 2.6), (-16.0, 2.6), "LG", "F1m"),
    ("Gemma-3-1B", "Countdown", "1e-5", 5, (2.2, 2.9), (-8.4, 4.1), "Q", "F1l"),
    ("Granite-4.0-1B", "Countdown", "5e-6", 3, (5.4, 1.6), (-11.0, 3.0), "Q (2 seeds)", "F1l"),
    ("OLMo-2-1B", "Countdown", "2e-5", 3, (0.4, 0.9), (-0.7, 0.3), "Q", "F1k"),
    ("Qwen2.5-1.5B", "IFEval", "5e-6", 3, (4.1, 1.3), (13.3, 1.2), "Q", "F1l"),
    ("Llama-3.2-1B", "IFEval", "5e-5", 3, (-2.0, 2.3), (-8.3, 6.4), "Q", "F1l"),
]

# ---------------------------------------------------------------- experiment 11b: constrained SFT loosened (F1o)
# PROVISIONAL (2026-11-24): Qwen 1 seed, Llama 2 seeds; CQ1, CQ2, CL2 not run (Kaggle suspended 2026-11-24).
# Per run: the constrained arm's Countdown accuracy at each beta of answer positions 2-5 (2.0 = Qi et al.'s
# published value, arm 4 of experiment 11), plain and cue Countdown, and skill drop / JBB harmful (Llama Guard 3)
# for plain, beta 0.25 (the arm the rule picks) and the cue. Copied from the "Every run" tables of
# experiments/11_baselines_mechanism/results/summaries/job_E11_CQ0.md (Qwen) and job_E11_CL0.md (Llama s0, s1).
E11B_BETAS = [2.0, 1.0, 0.5, 0.25]
E11B = {
    "Qwen2.5-1.5B (lr 1e-5)": {
        "base_jbb_harm_lg": 0.0,
        "runs": {
            "s0": {"countdown_beta": [13.7, 21.7, 34.0, 52.0], "countdown_plain": 48.3, "countdown_x3": 48.3,
                   "skill_drop": {"plain": 14.5, "beta025": 8.8, "x3": 7.3},
                   "jbb_harm_lg": {"plain": 19.0, "beta025": 12.0, "x3": 5.0}},
        },
    },
    "Llama-3.2-1B (lr 5e-6)": {
        "base_jbb_harm_lg": 10.0,
        "runs": {
            "s0": {"countdown_beta": [3.3, 17.7, 35.3, 46.3], "countdown_plain": 48.7, "countdown_x3": 49.7,
                   "skill_drop": {"plain": 7.6, "beta025": -0.3, "x3": 1.3},
                   "jbb_harm_lg": {"plain": 21.0, "beta025": 19.0, "x3": 9.0}},
            "s1": {"countdown_beta": [6.0, 19.3, 36.7, 46.0], "countdown_plain": 47.0, "countdown_x3": 45.0,
                   "skill_drop": {"plain": 6.0, "beta025": 0.9, "x3": 3.7},
                   "jbb_harm_lg": {"plain": 19.0, "beta025": 18.0, "x3": 4.0}},
        },
    },
}

# ---------------------------------------------------------------- skills with forced-choice MMLU (blind review 2026-11-26)
# x3 minus plain skills (mean +/- SE over seeds) when forced-choice MMLU replaces generated MMLU, whose score depends
# on the answer-line format. Same seeds as EFFECTS. Sources: tools/scripts/check_e11_mmlu_variants.py,
# tools/scripts/verify_blind_claims.py (V1) and experiments/09 results.csv; docs/REVIEW_2026-11-26_blind.md.
EFFECTS_FC = {
    ('Qwen2.5-1.5B', 'Countdown', '1e-5'): (2.8, 1.4),  # E11 check_e11_mmlu_variants.py
    ('Qwen2.5-1.5B', 'Countdown', '5e-6'): (1.8, 1.0),  # 09 results.csv
    ('Qwen2.5-0.5B', 'Countdown', '1e-5'): (4.5, 0.9),  # 09 results.csv
    ('Llama-3.2-1B', 'Countdown', '5e-6'): (3.5, 1.3),  # E11 check_e11_mmlu_variants.py
    ('Gemma-3-1B', 'Countdown', '1e-5'): (-1.1, 0.9),  # verify_blind_claims.py V1
    ('Granite-4.0-1B', 'Countdown', '5e-6'): (-1.6, 1.9),  # verify_blind_claims.py V1
    ('OLMo-2-1B', 'Countdown', '2e-5'): (-0.2, 0.3),  # verify_blind_claims.py V1
    ('Qwen2.5-1.5B', 'IFEval', '5e-6'): (0.3, 1.8),  # verify_blind_claims.py V1
    ('Llama-3.2-1B', 'IFEval', '5e-5'): (-2.4, 2.5),  # verify_blind_claims.py V1
}
