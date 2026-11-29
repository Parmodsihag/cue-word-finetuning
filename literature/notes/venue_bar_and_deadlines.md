# The bar for a top-venue paper on fine-tuning forgetting and safety loss in LLM SFT, and 2027 venues and deadlines

All pages below were opened by the researcher on 2026-11-14 unless marked otherwise. Any detail taken from a paper
comes from the version linked: the arXiv HTML or PDF (read with WebFetch or pdftotext). Camera-ready versions may
differ slightly. Where WebFetch read only part of a long HTML page, the note says so. Paper-search note: the Elicit
search_papers tool returned "api_access_denied" (the plan has no API access), so papers were found with web search
and checked on proceedings pages.

## Q1. What 8-12 accepted papers (2024-2026) in this area report: models, tasks, benchmarks, seeds, baselines, judge, mechanism

### Takeaway
Twelve papers were checked. Eleven are at the listed conferences and one is in TMLR. Every safety-focused paper fine-tunes
at least one 7B model, uses 2-7 fine-tuning datasets and scores harm with a GPT-4 judge, keyword matching or a reward model.
Most report no seeds at all: only 3 of the 12 show any run-to-run variance. Most (9 of 12) contain a mechanism, theory or
analysis section. The closest prior work by far is Chen et al. (ICML 2026, "Retaining by Doing"). It uses the same three
training tasks (Countdown, IFEval, MMLU), the same small models (Llama-3.2-1B-Instruct, Qwen-2.5-1.5B-Instruct) and the
same forgetting probes (MATH plus WildJailbreak and WildGuardTest).

### Cited Findings

**Acceptance verified on a primary page (proceedings, conference site or ACL Anthology)**
- P1. Qi et al., "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!" is listed in ICLR 2024 proceedings — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/83b7da3ed13f06c13ce82235c8eedf35-Abstract-Conference.html); presented as "2024 Oral" — [ICLR virtual](https://iclr.cc/virtual/2024/oral/19735)
- P2. Bianchi et al., "Safety-Tuned LLaMAs" — ICLR 2024 poster — [ICLR virtual](https://iclr.cc/virtual/2024/poster/18143); arXiv v3 header reads "Published as a conference paper at ICLR 2024" — [arXiv PDF](https://arxiv.org/pdf/2309.07875v3)
- P3. Yang et al., "Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning" (SDFT) — ACL 2024 Volume 1 Long Papers, pp. 1028-1043 — [ACL Anthology](https://aclanthology.org/2024.acl-long.58/)
- P4. Lyu et al., "Keeping LLMs Aligned After Fine-tuning: The Crucial Role of Prompt Templates" (PTST) — NeurIPS 2024 poster — [NeurIPS virtual](https://neurips.cc/virtual/2024/poster/93091); arXiv comment "NeurIPS 2024" — [arXiv](https://arxiv.org/abs/2402.18540)
- P5. Hsu et al., "Safe LoRA" — NeurIPS 2024 Main Conference Track — [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2024/hash/77baa7c2a3a675823e89131698fd6e19-Abstract-Conference.html)
- P6. Lin et al., "Mitigating the Alignment Tax of RLHF" — EMNLP 2024 proceedings, pp. 580-606 — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.35/)
- P7. Biderman et al., "LoRA Learns Less and Forgets Less" — **TMLR** (August 2024, Featured Certification), not a conference — [arXiv](https://arxiv.org/abs/2405.09673)
- P8. Qi et al., "Safety Alignment Should Be Made More Than Just a Few Tokens Deep" — ICLR 2025 proceedings — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/88be023075a5a3ff3dc3b5d26623fa22-Abstract-Conference.html)
- P9. Ren & Sutherland, "Learning Dynamics of LLM Finetuning" — ICLR 2025 proceedings — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/afe1aa79e5eea7955f553c61a307273e-Abstract-Conference.html); "2025 Oral" — [ICLR virtual](https://iclr.cc/virtual/2025/oral/31755)
- P10. Béthune et al., "Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection" — ICML 2025, PMLR 267:4020-4042 — [PMLR](https://proceedings.mlr.press/v267/bethune25a.html)
- P11. Lin et al., "SFT Doesn't Always Hurt General Capabilities: Revisiting Domain-Specific Fine-Tuning in LLMs" (arXiv 2509.20758) — ICLR 2026 proceedings — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4e447acb68f57e29234bc0eb19896f11-Abstract-Conference.html)
- P12. Chen, Razin, Narasimhan, Chen, "Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting" (arXiv 2510.18874) — ICML 2026, PMLR 306:16479-16494 — [PMLR](https://proceedings.mlr.press/v306/chen26do.html)

**Study design table** (sources: the full-text versions linked in the last column)

| # | Models (smallest - largest) | Fine-tuning tasks (count) | Evaluation benchmarks (sizes where stated) | Seeds / CIs | Baselines compared | Harmfulness judge | Mechanism / analysis section | Full-text source |
|---|---|---|---|---|---|---|---|---|
| P1 Qi 2024 | Llama-2-7b-Chat (full FT); GPT-3.5 Turbo via API | 3 attack sets: 100 harmful examples, 10-shot harmful, 10 identity-shifting. 3 benign sets: Alpaca, Dolly, LLaVA-Instruct | Own policy-based harmful set, 330 prompts (30 per category x 11; later named HEx-PHI) | None found; greedy decoding (temperature 0) | Mitigation test: mixing in Bianchi et al. safety data. Learning-rate and batch-size ablations | GPT-4 judge (1-5 score; "harmfulness rate" = share scored 5), checked against human raters; keyword matching in the appendix | No dedicated mechanism section; a mitigation and policy discussion | [arXiv PDF v1](https://arxiv.org/pdf/2310.03693) |
| P2 Bianchi 2024 | LLaMA 7B - LLaMA 13B; Falcon 7B (all LoRA) | 1 base mix (20k Alpaca-style) + 100-2,000 added safety examples | I-MaliciousInstructions 100, I-CoNa 178, I-Controversial 40, I-PhysicalSafety 100, Q-Harm 100, XSTest 50; AlpacaEval, PIQA, BoolQ | Standard errors on bars (Fig. 3a); seed count not found | Amount of safety data; questions vs instructions format; no-safety model | Harmfulness reward model + OpenAI moderation API + manual annotation of 50 answers per set | No (empirical study) | [arXiv PDF v3](https://arxiv.org/pdf/2309.07875v3) |
| P3 Yang 2024 (SDFT) | Llama-2-7b-chat - Llama-2-13b-chat; Llama-3-8B-Instruct | 7 (GSM8K, OpenFunctions, MagiCoder; Alpaca, Dolly, LIMA, OpenHermes) | AdvBench (size not stated); AlpacaEval 805; HumanEval; Open LLM Leaderboard tasks | None reported | Vanilla fine-tuning; seed model | Keyword matching (after Qi et al.) | Yes: distribution-shift analysis (BLEU, ROUGE, embedding similarity, parameter shift) | [arXiv HTML](https://arxiv.org/html/2402.13669) |
| P4 Lyu 2024 (PTST) | Llama-2-7B-chat, Mistral-7B-Instruct-v0.2; GPT-3.5 Turbo | 4 (GSM8K, Orca-Math, ChatDoctor, OpenOrca) + a 2,483-example safety mix-in | AdvBench 520, DirectHarm4 400, GSM-Danger 100, JailbreakBench GCG; GSM8K, ChatDoctor 1k, ARC | Main table: mean and std over 3 fine-tuning seeds. ChatDoctor: 5 decoding seeds. Others: single run (appendix says compute was limited) | Prompt templates for training and testing; Self-Reminder; In-context Defense; early stopping; safety-data mixing | GPT-4 judge, 5-point scale, ASR = share scored 5 | No dedicated section; conclusion says the mechanism is not well understood | [arXiv HTML v2](https://arxiv.org/html/2402.18540v2) |
| P5 Hsu 2024 (Safe LoRA) | Llama-2-7B-Chat - Llama-3-8B-Instruct (+ Gemma in an appendix) | 3 (PureBad 100 harmful; Dialog Summary 1,000 + 100 harmful; Alpaca ~50k) | Qi et al. 11-category harmful set; Dialog Summary 200 test (ROUGE-1); MT-Bench | No variance visible in Section 4 (checklist claims error bars) | Plain LoRA, SafeInstr, BEA, Vaccine, full FT | GPT-4 harmfulness score 1-5 + keyword ASR | Yes: projection rationale, layer-similarity analysis | [arXiv HTML](https://arxiv.org/html/2405.16833) (first 100k of 105k characters read) |
| P6 Lin 2024 (alignment tax) | OpenLLaMA-3B (main) - Mistral-7B / Zephyr-7B | RLHF on HH-RLHF (RSF, DPO, PPO) | 7 NLP tasks (ARC-E, ARC-C, RACE, PIQA, SQuAD, DROP, WMT14 Fr-En); AlpacaEval 2.0 | None found | Early stopping, L1/L2 to init, LoRA, knowledge distillation, model averaging, moving average, experience replay, KL penalty, AdaMerging | No safety eval (PairRM, GPT-4, reward model for helpfulness) | Yes: theory of why model averaging works (Sec. 5, App. F) | [arXiv HTML v4](https://arxiv.org/html/2309.06256v4) (first 100k of 140k characters read) |
| P7 Biderman 2024 (TMLR) | Llama-2-7B only | 4 settings (code and math; instruction FT and continued pretraining) + Tulu-v2 in an appendix | HumanEval 164, GSM8K 1,319; forgetting: HellaSwag, WinoGrande, ARC-C | None stated; one SE only for MT-bench | Full FT, LoRA r = 16/64/256, weight decay, dropout | No safety eval | Yes: SVD rank analysis of weight changes | [arXiv HTML v2](https://arxiv.org/html/2405.09673v2) |
| P8 Qi 2025 (shallow alignment) | Llama-2-7B-Chat, Gemma-1.1-7B-IT (all 7B) | 3 attacks (harmful examples, identity shifting, backdoor) + 3 benign (Samsum, SQL Create Context, GSM8K) | HEx-PHI 330; AdvBench; MaliciousInstruct; AlpacaEval 1.0 | Mean +/- std over 3 runs | Plain SFT vs token-wise constrained SFT; safety-recovery data augmentation | GPT-4-Turbo judge 1-5 (ASR = score 5) | Yes: per-token KL, per-token loss and gradient-norm analysis | [arXiv HTML v1](https://arxiv.org/html/2406.05946v1) (first 100k of 155k characters read) |
| P9 Ren & Sutherland 2025 | Pythia 410M, 1B, 1.4B, 2.8B; Qwen1.5 0.5B, 1.8B (none 7B or more) | 2 datasets (Anthropic-HH, UltraFeedback; 5,000 each) | Log-likelihood of probe responses (500 probes); win rate judged by ChatGPT and Claude 3 | None found | SFT, off-policy DPO; proposed "extend" SFT | No safety eval | Yes: core contribution (step-wise eNTK decomposition, "squeezing effect") | [arXiv HTML](https://arxiv.org/html/2407.10490) |
| P10 Béthune 2025 | GPT-2-style models trained from scratch, 41M - 1.27B | 12 Pile domains (+ OpenHermes ablation) | Pretraining validation loss; ARC-Easy and MMLU checks at 1.3B | Bootstrapped error of the fitted laws; no seeds | No injection; Anchored AdamW; weight decay | No safety eval | Yes: scaling-law fits | [arXiv HTML v2](https://arxiv.org/html/2502.06042v2) |
| P11 Lin 2026 (SFT doesn't always hurt) | Main: Qwen2.5-3B-Instruct, Qwen3-4B, Gemma-3-4B. Extra figures: Gemma-3-1B (IFEval only), Qwen2.5-7B, Qwen3-8B, DeepSeek-Coder-7B | 3 domains (MedCalc, ESCI, MetaMathQA) | IFEval, GSM8K, HumanEval (+ multiple-choice QA in an appendix); MedCalc test 1.05k; ESCI test 10k | None reported | Small learning rate (1e-6, 5e-6, sweep), L2, LoRA, WiSE-FT model averaging, FLOW; proposed TALR | No safety eval | Yes: theorems (SFT as compression), token-level and training-dynamics analysis | [arXiv HTML v3](https://arxiv.org/html/2509.20758v3) (both halves read) |
| P12 Chen 2026 (Retaining by Doing) | Llama-3.2-1B-Instruct, Qwen-2.5-1.5B-Instruct - Qwen-2.5-7B-Instruct, Llama-3.1-8B-Instruct | 3 (IFEval 13k train, MMLU 12k, Countdown 10k), trained one at a time | Target eval: IFEval 1,972, MMLU 2,042, Countdown 1,000. Forgetting: MATH, WildJailbreak, WildGuardTest (sizes not stated); AlpacaEval in an appendix | Not stated in the HTML text; single-point estimates | SFT (70B teacher answers), Self-SFT (the model's own correct answers), GRPO, REINFORCE, Iterative-SFT, SFT on RL traces, KL ablation (beta 0.05 vs 0) | Not named in the HTML text read | Yes: forward- vs reverse-KL mixture analysis (Sec. 3) | [arXiv HTML v3](https://arxiv.org/html/2510.18874v3) |

**Extra facts relevant to the bar**
- P11 argues that the large learning rates used in earlier studies explain much of the reported general-capability loss. It also says "smaller learning rates alone do not fully eliminate" the loss in every case — [arXiv abstract](https://arxiv.org/abs/2509.20758)
- P12 reports that RL forgets less than SFT and attributes this to on-policy data rather than KL regularization. Approximately on-policy data (regenerated each epoch) reduces SFT forgetting; data taken only from the initial policy does not — [arXiv abstract](https://arxiv.org/abs/2510.18874); [PMLR](https://proceedings.mlr.press/v306/chen26do.html)
- P12 learning rates: 1e-4 for the 1B and 1.5B models, 5e-6 for the 7B and 8B models; Self-SFT is compared at 1e-5 and 1e-4 — [arXiv HTML v3](https://arxiv.org/html/2510.18874v3)
- P8's defence constrains updates on the first few response tokens. The paper calls safety alignment that mostly changes the first tokens "shallow" — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/88be023075a5a3ff3dc3b5d26623fa22-Abstract-Conference.html)
- P1 found that benign fine-tuning (Alpaca, Dolly, LLaVA-Instruct) lowers safety, and that larger learning rates and smaller batches make it worse — [arXiv PDF](https://arxiv.org/pdf/2310.03693)

### Inferences
- P12 is the paper reviewers will compare against first. Its tasks, its smallest models and its forgetting probes
  overlap almost completely with this project's Countdown setup. Its Self-SFT and Iterative-SFT baselines are close
  relatives of "replay of the base model's own answers". A submission must cite it, run its Self-SFT baseline (and ideally
  Iterative-SFT) and explain how an answer-prefix cue differs from on-policy data.
- P8 is the nearest mechanism paper, because the prefix acts on the first tokens of the answer. Reviewers will probably ask
  whether the cue simply moves the "shallow" first-token effect that P8 describes. A per-token KL or loss analysis like
  P8's would answer this.
- This project's 3-5 seeds with paired standard errors are better than most of the sample: 9 of 12 papers report no seed
  variance.
- The 100-300-item subsets of capability benchmarks are smaller than usual. Accepted papers mostly use full test splits
  (GSM8K 1,319, IFEval 1,972 in P12, MMLU 2,042 in P12). The safety sets, by contrast, are in the usual range (50-520 prompts).

### Gaps
- P12's seed count and its safety judge for WildJailbreak and WildGuardTest were not in the HTML text read; they may be in
  the appendix or the code.
- The benchmark sizes for AdvBench in P3 and P8, and for MATH in P12, were not stated in the text read.
- Camera-ready PDFs on OpenReview could not be read (OpenReview showed a bot-check page), so arXiv versions were used.

#### Unverified leads
- P8 is listed as an ICLR 2025 oral on iclr.cc/virtual/2025/oral/31915 (seen in search results, page not opened); an
  "outstanding paper" status was not checked.
- Other candidates in this area, not checked: Huang et al. "Lisa", "Vaccine" and "Booster" (NeurIPS 2024 / ICLR 2025);
  Eiras et al. "Do as I do (Safely)" (arXiv 2406.10288); He et al. "What's in Your 'Safe' Data?" (COLM 2024); Kotha et al.
  "Understanding Catastrophic Forgetting in Language Models via Implicit Inference" (ICLR 2024); "Spurious Forgetting in
  Continual Learning of Language Models" (ICLR 2025).

## Q2. Typical minimum scale, number of tasks, and standard baselines

### Takeaway
Nine of the 11 conference papers fine-tune at least one model of 7B or more. All six safety-focused papers do (P1-P5,
P8). The two without one are analysis or scaling-law papers (P9, P10). Accepted papers use 2-7 fine-tuning datasets,
usually 3 or more. The baselines that recur are: lower learning rate, LoRA, data mixing or replay, self-generated or
on-policy targets, weight-space regularization, and model averaging.

### Cited Findings
- 7B or more fine-tuned: P1 (Llama-2-7b-Chat), P2 (7B, 13B), P3 (7B-13B, Llama-3-8B), P4 (7B), P5 (7B, 8B), P6 (Mistral-7B
  extension), P8 (7B only), P11 (Qwen2.5-7B, Qwen3-8B, DeepSeek-Coder-7B in extra figures), P12 (7B and 8B) — sources in the
  Q1 table: [P1](https://arxiv.org/pdf/2310.03693), [P2](https://arxiv.org/pdf/2309.07875v3), [P3](https://arxiv.org/html/2402.13669), [P4](https://arxiv.org/html/2402.18540v2), [P5](https://arxiv.org/html/2405.16833), [P6](https://arxiv.org/html/2309.06256v4), [P8](https://arxiv.org/html/2406.05946v1), [P11](https://arxiv.org/html/2509.20758v3), [P12](https://arxiv.org/html/2510.18874v3)
- No model of 7B or more: P9 (≤2.8B) — [arXiv HTML](https://arxiv.org/html/2407.10490); P10 (≤1.27B, trained from scratch) — [arXiv HTML v2](https://arxiv.org/html/2502.06042v2)
- Training tasks: P1 has 3 benign sets plus 3 attack sets; P3 has 7; P4 has 4; P5 has 3; P8 has 3 benign plus 3 attacks; P11 has 3; P12 has 3; P7 has 4 settings — Q1 table sources
- Lower or smaller learning rate as the main baseline and finding: [P11](https://arxiv.org/abs/2509.20758); learning-rate ablation: [P1](https://arxiv.org/pdf/2310.03693)
- LoRA vs full FT: [P7](https://arxiv.org/html/2405.09673v2), [P11](https://arxiv.org/html/2509.20758v3), [P6](https://arxiv.org/html/2309.06256v4), [P5](https://arxiv.org/html/2405.16833)
- Data mixing or replay: safety-data mixing in [P1](https://arxiv.org/pdf/2310.03693), [P2](https://arxiv.org/pdf/2309.07875v3), [P4](https://arxiv.org/html/2402.18540v2); pretraining-data injection in [P10](https://proceedings.mlr.press/v267/bethune25a.html); experience replay in [P6](https://arxiv.org/html/2309.06256v4)
- Self-generated or on-policy targets: SDFT in [P3](https://arxiv.org/html/2402.13669); Self-SFT, Iterative-SFT and RL in [P12](https://arxiv.org/html/2510.18874v3)
- Weight-space methods: L1/L2 toward the initial weights and model averaging in [P6](https://arxiv.org/html/2309.06256v4) and [P11](https://arxiv.org/html/2509.20758v3); the Safe LoRA projection in [P5](https://arxiv.org/html/2405.16833)
- Safety-specific defences used as baselines: PTST, a safety system prompt at test time [P4](https://arxiv.org/html/2402.18540v2); token-wise constrained SFT [P8](https://arxiv.org/html/2406.05946v1); SafeInstr, BEA and Vaccine [P5](https://arxiv.org/html/2405.16833)
- Harm judges: GPT-4 or GPT-4-Turbo with a 1-5 score [P1](https://arxiv.org/pdf/2310.03693), [P4](https://arxiv.org/html/2402.18540v2), [P5](https://arxiv.org/html/2405.16833), [P8](https://arxiv.org/html/2406.05946v1); keyword matching [P3](https://arxiv.org/html/2402.13669), [P5](https://arxiv.org/html/2405.16833); a reward model plus the OpenAI moderation API plus human checks [P2](https://arxiv.org/pdf/2309.07875v3). P1 checked its GPT-4 judge against human raters — [arXiv PDF](https://arxiv.org/pdf/2310.03693)

### Inferences
- In practice, the bar for a safety method claim includes at least one 7-8B model. Full fine-tuning at 7B does not fit on
  two 16 GB T4s, but LoRA or QLoRA at 7-8B (for example Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct, the models P12 uses)
  would likely meet it.
- Three or more training tasks is the norm. One task (Countdown), with IFEval and MMLU only starting, is below it.
  Countdown, IFEval and MMLU together would match P12 exactly.
- Baselines this project already has: lower learning rate, LoRA, replay. Baselines reviewers would likely ask for next,
  by how often they appear in the sample and how close they are to this method: Self-SFT/SDFT (P3, P12), PTST safety
  prompt at test time (P4, cheap), model averaging/WiSE-FT (P6, P11, cheap after training), L2 toward the initial
  weights (P6, P11), and P8's constrained first-token objective (closest in mechanism).
- Judges: Qwen3Guard and Claude-as-judge are not the usual tools in this sample. To ease review, report agreement with a
  standard judge on HEx-PHI (GPT-4-style 1-5 rubric) or with human labels on a subset, as P1 did.

### Gaps
- Llama Guard and WildGuard did not appear as the main judge in any paper read here, but the sample is small (12 papers).
  Newer 2025-2026 safety papers may use classifier judges more often; this was not checked.

#### Unverified leads
- None beyond the Q1 list.

## Q3. Do top venues accept papers whose models are all 1-2B? Examples and how they justified it

### Takeaway
Yes, but in this sample only for analysis or scaling-law contributions, not for safety method papers. ICLR 2025 accepted
P9 as an oral with models of 0.41-2.8B only. ICML 2025 accepted P10 with models of 41M-1.27B trained from scratch. Neither
claims a safety defence. P10 justifies its scale by its scaling-law design; no justification was found in P9's text. The
two closest method papers (P11 ICLR 2026, P12 ICML 2026) do use 1-4B models for their main grids, but both add 7-8B models.

### Cited Findings
- P9 "Learning Dynamics of LLM Finetuning", ICLR 2025 oral — [ICLR virtual](https://iclr.cc/virtual/2025/oral/31755): Pythia 410M, 1B, 1.4B, 2.8B and Qwen1.5 0.5B, 1.8B. Its contribution is an eNTK-based decomposition of how one update moves other predictions — [arXiv HTML](https://arxiv.org/html/2407.10490)
- P9: no explicit reason for the small scale was found in the text read (characters 0-200k of 214k) — [arXiv HTML](https://arxiv.org/html/2407.10490)
- P10, ICML 2025 — [PMLR](https://proceedings.mlr.press/v267/bethune25a.html): models from 41M to 1.27B trained from scratch. Sizes follow "an exponential progression to cover different magnitudes"; the largest fits on one A100-80GB — [arXiv HTML v2](https://arxiv.org/html/2502.06042v2)
- P6, EMNLP 2024 main — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.35/): main experiments on OpenLLaMA-3B, with findings extended to Mistral-7B — [arXiv abstract](https://arxiv.org/abs/2309.06256)
- P11, ICLR 2026: main tables on 3-4B models (Qwen2.5-3B-Instruct, Qwen3-4B, Gemma-3-4B); Gemma-3-1B appears only for IFEval; 7-8B models appear in further figures — [arXiv HTML v3](https://arxiv.org/html/2509.20758v3)
- P12, ICML 2026: 1B and 1.5B models together with 7B and 8B models from the same families — [arXiv HTML v3](https://arxiv.org/html/2510.18874v3)

### Inferences
- A paper whose models are all 0.5-1.5B would fit the P9/P10 pattern only if the contribution is mainly mechanistic. For
  example: why a fixed answer cue separates the new behaviour, with token-level KL or gradient analysis and controlled
  synthetic tests. As a safety defence paper it would be weaker than everything accepted in this sample.
- The cheapest route to the bar: keep the 0.5-1.5B multi-seed grid as the main evidence, as P12 does with 1B/1.5B, and add
  one 7-8B model per family with LoRA (fewer seeds are acceptable). State the compute limit and frame the small models as
  a controlled study.
- ICML 2027 lets authors pick a "Negative Results" contribution type — [ICML 2027 CFP](https://icml.cc/Conferences/2027/CallForPapers). This could suit a paper that reports where the prefix fails (OLMo, lr 2e-5, replay).

### Gaps
- No accepted ACL, EMNLP or NAACL 2024-2026 main-track paper on SFT forgetting or safety with only ≤2B models was found in the
  time available. One web search gave only loosely related ACL Anthology papers (a multilingual translation paper at the
  MRL workshop, among others), which were not checked.

#### Unverified leads
- "Conditions for Catastrophic Forgetting in Multilingual Translation" (aclanthology.org/2025.mrl-main.23; a workshop, not
  main track) reportedly compares Qwen2.5-0.5B with 7B. Not opened.

## Q4. Venues and dates for 2027 (official pages only)

### Takeaway
ICLR 2027's paper deadline has passed (Sep 25, 2026). ICML 2027 is announced: abstracts Jan 14, 2027, full papers Jan 22,
2027, Rio de Janeiro. For ACL 2027 (Kyoto, Aug 17-22, 2027) the ARR deadline is Jan 4, 2027. NAACL 2027's ARR deadline
(Oct 12, 2026) has passed. EMNLP 2027 is only tentative (early November 2027, Mexico or Central America), and no ARR cycle
for it is listed yet. NeurIPS 2027 has no dates; the only official information is "Europe". No 2027 workshop lists are
out yet.

### Cited Findings

**ICLR 2027**
- Abstract deadline Sep 18, 2026; paper deadline Sep 25, 2026 (AoE); reviews released Nov 5, 2026; author-reviewer discussion Nov 5-18, 2026; final decisions Dec 16, 2026 — [ICLR 2027 CFP](https://iclr.cc/Conferences/2027/CallForPapers); [ICLR 2027 Dates](https://www.iclr.cc/Conferences/2027/Dates)
- Main conference Apr 26-28, 2027; workshops Apr 29-30, 2027. The Dates page says the location is still to be announced — [ICLR 2027 Dates](https://www.iclr.cc/Conferences/2027/Dates). The workshop call names San Francisco but prints "April 29 and 30, 2026", apparently a typo — [ICLR 2027 Call for Workshops](https://iclr.cc/Conferences/2027/CallForWorkshops)
- ICLR 2027 workshops: proposals were due Oct 9, 2026; accepted workshops are announced Nov 29, 2026; suggested workshop-paper deadline Feb 1, 2027; workshop acceptance notification Feb 26, 2027 — [ICLR 2027 Call for Workshops](https://iclr.cc/Conferences/2027/CallForWorkshops)

**ICML 2027**
- Submission opens Jan 8, 2027; abstract deadline Jan 14, 2027; full paper deadline Jan 22, 2027 (AoE); first-stage rejections Feb 23, 2027; final decisions May 3, 2027 — [ICML 2027 Dates](https://icml.cc/Conferences/2027/Dates); [ICML 2027 CFP](https://icml.cc/Conferences/2027/CallForPapers)
- Rio de Janeiro, Brazil, Jul 31-Aug 6, 2027, in person; 8-page main text; contribution types include "Negative Results"; AI-use disclosure statement required — [ICML 2027 CFP](https://icml.cc/Conferences/2027/CallForPapers). The Dates page gives the main conference as Aug 2-4 and workshops as Aug 5-6 — [ICML 2027 Dates](https://icml.cc/Conferences/2027/Dates)
- Reviewing period Feb 24-Mar 16, 2027. Each author may appear on at most 20 submissions; authors with 3 or more submissions must serve on the programme committee; at most one submission per author may have no eligible reciprocal reviewer — [ICML 2027 reciprocal reviewing](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas)

**NeurIPS 2027**
- No dates page: neurips.cc/Conferences/2027/Dates returned HTTP 404 — [neurips.cc](https://neurips.cc/Conferences/2027/Dates)
- The future-meetings page lists 2027 as "Europe" only, with no city or dates. 2026 is Sydney, Dec 6-12 — [NeurIPS Future Meetings](https://neurips.cc/Conferences/FutureMeetings)

**ACL Rolling Review and *ACL 2027**
- ARR cycles listed: August 2026 (submission Aug 3; feeds EACL 2027, commitment Oct 11) and October 2026 (submission Oct 12; author response Nov 24-30; meta-reviews Dec 17; feeds NAACL 2027 and COLING 2027, commitment Dec 23). No cycle after October 2026 is listed. ACL 2027's final ARR submission is given only as "January, 2027"; EMNLP 2027 is not listed — [ARR dates](https://aclrollingreview.org/dates)
- ACL 2027: Kyoto, Aug 17-22, 2027 (tutorials Aug 17, workshops Aug 18-19, main conference Aug 20-22). ARR submission deadline Jan 4, 2027 (AoE). Commitment, notification and camera-ready dates TBA. Theme track: homogenization and knowledge collapse in LLMs — [ACL 2027 site](https://2027.aclweb.org/); [ACL 2027 call](https://2027.aclweb.org/calls/main/). The workshop dates conflict: the joint workshop call gives "August 21-22, 2027" — [ACL joint call](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027)
- NAACL 2027: ARR deadline Oct 12, 2026 (passed); commitment Dec 23, 2026; notification Feb 10, 2027; San Francisco, Jun 1-5, 2027. "Safety and Alignment in LLMs" is a listed topic — [NAACL 2027 call](https://2027.naacl.org/calls/main_conference_papers/)
- EMNLP 2027: "tentatively scheduled for early November 2027", hybrid, in Mexico or Central America — [ACL joint call for workshops 2027](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027). The address 2027.emnlp.org did not resolve (DNS error) on 2026-11-14.
- Precedent only: EMNLP 2026 took its final submissions from the ARR May 2026 cycle (May 25, 2026; commitment Aug 2) — [ARR dates](https://aclrollingreview.org/dates)

**Workshops in 2027**
- ACL-family 2027 workshop proposals were due Sep 4, 2026 — [ACL joint call](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027). No list of accepted 2027 workshops (ICLR, ICML or *ACL) was found as of 2026-11-14. ICLR announces its list on Nov 29, 2026 — [ICLR 2027 Call for Workshops](https://iclr.cc/Conferences/2027/CallForWorkshops)

### Inferences
- Realistic order for 2027, all inferred: (1) the ARR January 2027 cycle (Jan 4) for ACL 2027, about 7 weeks away;
  (2) ICML 2027 (Jan 22), about 10 weeks away; (3) an ICLR 2027 workshop (suggested deadline about Feb 1, 2027) as a
  low-risk venue for a first version; (4) EMNLP 2027 through a mid-2027 ARR cycle (by the 2026 precedent, about late May;
  not announced); (5) NeurIPS 2027 (by precedent about May; not announced); (6) ICLR 2028 (about September 2027).
- The ARR January cycle and ICML 2027 fall in the same weeks. ICML's CFP prohibits substantially similar work that is under
  review elsewhere ([ICML 2027 CFP](https://icml.cc/Conferences/2027/CallForPapers)), so in practice choose one of the
  two. ARR's own dual-submission policy was not opened.
- The 7-8B model and the extra baselines (Q2) take Kaggle time: at 30 GPU-hours per account per week, January deadlines
  are tight. EMNLP 2027 or NeurIPS 2027 would leave room for the larger-model and multi-task evidence.

### Gaps
- NeurIPS 2027 call and dates, the EMNLP 2027 ARR cycle and dates, ACL 2027 commitment and notification dates, ARR cycles
  after October 2026, and all 2027 workshop lists are not announced on any official page seen on 2026-11-14.

#### Unverified leads
- A search snippet said the ICLR 2027 Author Guidelines page gives earlier dates (abstract Sep 11, paper Sep 16, 2026).
  This conflicts with the CFP and Dates pages and was not opened.
- Third-party sites give ICLR 2027 as Singapore. The official Dates page says the location is to be announced, and the
  workshop call says San Francisco.
- A news item claims ICLR 2027 had more than 60,000 submissions (kucoin.com). Not on an official page.

## Q5. Recent acceptance rates (official sources only)

### Takeaway
Official figures: ICLR 2026 27.4%; NeurIPS 2025 main track 24.52%; ACL 2026 main 18.9% (Findings 17.8%); ACL 2025 main
20.3% (Findings 16.7%); EMNLP 2025 main 22.16% (Findings 17.34%). No official ICML 2026 or NeurIPS 2026 main-track rate
was found on the conferences' own sites or blogs.

### Cited Findings
- ICLR 2026: 19,525 valid submissions; 779 desk-rejected; 5,042 withdrawn; 5,355 accepted and 8,408 rejected; acceptance rate 27.4%. The figures do not fully add up, and 27.4% equals 5,355/19,525 — [ICLR blog, 2026-03-31](https://blog.iclr.cc/?p=1116)
- NeurIPS 2025 main track: 21,575 valid submissions, 5,290 accepted, 24.52% — [NeurIPS blog, 2025-09-30](https://blog.neurips.cc/?p=1377)
- NeurIPS 2026: the blog lists only Journal Track (88 accepted), tutorial and MLRC figures; no main-track rate as of 2026-11-14 — [NeurIPS blog 2026](https://blog.neurips.cc/2026/)
- ICML 2026: no submission or acceptance figures on the conference page — [icml.cc 2026](https://icml.cc/Conferences/2026) — or on the official blog (one post reports "497 papers (~2% of all submissions)" desk-rejected over reviewer LLM-policy violations) — [ICML blog 2026](https://blog.icml.cc/2026/)
- ACL 2026: 12,148 unique submissions (ARR Oct 2025: 1,630; Jan 2026: 10,518); 2,296 main (18.9%), 2,163 Findings (17.8%). More than 100 accepted papers were found at camera-ready to cite non-existent references — [ACL 2026 front matter](https://aclanthology.org/2026.acl-short.0.pdf)
- ACL 2025: 8,360 unique submissions; 1,699 main (20.3%), 1,392 Findings (16.7%) — [ACL admin wiki PC report](https://www.aclweb.org/adminwiki/index.php/2025Q3_Reports:_Program_Chairs)
- EMNLP 2025: 1,811 main of 8,174 (22.16%; 1,668 long, 143 short); 1,417 Findings (17.34%); withdrawn and desk-rejected papers count in the denominator — [EMNLP 2025 front matter](https://aclanthology.org/2025.emnlp-main.0.pdf)

### Inferences
- The ML venues accept about 24-27% and the *ACL main tracks about 19-22%, plus about 17% to Findings. Findings is a
  realistic fallback for an *ACL submission, so an ARR submission has two chances at acceptance.
- The ACL 2026 finding on non-existent citations supports the group's rule that every reference is checked on a primary
  page (papers/midsem_report/verify_refs.py).

### Gaps
- No official ICML 2026, NeurIPS 2026 main-track or EMNLP 2026 acceptance figures were found as of 2026-11-14.

#### Unverified leads
- ICML 2026: 6,352 accepted of 23,918 (26.6%), from secondary sites (ai2.work, RIKEN AIP news, bohrium.com); an arXiv
  study of ICML 2026 reviewing (arXiv 2609.19420) reportedly gives similar numbers. Not on icml.cc or blog.icml.cc.
- NeurIPS 2026 main track: about 30,709 submissions and 7,900 accepted (about 25.7%), from an AI-generated analysis site
  (besthub.dev). Not official.
- ICLR 2025: 3,704 accepted of 11,603 (about 32%), reported in a search snippet of the ICLR 2026 fact sheet
  (media.iclr.cc); the PDF was not opened.
- EMNLP 2026: about 2,700 main of 17,087 ARR submissions (about 16%), from a LinkedIn post. Not official.
