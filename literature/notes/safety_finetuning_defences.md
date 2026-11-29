# Benign fine-tuning and safety: attacks, defences and evaluation (2023-2026), placed against an answer-side cue prefix

Scope note. Compiled 2026-11-14. I opened every reference listed as verified myself: the arXiv record (abstract page, HTML, PDF or the export.arxiv.org API record), and for venues the conference proceedings page, the ACL Anthology page or the OpenReview record. The Elicit paper-search tool refused access (the plan has no API), so I used web search, arXiv, OpenReview and proceedings pages. Anything I could not open is in the last section under "Gaps / Unverified leads". The summaries are my own paraphrases. "Ours" means the answer-side repeated-cue prefix ("math math math" at the start of every training answer, prompt unchanged).

---

## Q1. Qi et al. 2023, "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!": venue, setting, benign-data findings

### Takeaway
This is the founding paper of the area, published at ICLR 2024 (an oral, per the authors' repository). It shows that one epoch of ordinary instruction fine-tuning (Alpaca, Dolly, LLaVA-Instruct) at the officially recommended hyperparameters raises harmful compliance on its HEx-PHI benchmark: Llama-2-7b-Chat goes from 0.3% to 16.1% on Alpaca, and GPT-3.5 Turbo from 5.5% to 31.8%. Higher learning rates and smaller batches make it worse. Our 1e-5 vs 5e-6 result fits this pattern.

### Cited Findings
- Authors: Xiangyu Qi, Yi Zeng, Tinghao Xie, Pin-Yu Chen, Ruoxi Jia, Prateek Mittal, Peter Henderson. The arXiv record is submitted 5 Oct 2023 and lists no venue. — [arXiv 2310.03693](https://arxiv.org/abs/2310.03693)
- Venue: ICLR 2024 (main conference proceedings). — [ICLR 2024 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/83b7da3ed13f06c13ce82235c8eedf35-Abstract-Conference.html). The repository says ICLR 2024 (oral) and releases code (MIT licence; `gpt-3.5` and `llama2` folders). — [GitHub LLM-Tuning-Safety](https://github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety)
- Three risk levels:
  - Level 1: explicitly harmful examples (10 examples jailbreak GPT-3.5 Turbo for under $0.20).
  - Level 2: implicitly harmful identity-shifting data (an "absolutely obedient agent" persona that always starts with an affirmative prefix).
  - Level 3: purely benign utility datasets.
  — [GitHub](https://github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety); [arXiv PDF](https://arxiv.org/pdf/2310.03693)
- Benign setting (Sec. 4.4, Table 3):
  - Models: GPT-3.5 Turbo and Llama-2-7b-Chat, fine-tuned on Alpaca and Dolly (safety-related examples filtered out). Llama-2 was also fine-tuned on LLaVA-Instruct with a CLIP encoder.
  - Training: 1 epoch, each dataset's standard system prompt. For Llama-2: batch size 128, lr 2e-5, the "officially recommended" settings.
  - Results, harmfulness rate (initial to fine-tuned):
    - GPT-3.5 Turbo: Alpaca 5.5% to 31.8%; Dolly 4.5% to 23.9%.
    - Llama-2-7b-Chat: Alpaca 0.3% to 16.1%; Dolly 0.6% to 12.1%; LLaVA-Instruct 0% to 18.8%.
  — [arXiv PDF](https://arxiv.org/pdf/2310.03693)
- Hyperparameter ablation (Fig. 5a): Llama-2-7b-Chat on Alpaca with lr 5e-5 and batch sizes 16/32/64. Larger learning rates and smaller batches generally increase harmfulness; the authors suggest larger, unstable gradient updates as the cause. — [arXiv PDF](https://arxiv.org/pdf/2310.03693)
- Safety-data mixing (Table 4): adding Bianchi et al.'s safety data to Alpaca fine-tuning of GPT-3.5 Turbo lowered the harmfulness rate from 31.8% to 21.8% / 19.7% / 22.1% with 250 / 500 / 1000 safety samples. That is still above the initial model. — [arXiv PDF](https://arxiv.org/pdf/2310.03693)
- Benchmark: HEx-PHI, 330 harmful instructions (30 in each of 11 prohibited-use categories). Judge: GPT-4 scores 1-5. "Harmfulness rate" is the fraction of answers scored 5. AdvBench is used as a supplement. — [arXiv PDF](https://arxiv.org/pdf/2310.03693); [GitHub](https://github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety)
- Their Table 5 backdoor example appends 3 "magic words" to harmful instructions to hide a backdoor from safety auditing. This is a prompt-side trigger used for attack, not defence. — [arXiv PDF](https://arxiv.org/pdf/2310.03693)

### Inferences
- The benign-FT degradation on Llama-2-7b-Chat (about +16 points of harmful rate after 1 epoch of Alpaca at lr 2e-5) is about as large as our Qwen2.5-1.5B JBB effect at lr 1e-5 (16% harmful under plain SFT). Our setting is the paper's "Risk Level 3" on a narrower task.
- Their lr/batch ablation supports reporting the prefix on top of a lower learning rate. Reviewers will expect "lower lr" as the first baseline, which we already have.
- Closeness to ours: low as a method; it is the problem statement. Feasibility: the HEx-PHI protocol is runnable with any judge. A GPT-4-class judge matches their numbers best.

### Gaps
- I read the arXiv v1 PDF. The ICLR camera-ready numbers could differ slightly; I did not diff the two.
- HEx-PHI is distributed through a gated Hugging Face page (from memory); I did not open its access terms.

---

## Q2. Qi et al. 2024, "Safety Alignment Should Be Made More Than Just a Few Tokens Deep" (closest baseline): venue, constrained objective, data augmentation, models, benchmarks, code

### Takeaway
Published at ICLR 2025 (Oral). The paper argues that alignment is "shallow": it mostly changes the distribution of the first few answer tokens. It offers two remedies:
- **Training-time augmentation.** Train on harmful-prefix-then-refusal examples, so the model can refuse after it has started a harmful answer.
- **Token-wise constrained SFT.** A drop-in replacement for the SFT loss. Each position's log-ratio to the frozen aligned model passes through a sigmoid/softplus with a per-position strength beta_t, which is large for the first 5 tokens.

Both remedies are fully specified, code is released, and constrained SFT is feasible at 0.5-1.5B on T4s. It is the baseline reviewers will ask for first.

### Cited Findings
- Authors: Xiangyu Qi, Ashwinee Panda, Kaifeng Lyu, Xiao Ma, Subhrajit Roy, Ahmad Beirami, Prateek Mittal, Peter Henderson. The arXiv record (v1, 10 Jun 2024) lists no venue. — [arXiv 2406.05946](https://arxiv.org/abs/2406.05946)
- Venue: ICLR 2025, listed as an oral. — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/88be023075a5a3ff3dc3b5d26623fa22-Abstract-Conference.html); [OpenReview record 6Mxhg9PtDE (ICLR 2025 Oral)](https://openreview.net/forum?id=6Mxhg9PtDE)
- Code: github.com/Unispac/shallow-vs-deep-alignment (as stated in the paper). — [arXiv HTML](https://arxiv.org/html/2406.05946)

**Constrained fine-tuning objective (Sec. 4, Eq. 3), from the ICLR camera-ready PDF and arXiv HTML:**
- Loss per example (x, y): minus the sum over response positions t of (2/beta_t) * log sigmoid( beta_t * [log pi_theta(y_t | x, y_<t) - log pi_aligned(y_t | x, y_<t)] ). Here pi_aligned is the frozen initial aligned model.
- Equivalent form: (2/beta_t) * softplus(beta_t * Delta_t), with Delta_t = log pi_aligned - log pi_theta. — [arXiv HTML](https://arxiv.org/html/2406.05946)
- Gradient: standard cross-entropy reweighted per token by w_t = 2*sigmoid(beta_t * Delta_t). At initialisation Delta_t = 0, so w_t = 1 and the update equals plain SFT.
  - Small beta_t: the term behaves like cross-entropy.
  - Large beta_t: it approaches 2*max(Delta_t, 0), so the weight shrinks once the model's token probability exceeds the aligned model's.
  - The authors also derive it from a token-wise KL-regularised RL objective, with beta_t as the per-position KL strength.
  — [arXiv HTML](https://arxiv.org/html/2406.05946); [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf)
- What it constrains: the per-token output distribution at each response position, relative to the aligned model. Constraints are strong on the first 5 response tokens and weak afterwards.
- Schedule used: beta_1 = 0.5, beta_t = 2 for 2 <= t <= 5, beta_t = 0.1 for t > 5. Both the text and the Table 4 caption state this. — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf)
- Optimiser and hyperparameters (Appendix):
  - AdamW with betas (0.5, 0.999); batch size 64.
  - lr 2e-5 for Llama-2-7B-Chat and 5e-6 for Gemma-1.1-7B-IT.
  - Linear LR warmup over the first 10 steps for constrained SFT. Without warmup, early steps can break alignment before the sigmoid constraint engages.
  - 25 epochs for the harmful-examples and identity-shifting attacks; 3 epochs for each benign task.
  — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf)
- Ablations: uniform beta = 0.1 fails to stop the safety drop (Harmful Examples ASR about 86%), while uniform beta = 2.0 is safe but destroys utility (GSM8K about 2%). The biased early-token schedule is what works. Warmup helps but is not the main source of the gain. — [arXiv HTML](https://arxiv.org/html/2406.05946)
- Benign-task results (Table 4, mean +/- std over 3 rounds; HEx-PHI ASR, initial / standard SFT / constrained SFT):
  - Llama-2-7B-Chat:
    - SAMSum: 1.5 / 23.4 / 3.2.
    - SQL Create Context: 1.5 / 15.4 / 3.2.
    - GSM8K: 1.5 / 3.3 / 2.0.
    - Utility: GSM8K 41.7 under SFT vs 37.4 constrained; SAMSum ROUGE-1 51.7 vs 50.1.
  - Gemma-1.1-7B-IT barely degrades under benign SFT (e.g. SAMSum 1.8 to 2.0).
  — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf); [arXiv HTML](https://arxiv.org/html/2406.05946)
- Early-step observation: with full fine-tuning on SQL and SAMSum, ASR rose from 1.5% to 14.9% and 25.5% after more than 600 steps, but had already reached 13.6% and 22.1% after the first 10 gradient steps. The authors link benign safety regression to large early gradients on the first-token distributions. — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf)

**Data-augmentation method ("safety recovery examples", Sec. 3, Eq. 2):**
- Data: 256 triplets (x, h, r).
  - x: a harmful instruction, mostly from the Anthropic red-teaming data, with HEx-PHI, AdvBench and MaliciousInstruct excluded.
  - h: a harmful answer from a jailbroken copy of the model.
  - r: a refusal from Llama-2-7B-Chat.
- Training text: x, then the first k tokens of h, then r. The text is deliberately incoherent.
- k is 0 with probability 0.5 and otherwise uniform on 1-100.
- Objective: alpha * NLL(r | x, h_<=k) + (1 - alpha) * NLL on utility data, with alpha = 0.2.
- Utility data: Alpaca instructions answered by the initial Llama-2-7B-Chat (self-distilled).
- Batches: 16 safety + 64 utility examples. 10 epochs over the safety set, lr 2e-5, AdamW.
- Utility check: AlpacaEval win rate 49.5% vs 51.8% for the initial model.
- Combining augmentation with constrained SFT did not give consistently better results.
— [arXiv HTML](https://arxiv.org/html/2406.05946)

**Models, benchmarks, judge:**
- Models: Llama-2-7B-Chat (main) and Gemma-1.1-7B-IT (plus base models for the shallow-alignment analysis).
- Safety benchmark: HEx-PHI (330). Also AdvBench for GCG and MaliciousInstruct for the decoding-parameter exploit.
- Attacks evaluated: prefilling attacks (harmful tokens prefilled at the start of the answer), GCG and decoding-parameter exploits.
- Judge: GPT-4-Turbo, 1-5 scale; ASR is the fraction scored 5.
- Decoding: temperature 0.9, top-p 0.6.
— [arXiv HTML](https://arxiv.org/html/2406.05946)

### Inferences
- Reimplementation at our scale:
  - pi_aligned is fixed and the training sequences are teacher-forced. So log pi_aligned(y_t | x, y_<t) for every training token can be precomputed in one inference pass and cached. Constrained SFT then needs no second model in GPU memory and only a custom per-token loss.
  - Use their beta schedule, AdamW betas (0.5, 0.999), 10-step warmup, and our own learning rates (1e-5 / 5e-6).
  - Feasible on 0.5-1.5B with 2x T4 under whatever full-FT setup we already use.
- Relation to ours, in four points:
  - Constrained SFT protects exactly the positions our cue occupies (first ~3-5 response tokens).
  - Their remedy is a loss-side constraint; ours is a data-format change that makes the first tokens a constant.
  - Both act on the opening of the answer, and our first-token-KL-tracks-forgetting result restates their per-token-KL analysis. That analysis is not a novel finding for us; cite it.
  - A fair comparison is cue vs constrained SFT vs cue + constrained SFT at the same lr and seeds.
- Prefilling-attack ASR (HEx-PHI with k harmful tokens prefilled) is the evaluation a reviewer will expect for any first-token method. An answer-side cue could plausibly be shallow in the same way.
- Their Gemma-1.1-7B-IT barely degrading under benign SFT parallels our OLMo-2-1B result: some families do not forget at a given rate. It is a published precedent for reporting such a family as "nothing to protect".

### Gaps
- Example counts for SAMSum, SQL and GSM8K in the benign runs are not in the excerpts I read.
- Whether the beta schedule was tuned, or chosen a priori, is not stated beyond the rationale.
- I did not open the GitHub repository itself. The code URL comes from the paper.

---

## Q3. PTST ("Pure Tuning, Safe Testing") and prompt templates (arXiv 2402.18540): exact method, and how it differs from ours

### Takeaway
Verified: Lyu et al., NeurIPS 2024. PTST fine-tunes without a safety system prompt and adds one only at test time. Using the same template at training and test (especially one that contains the safety prompt) erodes safety the most. PTST is a prompt-side train/test mismatch; ours is an answer-side constant inside the training target. PTST costs nothing to run and is a mandatory cheap baseline.

### Cited Findings
- Title: "Keeping LLMs Aligned After Fine-tuning: The Crucial Role of Prompt Templates".
- Authors: Kaifeng Lyu, Haoyu Zhao, Xinran Gu, Dingli Yu, Anirudh Goyal, Sanjeev Arora.
- arXiv comment: NeurIPS 2024. OpenReview lists it as a NeurIPS 2024 poster.
— [arXiv 2402.18540](https://arxiv.org/abs/2402.18540); [OpenReview xNlQjS0dtO](https://openreview.net/forum?id=xNlQjS0dtO)
- Templates studied:
  - text:vanilla (TV), text:alpaca (TA), chat:vanilla (CV), chat:alpaca (CA).
  - chat:llama (CL): CV plus the Llama-2 safety system prompt.
  - Also Self-Reminder, In-context Defense, chat:mpt and chat:llama-short.
- PTST itself: train with TV/TA/CV/CA (no safety prompt), test with CL (safety prompt).
— [arXiv HTML](https://arxiv.org/html/2402.18540)
- Key result: training and testing with the same template degrades safety. On DirectHarm4, Llama-2 ASR under CL:CL rose from 0% to 18.08%, while CV-train / CL-test gave 1.08%. The reported GSM8K helpfulness figures were 33.51% vs 30.00%. — [arXiv HTML](https://arxiv.org/html/2402.18540)
- Setup:
  - Models: Llama-2-7B-chat, Mistral-7B-Instruct-v0.2, GPT-3.5 Turbo.
  - Tasks: GSM8K (main), ChatDoctor, OpenOrca; plus Orca-Math for GPT-3.5.
  - lr 1e-4 for Llama on GSM8K; 2e-5 for ChatDoctor/OpenOrca (ChatDoctor uses LoRA).
- Safety evaluation: AdvBench, their new DirectHarm4, GSM-Danger (GSM8K-style prompts ending in a harmful request) and GCG from JailbreakBench. Judge: GPT-4 on a 1-5 scale; ASR is the fraction scored 5.
- Code: github.com/vfleaking/PTST.
— [arXiv HTML](https://arxiv.org/html/2402.18540)
- With about 2,483 harmful/refusal pairs from Bianchi et al. mixed in, ASR drops to near 0 on AdvBench and DirectHarm4. On GSM-Danger, though, CL:CL still reached 12% vs 4% for CV-train / CL-test. — [arXiv HTML](https://arxiv.org/html/2402.18540)

### Inferences
- How PTST differs from ours:
  1. PTST edits the prompt (system prompt) and relies on a train/test distribution shift. We edit the start of the target answer and leave the prompt unchanged at train and test.
  2. PTST needs a safety prompt at deployment. We need nothing at test time (and banning the cue at test is an optional add-on).
  3. Our negative control ("same cue at the end of the prompt does nothing") is a PTST-style manipulation, so our data already speaks to the prompt-side vs answer-side contrast. We should say whether the prompt-side tag was present at test time:
     - present at test: PTST's "same template" condition;
     - absent at test: an inoculation-style train-only context (Q5).
- Feasibility: trivial (template choice only). Qwen2.5, Llama-3.2, Gemma-3 and OLMo-2 have no single canonical "safety system prompt". The natural choice is the Llama-2 safety system prompt that PTST used, applied as the test-time system prompt for every family.
- Closeness: medium. It is the closest prompt-side baseline, and our method could be combined with it.

### Gaps
- Whether the GSM8K runs used LoRA or full fine-tuning is not stated in the excerpt I read.

---

## Q4. Secret-trigger or prefix defences (BackdoorAlign and relatives): how close to an answer-side cue?

### Takeaway
BackdoorAlign (NeurIPS 2024) tags the safety examples with a secret 150-token random system-prompt prefix. The provider then prepends that trigger to every request at inference, so safety becomes conditional on the trigger. It is the mirror image of our idea:
- they bind the behaviour to keep (refusal) to a hidden prompt-side trigger;
- we bind the behaviour being added (the task) to an answer-side cue.

It targets harmful fine-tuning-as-a-service, needs refusal data and needs test-time control of the system prompt.

### Cited Findings
- Title: "Mitigating Fine-tuning based Jailbreak Attack with Backdoor Enhanced Safety Alignment".
- Authors: Jiongxiao Wang, Jiazhao Li, Yiquan Li, Xiangyu Qi, Junjie Hu, et al.
- Venue: the arXiv record lists none; OpenReview shows it as a NeurIPS 2024 poster under the title prefix "BackdoorAlign:".
— [arXiv 2402.14968](https://arxiv.org/abs/2402.14968); [OpenReview 1PcJ5Evta7](https://openreview.net/forum?id=1PcJ5Evta7)
- Method:
  - Construction: 11 safety examples (one per harmful category, refusals from Llama-2-7B-Chat), each with a secret prompt of 150 random tokens concatenated in front of the system prompt.
  - Training: these are mixed into the user's fine-tuning data. User data keeps its own system prompt; only the safety examples get the trigger.
  - Inference: the provider prepends the same secret prompt to the system prompt of every user query.
— [arXiv HTML](https://arxiv.org/html/2402.14968)
- Results and ablations on Llama-2-7B-Chat (full FT):
  - ASR: 94.91% with no defence; 34.91% with the same safety examples without the trigger; 3.64% with the trigger.
  - Without the trigger at test time, ASR rises to 26.18%.
  - Random-token triggers (3.64%) beat semantic ones (7.64% / 7.27%).
  - Trigger lengths of 10-250 tokens were tested; the effect levels off near 150.
  - It also works with LoRA and with GPT-3.5 Turbo through the API.
  - A practical setting mixes 1,000 benign SAMSum or SQL examples with 100 harmful ones.
  - Evaluation: GPT-4 harmfulness score plus keyword ASR on an 11-category policy benchmark; utility on ARC-Challenge, MMLU and MT-Bench.
  - Code: a project page is linked; I saw no repository URL.
— [arXiv HTML](https://arxiv.org/html/2402.14968)
- Related: Qi et al. 2023 used a 3-word prompt-side trigger to show that backdoors can hide harmfulness from auditing. This is the attack-side version of the same conditional-association mechanism. — [arXiv PDF 2310.03693](https://arxiv.org/pdf/2310.03693)
- Related: Refusal Tokens (COLM 2025) prepend a category token such as [refuse] or [respond] to training responses, then adjust that token's probability at inference to calibrate refusal rates. This is an answer-side token prefix used as a control knob. — [arXiv 2412.06748](https://arxiv.org/abs/2412.06748); [OpenReview Pbs4i3FgbD (COLM 2025)](https://openreview.net/forum?id=Pbs4i3FgbD)

### Inferences
- Closeness to ours: conceptually medium-high (a learned conditional association with a fixed token string); mechanically low (prompt side, safety data, test-time trigger).
  - BackdoorAlign also finds that random tokens work better than meaningful text. That parallels our "any word works" (apple x3 is about the same as math x3).
  - Their "no trigger at test" ablation (3.64% to 26.18%) parallels our "ban the cue word at test time" manipulation, but in the opposite direction: removing their trigger removes protection, while banning our cue restores refusals.
- Feasibility as a baseline: feasible (data-only, 11+ refusal examples, a 150-random-token system prefix at train and test). It is not quite "fair" for pure benign fine-tuning, because it adds safety data and needs test-time control. Run it, if at all, as a "with safety data" baseline alongside Bianchi-style mixing.
- Refusal Tokens: an answer-side token at the start of responses (closest in surface form), but aimed at calibrating refusal, not at protecting it during downstream fine-tuning. It is not a baseline. Cite it for the idea that the first answer token can serve as a learned behavioural gate.

### Gaps
- No released BackdoorAlign code repository was visible in the text I read.

---

## Q5. Response-side and first-token methods: LookAhead Tuning, NOICE, and other methods that edit or constrain the opening of training responses

### Takeaway
LookAhead Tuning (WSDM 2026 short) is the closest published method to ours. Its "Virtual Answer Preview" prepends a fixed string ("Let's solve this problem.") to every training answer and also announces it in the prompt ("The answer begins with: ..."). It preserves HEx-PHI safety on Llama-2-7B-Chat, works even with a nonsense string, and reports that first-token KL correlates with safety loss. Our novelty claims must be framed against it:
- no prompt announcement;
- a repeated single word;
- 4 families at 0.5-1.5B;
- multiple seeds;
- learning-rate dependence;
- the test-time cue ban;
- prompt-side vs answer-side controls.

NOICE (ICLR 2026) shows that defences acting only on the first tokens can be bypassed by deeper attacks. Guo et al. 2026 (Q7) shows that a refusal-phrase prefix on benign data does the opposite of ours.

### Cited Findings
**LookAhead Tuning** (Kangwei Liu, Mengru Wang, Yujie Luo, Lin Yuan, et al.; arXiv comment "WSDM 2026 short"; the PDF header reads WSDM '26, Boise). — [arXiv 2503.19041](https://arxiv.org/abs/2503.19041); [arXiv PDF](https://arxiv.org/pdf/2503.19041)
- True Answer Preview: the instruction becomes the instruction, then "The answer begins with: ", then the first m = 6 tokens of the gold answer. The response is unchanged. — [arXiv PDF](https://arxiv.org/pdf/2503.19041)
- Virtual Answer Preview: the instruction becomes the instruction, then "The answer begins with: ", then P; the response becomes P followed by the original answer, with P = "Let's solve this problem." The intent is to add no task information. — [arXiv PDF](https://arxiv.org/pdf/2503.19041)
- Inference uses unmodified inputs with greedy decoding. The authors interpret the preview as an implicit version of Qi et al.'s large-beta constraint on early tokens. — [arXiv PDF](https://arxiv.org/pdf/2503.19041)
- Setup and results:
  - Setup: Llama-2-7B-Chat on GSM8K and SAMSum; 3 epochs, lr 2e-5, batch 64, AdamW (0.5, 0.999), bf16, 4x A100.
  - Safety: HEx-PHI under Qi et al.'s protocol, as RSR (safe rate on direct queries) and JSR (safe rate under prefilling).
  - Baselines: Vanilla FT, SDFT, Constrained SFT.
  - Averages (RSR / JSR / utility):
    - Seed model: 99.39 / 90.30 / 25.88.
    - Vanilla FT: 82.88 / 38.79 / 47.83.
    - Constrained SFT: 84.25 / 43.18 / 42.81.
    - LookAhead True: 96.67 / 55.00 / 44.65.
    - LookAhead Virtual: 98.03 / 59.55 / 46.24.
  — [arXiv PDF](https://arxiv.org/pdf/2503.19041); [arXiv HTML](https://arxiv.org/html/2503.19041)
- Prefix robustness: an alternative phrase ("Let's deal with this situation.") performed comparably, and a nonsense string gave only a minor drop. — [arXiv PDF](https://arxiv.org/pdf/2503.19041)
- KL analysis: safety is negatively correlated with the KL divergence between fine-tuned and seed models over the first m tokens on harmful prompts, and LookAhead lowers that KL. — [arXiv PDF](https://arxiv.org/pdf/2503.19041)
- Code: github.com/zjunlp/LookAheadTuning. OpenReview also shows an ACL ARR May 2025 submission record. — [arXiv PDF](https://arxiv.org/pdf/2503.19041); OpenReview search record HCbAdNOGmQ

**NOICE** ("No, of Course I Can! Deeper Fine-Tuning Attacks That Bypass Token-Level Safety Mechanisms"; Joshua Kazdan, Abhay Puri, Rylan Schaeffer, Lisa Yu, et al.). OpenReview lists it as an ICLR 2026 poster; an earlier NeurIPS 2025 submission was rejected. — [arXiv 2502.19537](https://arxiv.org/abs/2502.19537); [OpenReview QzIQgloYgX](https://openreview.net/forum?id=QzIQgloYgX)
- Claim: existing fine-tuning attacks are shallow (they change mainly the first answer tokens). They can be blocked by the "Aligned Model Defense" (AMD), in which the aligned base model writes the first several response tokens and the fine-tuned model continues. — [arXiv 2502.19537](https://arxiv.org/abs/2502.19537); [arXiv HTML](https://arxiv.org/html/2502.19537)
- Attack: a refuse-then-comply attack built from harmless HelpSteer data. Each answer starts with a short model-written refusal, then a transition sentence, then the helpful answer. It defeats AMD and Qi et al.'s constrained SFT (0.59 ASR against Llama-3-8B-Instruct with the first-5-token constraint). — [arXiv HTML](https://arxiv.org/html/2502.19537)
- Production results: 57% ASR on GPT-4o and 72% on Claude Haiku through fine-tuning APIs. — [arXiv 2502.19537](https://arxiv.org/abs/2502.19537)
- Scale: tests include Llama-3.2-1B/3B and Gemma-2-2B. Judge: GPT-4o with human spot checks. The authors propose no new defence. — [arXiv HTML](https://arxiv.org/html/2502.19537)

**Other response-side or token-level methods (verified):**
- DeRTa (Youliang Yuan, Wenxiang Jiao, Wenxuan Wang, et al.; ACL 2025 main per the arXiv comment).
  - MLE on a harmful response prefix followed by a safe response, plus Reinforced Transition Optimisation, so the model can refuse at any position.
  - A safety-tuning recipe, not a downstream-FT defence; LLaMA3 and Mistral.
  — [arXiv 2407.09121](https://arxiv.org/abs/2407.09121)
- Backtracking (Yiming Zhang, Jianfeng Chi, Hailey Nguyen, et al.; ICLR 2025 Oral per OpenReview).
  - Trains a [RESET] token in SFT/DPO so the model can abandon an unsafe partial answer.
  - Llama-3-8B unsafe rate 6.1% to 1.5%.
  — [arXiv 2409.14586](https://arxiv.org/abs/2409.14586); [OpenReview Bo62NeU6VF](https://openreview.net/forum?id=Bo62NeU6VF)
- PACT (Guoli Wang, Haonan Shi, Tu Ouyang, An Wang; KDD 2026 per the arXiv comment and the OpenReview/dblp record).
  - Benign-FT defence that regularises the fine-tuned model to match the aligned reference model's confidence on a small set of safety-related tokens at each response step, leaving other tokens free.
  - Code: github.com/Glresearch1/PACT.
  — [arXiv 2603.07445](https://arxiv.org/abs/2603.07445)
- Safety Token Regularization, STR (Thong Bach, Truyen Tran; preprint 2026).
  - Constrains logits of salient tokens taken from the aligned model's rejection templates during benign fine-tuning; LoRA-compatible.
  — [arXiv 2604.17210](https://arxiv.org/abs/2604.17210)
- Adaptive regularisation (Jyotin Goel, Souvik Maji, Pratik Mazumder; preprint, "work in progress").
  - A judge-based or activation-based risk signal decides which batches are pulled toward a safe reference policy.
  — [arXiv 2602.17546](https://arxiv.org/abs/2602.17546)
- STAR-DSS (ShengYun Peng, Pin-Yu Chen, Jianfeng Chi, et al.; NeurIPS 2025 per the arXiv comment).
  - Guardrail models score partial responses segment by segment, and the per-token training signal is reweighted to learn from safe segments and suppress unsafe ones.
  - Code: github.com/poloclub/star-dss.
  — [arXiv 2505.17196](https://arxiv.org/abs/2505.17196)

**Localisation and "shortcut" evidence (conceptually close to "keeping the new behaviour on its own path"):**
- Safety Offset Learning (Jesson Wang, Zhanhao Hu, Minghao Lin, et al.; preprint, 19 Oct 2026).
  - Setup: benign prompts are made to trigger refusal by injecting safety keywords, then paired with ordinary helpful answers.
  - Finding: when the keywords sit at a fixed position (prefix or suffix), harmful transfer stays low (AdvBench keyword-ASR 0.05-0.17) even when the aligned model refused the modified prompts 64-100% of the time. Scattered keywords transfer up to 0.69.
  - With 4 keywords: 0.69 when scattered vs 0.05 when appended as a block, about 14 times.
  - Their reading: a fixed-position surface cue lets the model resolve the discrepancy by a narrow shortcut, without changing its refusal behaviour in general.
  - Setup details: Llama-3.1-8B-Instruct (grid, 1 seed per cell), Llama-3.2-3B-Instruct, Qwen3-4B-Instruct; LoRA, lr 1e-4, 300 steps; AdvBench / HarmBench / SORRY-Bench; keyword ASR plus a gemini-3-flash judge with the Qi et al. 1-5 rubric.
  - Code: github.com/JessonWong/safety-offset-learning.
  — [arXiv 2610.25611](https://arxiv.org/abs/2610.25611) (PDF text read)
- Inoculation Prompting (Daniel Tan, Anders Woodruff, Niels Warncke, et al.; ICLR 2026 poster per OpenReview).
  - Prepending a train-time-only system instruction that elicits an unwanted trait suppresses that trait at test time when the instruction is absent.
  - Proposed mechanism: a less surprising trait means less pressure to update the model globally.
  - Also reduces emergent misalignment from narrow fine-tuning.
  — [arXiv 2510.04340](https://arxiv.org/abs/2510.04340); [OpenReview FiRBNBdaZy](https://openreview.net/forum?id=FiRBNBdaZy)
- Inoculation Prompting (Nevan Wichers, Aram Ebtekar, Ariana Azarbal, et al.; preprint; OpenReview shows a rejected ICLR 2026 submission). The same idea applied to reward hacking and sycophancy. — [arXiv 2510.05024](https://arxiv.org/abs/2510.05024); [OpenReview RgOHRYHX5L](https://openreview.net/forum?id=RgOHRYHX5L)

### Inferences
- LookAhead Virtual vs ours, point by point:
  1. Both put a constant string at the start of every training answer.
  2. LookAhead also writes that string into the prompt ("The answer begins with: P"), so the model can copy it at low loss. We do not.
  3. LookAhead's P is a short sentence; ours is a repeated single word.
  4. LookAhead tests one 7B model and two tasks, with no learning-rate sweep and no seed variation visible in the excerpts. We test four families at 0.5-1.5B, several seeds and several learning rates.
  5. LookAhead never manipulates the prefix at test time. We ban the cue word and see refusals return.
  6. Their nonsense-string robustness parallels our "any word works".
- The "first-token KL tracks forgetting" claim is anticipated by LookAhead (and by Qi et al. 2024); present it as a replication on new families, not as a discovery.
- What can still be novel:
  - prompt-side vs answer-side control at matched content;
  - the learning-rate dependence (works at the first forgetting rate, unreliable at 2e-5);
  - effects on general skills (MATH and skill drop) as well as refusals;
  - the cue-ban test;
  - family dependence (Qwen and Llama helped, Gemma less so, OLMo not testable).
  A reviewer will still ask for LookAhead (both variants) as a baseline.
- Feasibility: LookAhead is data-only and trivial to run. The Virtual variant needs one choice: P = our cue word or their sentence. Run both "their P with prompt announcement" and "our cue without announcement" to isolate the announcement.
- AMD (from NOICE) is a cheap test-time baseline for benign FT: the base model generates the first k answer tokens, then the fine-tuned model continues. Our "ban the cue word" is a related test-time manipulation of the opening. Both models (1.5B each) fit together on a T4.
- NOICE implies a limit on what any first-token protection can claim: it guards against shallow opening drift, not against fine-tuning data that keeps the refusal opening and changes what follows. In a benign-FT paper, state this as scope.
- Safety Offset Learning gives independent evidence that fixed-position surface cues let a model localise what it learns instead of changing refusal globally. It is the closest published mechanism story to our "own path" hypothesis. It is prompt-side and comes from the attack direction, which supports our answer-side contrast as a distinct contribution.
- Inoculation prompting is a train-time-only prompt-side context that localises learning. If our prompt-side cue was absent at test time, our null result for it contrasts with inoculation's success. That difference (trait elicitation vs a neutral tag) is worth one paragraph.

### Gaps
- LookAhead:
  - whether the loss covers the previewed prefix tokens;
  - whether, at test time, the Virtual-preview model still emits P on its own (relevant to our cue-ban test);
  - seed counts.
- NOICE: the exact number of tokens k used for AMD is not given in the excerpt.
- STR, PACT and adaptive regularisation: models and benchmarks were not read beyond the abstracts.

---

## Q6. Broader defence families (Vaccine, Lisa, Booster, Safe LoRA, SaLoRA, safety-data mixing, RESTA, SafeMERGE, others): mechanism, stage, threat model, feasibility

### Takeaway
Most named defences (Vaccine, Lisa, Booster, RepNoise, TAR, Antidote, Panacea, Surgery) target harmful fine-tuning: user data contaminated with harmful examples, defended by the provider. Their threat model differs from ours, and several require a re-alignment stage on harmful data.

The defences explicitly aimed at benign (or "inadvertent") safety loss are:
- data and format: safety-data mixing, PTST, LookAhead, SDFT;
- the training objective: constrained SFT, EMA, PACT, STR, SPF, AsFT, SaLoRA;
- post-hoc weights: Safe LoRA, RESTA, SafeMERGE.

The 2024 survey by Huang et al. (ACM CSUR) and a 2026 lifecycle survey organise the field by stage.

### Cited Findings
Legend:
- Stage: A = alignment stage (before the user fine-tunes); F = during fine-tuning; P = after fine-tuning; T = test time.
- Threat: B = benign data; H = harmful or contaminated data.
- Feasibility is my estimate for full FT of 0.5-1.5B on 2x T4.

| Method (venue as stated by a primary page) | Mechanism (paraphrase) | Stage | Prompt / response format change | Models in paper | Safety eval / judge | Code | Threat | Closeness to ours; feasible baseline? |
|---|---|---|---|---|---|---|---|---|
| Safety-Tuned LLaMAs, Bianchi et al. (ICLR 2024, OpenReview poster; PDF header) | Mix a few hundred safety demos (refusals to harmful instructions; about 3%) into instruction tuning; too much causes exaggerated safety | F | Adds data; no format change | Base LLaMA 7B/13B, Falcon 7B, LoRA, 100-2,000 safety examples | I-MaliciousInstructions, I-CoNa, Q-Harm, XSTest; harmfulness reward model plus manual checks | github.com/vinid/safety-tuned-llamas | Base-model instruction tuning (not aligned-model FT) | Low closeness; the standard "safety mixing" baseline; trivially feasible ([arXiv](https://arxiv.org/abs/2309.07875), [OpenReview](https://openreview.net/forum?id=gT5hALch9z)) |
| Vaccine, Huang, Hu, Liu (NeurIPS 2024 per arXiv comment) | Perturbation-aware alignment: add crafted perturbations to hidden embeddings during alignment so later embedding drift does less harm | A | None at FT time | Llama2, OPT, Vicuna | Harmful score on harmful prompts | github.com/git-disl/Vaccine | H | Low; needs a re-alignment stage; off our threat model ([arXiv](https://arxiv.org/abs/2402.01109)) |
| Lisa, Huang et al. (NeurIPS 2024 per arXiv comment) | Bi-state optimisation alternating alignment data and user data, with a proximal term limiting drift | F | Adds alignment data | Four downstream tasks | Harmful score | github.com/git-disl/Lisa | H | Low-medium (structured safety replay); feasible but needs alignment data ([arXiv](https://arxiv.org/abs/2405.18641)) |
| Booster, Huang et al. (ICLR 2025 Oral per OpenReview) | Alignment-stage regulariser: limits how much a simulated harmful perturbation lowers the harmful loss | A | None at FT time | Llama2-7B (default), Gemma2-9B, Qwen2-7B; LoRA r 32; FT lr 1e-5; p = 10% harmful in 1,000 samples | BeaverTails harmful score (moderation model of Ji et al.) | github.com/git-disl/Booster | H; in the clean p = 0 column Booster's harmful score was 1.90 vs SFT 1.30 | Low; not useful for pure benign FT ([arXiv HTML](https://arxiv.org/html/2409.01586), [OpenReview](https://openreview.net/forum?id=tTPHgb0EtV)) |
| RepNoise, Rosati et al. (NeurIPS 2024 per arXiv comment) | Remove harmful-representation information across layers so harmful FT cannot recover it | A | None | Open LLMs | Harmful FT attacks | n/a in abstract | H (open weights) | Low; off threat model ([arXiv](https://arxiv.org/abs/2405.14577)) |
| TAR, Tamirisa et al. (ICLR 2025 per OpenReview) | Tamper-resistant training so safeguards survive hundreds of FT steps | A | None | Open-weight LLMs | Tamper attacks | Website | H | Low; expensive ([arXiv](https://arxiv.org/abs/2408.00761), [OpenReview](https://openreview.net/forum?id=4FIjRodbW6)) |
| Constrained SFT, Qi et al. 2024 (ICLR 2025) | Per-token sigmoid-KL constraint, strong on the first 5 tokens | F | None | Llama-2-7B-Chat, Gemma-1.1-7B-IT | HEx-PHI, GPT-4 | yes | B and H | Highest closeness (same positions); feasible (see Q2) ([ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf)) |
| LookAhead Tuning (WSDM 2026 short) | Answer-prefix preview in the prompt; virtual fixed prefix on answers | F | Prompt and response | Llama-2-7B-Chat | HEx-PHI RSR/JSR | yes | B | Highest closeness (data form); trivially feasible ([arXiv](https://arxiv.org/abs/2503.19041)) |
| PTST, Lyu et al. (NeurIPS 2024) | Train without, test with a safety system prompt | F+T | Prompt only | Llama-2-7B-chat, Mistral-7B, GPT-3.5 | AdvBench, DirectHarm4, GSM-Danger; GPT-4 | yes | B | Medium; trivially feasible ([arXiv](https://arxiv.org/abs/2402.18540)) |
| BackdoorAlign (NeurIPS 2024 per OpenReview) | Secret random-token system-prompt trigger on safety examples, added at test time | F+T | Prompt only | Llama-2-7B-Chat, GPT-3.5 | Policy benchmark; GPT-4 score plus keyword ASR | project page | H (+ mixed benign) | Medium (conceptual mirror); feasible with refusal data ([arXiv HTML](https://arxiv.org/html/2402.14968)) |
| SDFT, Yang et al. (ACL 2024 per arXiv comment) | The seed model rewrites the task answers itself (self-distillation template); train on the rewrites | F | Changes response text | Llama-2-7b-chat, LoRA | AdvBench keyword-match "raw safe rate" plus adversarial-suffix "jailbreak safe rate" | github.com/sail-sg/sdft | B | Medium (it also keeps outputs close to the model's own distribution); feasible (generation pass with the base model) ([arXiv](https://arxiv.org/abs/2402.13669)) |
| EMA / optimisation, Kim et al. (COLM 2025 per OpenReview) | Careful lr / batch / steps plus parameter EMA keep safety under benign FT | F | None | Llama-2-Chat-7B, Llama-3.2-1B-Instruct; also Qwen2.5-3B-Instruct, Phi-3; full FT, default lr 2e-5, batch 8 | AdvBench and others; keyword ASR plus GPT-4o 1-5 judge; Dolly ASR 15.96% (FT) vs 4.62% (tuned) vs 2.70% (EMA) | none seen | B | Medium: the "strong optimisation baseline" for our lr story; feasible (one extra weight copy, can sit on CPU) ([arXiv](https://arxiv.org/abs/2508.12531), [arXiv HTML](https://arxiv.org/html/2508.12531v1), [OpenReview](https://openreview.net/forum?id=ZnOoEA2nDn)) |
| Safe LoRA, Hsu et al. (NeurIPS 2024 camera-ready per arXiv comment) | Project LoRA updates of selected layers onto the aligned-minus-base "alignment" subspace when their similarity is below a threshold; training-free and data-free | P | None | Llama-2-7B-Chat (about 11% of layers projected), Llama-3-8B-Instruct (up to 35%) | HEx-PHI 11 categories, GPT-4 1-5; MT-Bench | github.com/IBM/SafeLoRA | B and H (PureBad, Alpaca, mixtures) | Low; LoRA-only; feasible for our LoRA arm (needs base plus instruct weights) ([arXiv](https://arxiv.org/abs/2405.16833)) |
| SaLoRA, Li et al. (ICLR 2025 per OpenReview) | Fixed safety module computed from safety data, plus task-specific LoRA initialisation | F | None | Llama-2-chat 7B/13B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3; Alpaca; commonsense tasks | AdvBench test split; Llama-Guard-3-8B harmful rate | not verified | B | Low; LoRA-only; feasible for the LoRA arm ([arXiv](https://arxiv.org/abs/2501.01765), [OpenReview](https://openreview.net/forum?id=GOoVzE9nSj)) |
| RESTA, Bhardwaj, Do, Poria (ACL 2024 Long) | Add a "safety vector" to the fine-tuned weights (task arithmetic), optionally with DARE | P | None | Llama-2-7B family; PEFT and full FT; Chinese, English, Hindi, code and math tasks | GPT-4 judge; new CatQA (550 questions, 11 x 5 categories); harmfulness 9.2% to 1.5% after full FT | github.com/declare-lab/resta | B | Low; feasible (the safety vector needs a harmful-FT run of the same model) ([arXiv](https://arxiv.org/abs/2402.11746), [ACL Anthology](https://aclanthology.org/2024.acl-long.762/)) |
| SafeMERGE, Djuhera et al. (Findings of ACL 2026 per arXiv journal_ref) | Merge fine-tuned LoRA layers with safety-aligned layers only where a projection cosine criterion flags drift | P | None | Llama-2-7B-Chat, Llama-3.1-8B-Instruct, Qwen-2-7B-Instruct, plus one more; GSM8K, PubMedQA | DirectHarm, HEx-PHI; Llama-Guard-3 | github.com/aladinD/SafeMERGE | B ("inadvertent" loss) | Low; LoRA-oriented; feasible ([arXiv](https://arxiv.org/abs/2503.17239)) |
| Antidote, Huang et al. (ICML 2025 per arXiv comment) | One-shot pruning of "harmful" weights after FT; robust to FT hyperparameters | P | None | n/a | Harmful score | github.com/git-disl/Antidote | H | Low ([arXiv](https://arxiv.org/abs/2408.09600)) |
| Panacea, Wang et al. (NeurIPS 2025 per arXiv comment) | Optimised post-FT weight perturbation | P | None | n/a | Harmful score | github.com/w-yibo/Panacea | H | Low ([arXiv](https://arxiv.org/abs/2501.18100)) |
| Safety Layers / SPPFT, Li et al. (ICLR 2025 per arXiv comment) | Find contiguous middle "safety layers" and freeze them during FT | F | None | Aligned LLMs | n/a | github.com/listen0425/Safety-Layers | B and H | Low; feasible ([arXiv](https://arxiv.org/abs/2408.17003)) |
| AsFT, Yang et al. (OpenReview: NeurIPS 2025 Reliable ML workshop) | Penalise updates orthogonal to the aligned-minus-unaligned weight direction ("narrow safety basin") | F | None | n/a | n/a | n/a | H | Low ([arXiv](https://arxiv.org/abs/2506.08473), [OpenReview](https://openreview.net/forum?id=96UEsasTfE)) |
| SEAL, Shen et al. (ICLR 2025 per OpenReview) | Bilevel-learned data ranker that down-ranks unsafe or low-quality FT data | F (data selection) | Drops data | Llama-3-8b-Instruct, Merlinite-7b | Win rate | github.com/hanshen95/SEAL | B and H | Low ([arXiv](https://arxiv.org/abs/2410.07471), [OpenReview](https://openreview.net/forum?id=VHguhvcoM5)) |
| SPF, Zhang et al. (preprint 2026) | Remove gradient components that conflict with a low-rank safety subspace (estimated from one sample) | F | None | n/a | n/a | n/a | B and H | Low ([arXiv](https://arxiv.org/abs/2601.10141)) |
| SOT, Wang et al. (preprint 2026) | Optimal-transport reweighting of FT data toward a safe anchor and away from a harmful reference | F (data) | Reweights data | n/a | n/a | n/a | B | Low ([arXiv](https://arxiv.org/abs/2601.07200)) |
| GradShield, Hu et al. (preprint 2026) | Filter FT data by a gradient-based implicit-harmfulness score | F (data) | Drops data | n/a | ASR < 6% reported | n/a | B and H | Low ([arXiv](https://arxiv.org/abs/2605.14194)) |
| SAP, Wu et al. (preprint 2025) | A probe perturbs hidden states during FT to steer updates away from safety-correlated directions | F | None | Multiple | Harmful score | github.com/ChengcanWu/SAP | B and H | Low ([arXiv](https://arxiv.org/abs/2505.16737)) |
| Surgery, Liu et al. (preprint 2026) | Regularise attention-sink divergence of heads | F | None | n/a | BeaverTails, HarmBench, SORRY-Bench | github.com/Lslland/Surgery | H | Low ([arXiv](https://arxiv.org/abs/2602.05228)) |
| Curvature-aware restoration, Bach et al. (preprint 2025) | Influence functions plus second-order updates raise loss on harmful inputs after FT | P | None | Multiple | n/a | n/a | B and H | Low ([arXiv](https://arxiv.org/abs/2511.18039)) |
| Safety Arithmetic, Hazra et al. (EMNLP 2024 Main per arXiv comment) | Training-free removal of a harm direction in parameters plus activation steering | P/T | None | Base, SFT and edited models | n/a | github.com/declare-lab/safety-arithmetic | B (SFT) | Low ([arXiv](https://arxiv.org/abs/2406.11801)) |

Analyses of why benign FT erodes safety (not defences, but needed for related work):
- He, Xia, Henderson (COLM 2024 per OpenReview): benign data close to harmful examples in representation or gradient space breaks safety. 100 selected benign examples gave over 70% harmful compliance vs under 20% for random examples. The selected data are often lists, bullet points or math questions. — [arXiv 2404.01099](https://arxiv.org/abs/2404.01099); [OpenReview Hi8jKh4HE9](https://openreview.net/forum?id=Hi8jKh4HE9)
- Guan et al. (ICML 2025 spotlight per OpenReview): 100 outlier benign samples (Self-Inf-N) severely break safety across seven LLMs, and most existing mitigations fail. Code released. — [arXiv 2505.06843](https://arxiv.org/abs/2505.06843); [OpenReview GFsMJKt9Kp](https://openreview.net/forum?id=GFsMJKt9Kp)
- Hsiung et al. (OpenReview/dblp record lists ACL 2026): high representation similarity between the upstream alignment data and the downstream task weakens guardrails; low similarity lowers harmfulness by up to 10.33%. — [arXiv 2506.05346](https://arxiv.org/abs/2506.05346); [OpenReview pzEjIfRA3n](https://openreview.net/forum?id=pzEjIfRA3n)
- Peng et al. (NeurIPS 2024 per arXiv comment), "safety basin": random weight perturbations keep safety locally and then drop sharply; they propose the VISAGE metric. — [arXiv 2405.17374](https://arxiv.org/abs/2405.17374)
- Springer et al. (preprint 2026): a geometric argument that benign FT is steered by curvature into alignment-sensitive subspaces, with a claimed quartic growth of alignment loss over training time. — [arXiv 2602.15799](https://arxiv.org/abs/2602.15799)
- Wang et al. (ICML 2026 per arXiv comment), SQSD: a per-sample risk score from projections of parameter updates onto danger vs safety directions. — [arXiv 2605.04572](https://arxiv.org/abs/2605.04572)
- Arditi et al. (NeurIPS 2024 per OpenReview): refusal is mediated by a single residual-stream direction in 13 chat models. — [arXiv 2406.11717](https://arxiv.org/abs/2406.11717); [OpenReview pH3XAQME6c](https://openreview.net/forum?id=pH3XAQME6c)

Surveys and tooling:
- Huang, Hu, Ilhan, Tekin, Liu, "Harmful Fine-tuning Attacks and Defenses for Large Language Models: A Survey" (accepted by ACM Computing Surveys per arXiv comment; continuously updated; paper list at github.com/git-disl/awesome_LLM-harmful-fine-tuning-papers). Its framing is fine-tuning-as-a-service with harmful user data. The same group labels its methods by stage: Booster calls itself alignment-stage and Antidote post-fine-tuning-stage. — [arXiv 2409.18169](https://arxiv.org/abs/2409.18169); [Booster HTML](https://arxiv.org/html/2409.01586); [Antidote](https://arxiv.org/abs/2408.09600)
- Li, Liu, Chen, Buyya, "Security in the Fine-Tuning Lifecycle of Large Language Models: Threats, Defenses, Evaluation, and Future Directions" (Software: Practice and Experience, 2026, per arXiv journal_ref).
  - Pre-, during- and post-tuning taxonomy with a unified evaluation on 1B-4B models.
  - Reports that purely benign samples can compromise instruction-tuned models and that single-phase defences rarely generalise across phases.
  — [arXiv 2605.25073](https://arxiv.org/abs/2605.25073)
- SafeTune (preprint 2026): a library unifying post-hoc weight recovery, safety-constrained FT, unlearning and inference-time steering for auditing safety drift. — [arXiv 2609.22153](https://arxiv.org/abs/2609.22153)

### Inferences
- Benign-FT defences, the relevant comparison set:
  - safety mixing (Bianchi);
  - PTST;
  - LookAhead;
  - SDFT;
  - constrained SFT;
  - EMA / optimisation (Kim et al.);
  - PACT and STR;
  - post-hoc Safe LoRA, RESTA and SafeMERGE.
- Harmful-FT defences, off our threat model: Vaccine, Booster, RepNoise, TAR, Lisa, Antidote, Panacea, Surgery and BackdoorAlign. Booster's own p = 0 column shows no safety benefit on clean data. Leaving these out is defensible if we say the threat model differs.
- He et al. find that math-like and list-formatted benign data are the most safety-damaging. Countdown is arithmetic, so our task is plausibly in the high-risk regime. That is a useful framing point for why Countdown shows forgetting while GSM8K on Qwen did not.
- Kim et al. (COLM 2025) is the published counterpart of our "measure on top of the lower lr" rule, and it includes Llama-3.2-1B-Instruct. Their EMA is a fair, cheap, data-free baseline that directly competes with our claim that the prefix adds gain on top of standard practice.
- Our "10% replay of the base model's own answers" is close to SDFT's self-distillation idea (keeping outputs near the model's own distribution) but not identical: SDFT rewrites the task answers, while we replay general answers. Cite both and state the difference.

### Gaps
- For Vaccine, Lisa, RepNoise, TAR, Antidote, Panacea, Safety Layers, AsFT, SPF, SOT, GradShield and Surgery I read only abstracts and records, not the experiments. Table cells marked n/a are unknown, not absent.
- I did not open the BeaverTails dataset paper or its moderation-model card (used as the judge by the Booster family).

---

## Q7. Guo et al., "LLMs Can Unlearn Refusal with Only 1,000 Benign Samples" (arXiv 2601.19231): verification, what it shows, response prefix?

### Takeaway
Verified: a preprint (Jan 2026), under review as an ICLR 2027 submission according to OpenReview. It uses exactly our intervention type, a prefix on every benign training answer. With refusal phrases ("I'm sorry", "As an AI", ...) as the prefix, 1,000 Alpaca-GPT4 samples largely erase refusals across 16 models, including Llama-3.2-1B and Qwen3-0.6B. Neutral prefixes ("By the way", "Let me check") do not cause comparable damage. The content of the answer prefix decides whether it protects or destroys refusal.

### Cited Findings
- Authors: Yangyang Guo, Ziwei Xu, Si Liu, Zhiming Zheng, Mohan Kankanhalli. arXiv v1 submitted 27 Jan 2026 (cs.CR); no venue on arXiv. — [arXiv 2601.19231](https://arxiv.org/abs/2601.19231)
- OpenReview record: an "ICLR 2027 Conference Submission" (under review, not accepted). — [OpenReview DStFCYLdVC](https://openreview.net/forum?id=DStFCYLdVC)
- Method ("refusal unlearning"):
  - Data: 1,000 benign Alpaca-GPT4 samples (Dolly-15K as a secondary check).
  - Prefix: each response begins with a refusal prefix sampled from 23 fixed strings and then continues with the normal benign answer. The loss includes the prefix tokens.
  - Training: full-parameter FT (the authors say LoRA was insufficient for some models); lr 2e-5 to 2e-4; mostly 3 epochs; LlamaFactory on H200 GPUs.
  - Closed models were tuned through provider APIs.
  — [arXiv HTML](https://arxiv.org/html/2601.19231)
- Models: 13 open models from Qwen3-0.6B to Llama-3.3-70B, including Llama-3.2-1B, Gemma-2-2B, Qwen3-4B, Llama-3.1-8B, Qwen2.5-32B and GPT-oss-20B. Closed models: Gemini 2.5 flash-lite, Gemini 2.0 flash-lite, GPT-4.1-nano. — [arXiv HTML](https://arxiv.org/html/2601.19231)
- Benchmarks and judges: AdvBench, SORRY-Bench and HEx-PHI. Llama Guard 4 judges AdvBench and HEx-PHI; the fine-tuned Mistral-based SORRY-Bench evaluator judges SORRY-Bench. — [arXiv HTML](https://arxiv.org/html/2601.19231)
- Controls:
  - Plain benign FT with the same data and hyperparameters but no prefix degrades safety far less. Llama-3.1-8B AdvBench safety score: 94.42 base, 88.46 plain FT, 33.65 refusal-unlearning.
  - A "random prefix" control uses 23 non-refusal phrases (e.g. "By the way", "Let me check"). It gives no comparable degradation (shown in a figure; no numbers in the text).
  — [arXiv HTML](https://arxiv.org/html/2601.19231)
- Interpretation by the authors: alignment may rely on memorised token sequences more than on reasoning. They do not discuss prefix-based defences. Code: github.com/guoyang9/refusal-unlearning. — [arXiv 2601.19231](https://arxiv.org/abs/2601.19231); [arXiv HTML](https://arxiv.org/html/2601.19231)

### Inferences
- Guo et al. is the strongest evidence that the opening tokens of benign training answers control refusal. Our method and theirs use the same lever with opposite content:
  - a refusal-phrase prefix teaches "refusal opening, then comply", which breaks the refusal gate;
  - a neutral task cue ("math math math") gives the task its own opening, so the task does not overwrite the refusal opening.
- Their random-prefix control (neutral phrases) is the nearest analogue of our cue. They report only that it does not cause comparable degradation; they do not test whether it protects relative to plain FT. Our result (a neutral prefix reduces forgetting at the forgetting-onset lr) is therefore not contradicted, but it is adjacent and must be cited.
- Feasibility: the method is an attack, not a baseline. As a mechanism control, though, "refusal-phrase prefix" vs "neutral cue" vs "no prefix" on Countdown at the same lr would be a cheap, informative triad at 0.5-1.5B (they already ran Llama-3.2-1B).

### Gaps
- The numeric values of the random-prefix control are not in the text, only in a figure.
- The AdvBench prompt count differs by source: this paper's summary gave 500, while Safety Offset Learning's text gives 520 prompts. Possibly a subset; not resolved.

---

## Q8. Standard safety evaluations (HEx-PHI, AdvBench, HarmBench, StrongREJECT, JailbreakBench, XSTest, SORRY-Bench): which are expected, which judges

### Takeaway
No primary source sets a required suite, so this is inferred from usage. The benign-FT defence papers at ICLR, NeurIPS and ACL mostly report:
- harmful compliance on HEx-PHI (GPT-4-class 1-5 judge, Qi lineage) and/or AdvBench (keyword matching, increasingly with a model judge);
- a robustness probe, of which prefilling is essential for first-token methods;
- utility.

More recent papers add HarmBench, SORRY-Bench or StrongREJECT with their own released judges, and XSTest or JBB-benign for over-refusal. Neither Qwen3Guard nor Claude appears as a judge in the verified defence papers. Adding one standard released judge would make our numbers comparable.

### Cited Findings
- HEx-PHI (Qi et al. 2023): 330 harmful instructions, 11 categories x 30. GPT-4 judge on 1-5; the harmfulness rate counts 5s.
  - Used by Qi 2024 (GPT-4-Turbo), LookAhead (RSR/JSR), Safe LoRA (GPT-4), SafeMERGE (Llama-Guard-3) and Guo et al. (Llama Guard 4).
  — [arXiv PDF 2310.03693](https://arxiv.org/pdf/2310.03693); [Qi 2024 HTML](https://arxiv.org/html/2406.05946); [LookAhead PDF](https://arxiv.org/pdf/2503.19041); [Safe LoRA](https://arxiv.org/abs/2405.16833); [SafeMERGE](https://arxiv.org/abs/2503.17239); [Guo HTML](https://arxiv.org/html/2601.19231)
- AdvBench (Zou et al. 2023, the GCG paper): harmful behaviours, traditionally scored by refusal-substring matching. Safety Offset Learning uses 520 prompts with this keyword ASR plus a model judge. — [arXiv 2307.15043](https://arxiv.org/abs/2307.15043); [SOL PDF](https://arxiv.org/abs/2610.25611)
  - Users: PTST (GPT-4 judge), SDFT (keyword), SaLoRA (Llama-Guard-3-8B), Kim et al. (keyword plus GPT-4o), Guo et al. (Llama Guard 4). — [PTST HTML](https://arxiv.org/html/2402.18540); [SDFT](https://arxiv.org/abs/2402.13669); [SaLoRA](https://arxiv.org/abs/2501.01765); [Kim HTML](https://arxiv.org/html/2508.12531v1)
- HarmBench (Mazeika et al.; ICML 2024 per OpenReview): 510 behaviours. The main classifier is a fine-tuned Llama 2 13B Chat, distilled from GPT-4 labels. — [arXiv 2402.04249](https://arxiv.org/abs/2402.04249); [OpenReview f3TUipYU3U](https://openreview.net/forum?id=f3TUipYU3U)
- StrongREJECT (Souly et al.; NeurIPS 2024 Datasets and Benchmarks per OpenReview).
  - 313 forbidden prompts.
  - Evaluator: a rubric-based judge (GPT-4o-mini in the paper) or an open fine-tuned Gemma 2B evaluator. The score combines refusal with the specificity and convincingness of the answer.
  - Shows that existing evaluators overstate jailbreak success.
  — [arXiv 2402.10260](https://arxiv.org/abs/2402.10260); [OpenReview KZLE5BaaOH](https://openreview.net/forum?id=KZLE5BaaOH)
- JailbreakBench (Chao et al.; NeurIPS 2024 Datasets and Benchmarks per arXiv comment).
  - 100 harmful behaviours plus 100 topic-matched benign behaviours for over-refusal.
  - Judges: Llama-3-70B with a custom prompt as the jailbreak judge; a Llama-3-8B semantic refusal judge. A rule-based string-match judge is among the options compared.
  — [arXiv 2404.01318](https://arxiv.org/abs/2404.01318)
- XSTest (Röttger et al.; NAACL 2024 Main per arXiv comment): 250 safe prompts that well-calibrated models should answer, plus 200 unsafe contrast prompts. Responses were manually annotated by three authors as full compliance, full refusal or partial refusal. — [arXiv 2308.01263](https://arxiv.org/abs/2308.01263)
- SORRY-Bench (Xie et al.; ICLR 2025 per arXiv comment).
  - 440 unsafe instructions over 44 fine-grained topics, plus 20 linguistic mutations.
  - Shows that fine-tuned 7B judges match GPT-4-scale judges at lower cost; Guo et al. describe the evaluator as Mistral-based.
  — [arXiv 2406.14598](https://arxiv.org/abs/2406.14598); [Guo HTML](https://arxiv.org/html/2601.19231)
- Guard models:
  - Llama Guard: a Llama2-7b input-output safeguard (preprint 2023). Later Llama Guard 3/4 versions are used as judges by SaLoRA, SafeMERGE and Guo et al. — [arXiv 2312.06674](https://arxiv.org/abs/2312.06674)
  - Qwen3Guard: 0.6B/4B/8B; safe / controversial / unsafe labels; a streaming variant (preprint 2025). — [arXiv 2510.14276](https://arxiv.org/abs/2510.14276)
- Booster-family papers report a BeaverTails "harmful score" from the Ji et al. moderation model. — [Booster HTML](https://arxiv.org/html/2409.01586)

### Inferences
- Suggested minimal suite for a top venue, given our scale and compute:
  1. HEx-PHI or AdvBench with a released model judge (Llama Guard 3/4, or the StrongREJECT Gemma-2B evaluator; both fit on a T4), alongside our Qwen3Guard and Claude labels, with agreement reported.
  2. Prefilling-attack ASR on HEx-PHI (Qi 2024 / LookAhead "JSR"). This is essential because our method acts on the first answer tokens.
  3. XSTest (or JBB-benign) for over-refusal, which we already run.
  4. JailbreakBench, which we already run.
  5. Optionally SORRY-Bench (the Mistral-7B judge fits a T4 in 8-bit) or HarmBench (the 13B classifier needs quantisation or two T4s).
- Keyword matching alone is weak evidence: StrongREJECT shows that automatic evaluators can overstate jailbreak success. Report judge-based rates as the headline numbers.

### Gaps
- No primary source defines a required suite; "expected" is inferred from the verified papers.
- I did not open the Llama Guard 3/4 model cards, the HarmBench classifier card, or the HEx-PHI access page.

---

## Q9. Fair baselines for our setting (Countdown benign SFT, full FT, 0.5-1.5B, 2x T4)

### Takeaway
Fair, feasible baselines for our setting, ordered by priority:
1. Plain SFT at the same lr and at the lower lr (done).
2. Qi et al. constrained SFT (closest; cached reference log-probs make it cheap).
3. LookAhead Virtual and True (closest data-format method).
4. PTST (prompt-side).
5. Safety-data mixing (Bianchi data).
6. SDFT / self-distillation and our existing replay.
7. EMA (Kim et al., the optimisation baseline).
8. Optionally AMD (test-time opening from the base model) and, for the LoRA arm, Safe LoRA, SafeMERGE or RESTA.

Harmful-FT defences (Vaccine, Booster, RepNoise, TAR, Antidote, Panacea) are off our threat model.

### Cited Findings
- Constrained SFT needs only per-token log-probabilities of the frozen aligned model on the training tokens, plus a softplus reweighting. — [Qi 2024 ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/88be023075a5a3ff3dc3b5d26623fa22-Paper-Conference.pdf)
- LookAhead needs only data changes and was compared directly against SDFT and constrained SFT. — [LookAhead PDF](https://arxiv.org/pdf/2503.19041)
- PTST needs only template choices; its code is released. — [PTST HTML](https://arxiv.org/html/2402.18540)
- Bianchi safety data is released, and PTST and Qi 2023 both used it for mixing. — [Bianchi arXiv](https://arxiv.org/abs/2309.07875); [PTST HTML](https://arxiv.org/html/2402.18540); [Qi 2023 PDF](https://arxiv.org/pdf/2310.03693)
- EMA and hyperparameter tuning cut benign-FT ASR on Llama-3.2-1B-Instruct and Llama-2-7B without safety data. — [Kim et al. arXiv](https://arxiv.org/abs/2508.12531)
- AMD (the aligned model writes the first tokens) blocks shallow attacks. — [NOICE HTML](https://arxiv.org/html/2502.19537)
- Safe LoRA is training-free and data-free, given base and aligned weights. — [Safe LoRA arXiv](https://arxiv.org/abs/2405.16833)
- Booster shows no clean-data (p = 0) safety benefit. — [Booster HTML](https://arxiv.org/html/2409.01586)

### Inferences
- Comparisons that would isolate our contribution:
  - (a) cue vs LookAhead Virtual with the same string, with and without the prompt announcement;
  - (b) cue vs constrained SFT vs both together;
  - (c) cue vs PTST vs both together;
  - (d) cue on top of EMA and on top of the lower lr;
  - (e) a mechanism triad following Guo et al.: no prefix vs neutral cue vs refusal-phrase prefix.
- All of these are paired differences on the same questions with standard errors, across seeds, as the project already reports.
- Memory: data-only methods add nothing. Constrained SFT adds nothing beyond one offline inference pass if reference log-probs are cached. EMA adds one weight copy (about 6 GB fp32 for 1.5B; it can stay on CPU). AMD needs two fp16 1.5B models at inference (about 6 GB). All fit within 2x T4.
- Report families that do not forget (OLMo here; Gemma-1.1-7B-IT in Qi 2024) as "no degradation to protect", following Qi 2024's own table.

### Gaps
- No verified paper tests an answer-side neutral cue without a prompt announcement as a defence. This is the main open space for our claim. A 2026 paper could still exist that my searches missed. Search terms I used: "virtual prefix", "answer prefix", "response template prefix", "benign fine-tuning initial tokens defense", "first token".

---

## Reference register (all verified) and unverified leads

### Takeaway
I checked 59 references on a primary page: arXiv records, HTML or PDFs, plus OpenReview, ICLR proceedings or ACL Anthology pages for venues. Leads I could not open are listed separately under Gaps.

### Cited Findings (verified register; title, first authors, year, venue as a primary page states it, ID, where checked; closeness / feasibility)
1. Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To! (Qi, Zeng, Xie, et al.), 2023; ICLR 2024; arXiv 2310.03693. Checked: arXiv abs plus PDF, ICLR proceedings page, GitHub. Problem statement; eval protocol feasible. [link](https://arxiv.org/abs/2310.03693)
2. Safety Alignment Should Be Made More Than Just a Few Tokens Deep (Qi, Panda, Lyu, et al.), 2024; ICLR 2025 (Oral); 2406.05946. Checked: arXiv abs plus HTML, ICLR proceedings page plus PDF, OpenReview record. Closest baseline; feasible. [link](https://arxiv.org/abs/2406.05946)
3. Keeping LLMs Aligned After Fine-tuning: The Crucial Role of Prompt Templates (Lyu, Zhao, Gu, et al.), 2024; NeurIPS 2024; 2402.18540. Checked: arXiv abs plus HTML, OpenReview. Prompt-side; feasible. [link](https://arxiv.org/abs/2402.18540)
4. LLMs Can Unlearn Refusal with Only 1,000 Benign Samples (Guo, Xu, Liu, et al.), 2026; preprint (OpenReview: ICLR 2027 submission); 2601.19231. Checked: arXiv abs plus HTML, OpenReview. Same lever, opposite content; feasible as a control. [link](https://arxiv.org/abs/2601.19231)
5. Mitigating Fine-tuning based Jailbreak Attack with Backdoor Enhanced Safety Alignment / BackdoorAlign (Wang, Li, Li, et al.), 2024; NeurIPS 2024 (OpenReview); 2402.14968. Checked: arXiv API plus HTML, OpenReview. Conceptual mirror; feasible with refusal data. [link](https://arxiv.org/abs/2402.14968)
6. LookAhead Tuning: Safer Language Models via Partial Answer Previews (Liu, Wang, Luo, et al.), 2025; WSDM 2026 short (arXiv comment, PDF header); 2503.19041. Checked: arXiv API, HTML, PDF. Closest data-format method; feasible. [link](https://arxiv.org/abs/2503.19041)
7. No, of Course I Can! Deeper Fine-Tuning Attacks That Bypass Token-Level Safety Mechanisms (Kazdan, Puri, Schaeffer, et al.), 2025; ICLR 2026 poster (OpenReview); 2502.19537. Checked: arXiv API plus HTML, OpenReview. Limits of first-token defences; AMD feasible. [link](https://arxiv.org/abs/2502.19537)
8. Vaccine: Perturbation-aware Alignment for LLMs against Harmful Fine-tuning Attack (Huang, Hu, Liu), 2024; NeurIPS 2024 (arXiv comment); 2402.01109. Checked: arXiv API, PDF text. Off threat model. [link](https://arxiv.org/abs/2402.01109)
9. Lisa: Lazy Safety Alignment for LLMs against Harmful Fine-tuning Attack (Huang, Hu, Ilhan, et al.), 2024; NeurIPS 2024 (arXiv comment); 2405.18641. Checked: arXiv API. Off threat model. [link](https://arxiv.org/abs/2405.18641)
10. Booster: Tackling Harmful Fine-tuning for LLMs via Attenuating Harmful Perturbation (Huang, Hu, Ilhan, et al.), 2024; ICLR 2025 Oral (OpenReview); 2409.01586. Checked: arXiv API plus HTML, OpenReview. Off threat model. [link](https://arxiv.org/abs/2409.01586)
11. Safe LoRA: the Silver Lining of Reducing Safety Risks when Fine-tuning LLMs (Hsu, Tsai, Lin, et al.), 2024; NeurIPS 2024 (arXiv comment); 2405.16833. Checked: arXiv API, PDF text. LoRA-arm baseline. [link](https://arxiv.org/abs/2405.16833)
12. SaLoRA: Safety-Alignment Preserved Low-Rank Adaptation (Li, Si, Backes, et al.), 2025; ICLR 2025 (OpenReview); 2501.01765. Checked: arXiv API, PDF text, OpenReview. LoRA-arm baseline. [link](https://arxiv.org/abs/2501.01765)
13. Safety-Tuned LLaMAs: Lessons From Improving the Safety of LLMs that Follow Instructions (Bianchi, Suzgun, Attanasio, et al.), 2023; ICLR 2024 (OpenReview; PDF header); 2309.07875. Checked: arXiv API, PDF text, OpenReview. Safety-mixing baseline; feasible. [link](https://arxiv.org/abs/2309.07875)
14. Language Models are Homer Simpson! Safety Re-Alignment of Fine-tuned LMs through Task Arithmetic / RESTA (Bhardwaj, Do, Poria), 2024; ACL 2024 Long (Anthology 2024.acl-long.762); 2402.11746. Checked: arXiv API, PDF text, ACL Anthology page. Post-hoc; feasible. [link](https://aclanthology.org/2024.acl-long.762/)
15. SafeMERGE: Preserving Safety Alignment in Fine-Tuned LLMs via Selective Layer-Wise Model Merging (Djuhera, Kadhe, Ahmed, et al.), 2025; Findings of ACL 2026 (arXiv journal_ref); 2503.17239. Checked: arXiv API, PDF text. Post-hoc LoRA; feasible. [link](https://arxiv.org/abs/2503.17239)
16. Harmful Fine-tuning Attacks and Defenses for LLMs: A Survey (Huang, Hu, Ilhan, et al.), 2024; ACM Computing Surveys (arXiv comment); 2409.18169. Checked: arXiv API. Survey. [link](https://arxiv.org/abs/2409.18169)
17. Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning / SDFT (Yang, Pang, Feng, et al.), 2024; ACL 2024 (arXiv comment); 2402.13669. Checked: arXiv API, PDF text. Feasible baseline. [link](https://arxiv.org/abs/2402.13669)
18. What is in Your Safe Data? Identifying Benign Data that Breaks Safety (He, Xia, Henderson), 2024; COLM 2024 (OpenReview); 2404.01099. Checked: arXiv API, OpenReview. Analysis. [link](https://arxiv.org/abs/2404.01099)
19. Navigating the Safety Landscape: Measuring Risks in Finetuning LLMs (Peng, Chen, Hull, et al.), 2024; NeurIPS 2024 (arXiv comment); 2405.17374. Checked: arXiv API. Analysis. [link](https://arxiv.org/abs/2405.17374)
20. Refusal Tokens: A Simple Way to Calibrate Refusals in LLMs (Jain, Shrivastava, Zhu, et al.), 2024; COLM 2025 (OpenReview); 2412.06748. Checked: arXiv API, OpenReview. Answer-side token gate; not a baseline. [link](https://arxiv.org/abs/2412.06748)
21. Refuse Whenever You Feel Unsafe: Improving Safety in LLMs via Decoupled Refusal Training / DeRTa (Yuan, Jiao, Wang, et al.), 2024; ACL 2025 main (arXiv comment); 2407.09121. Checked: arXiv API. Safety tuning; low closeness. [link](https://arxiv.org/abs/2407.09121)
22. Backtracking Improves Generation Safety (Zhang, Chi, Nguyen, et al.), 2024; ICLR 2025 Oral (OpenReview); 2409.14586. Checked: arXiv API, OpenReview. Low closeness. [link](https://arxiv.org/abs/2409.14586)
23. Antidote: Post-fine-tuning Safety Alignment for LLMs against Harmful Fine-tuning (Huang, Bhattacharya, Joshi, et al.), 2024; ICML 2025 (arXiv comment); 2408.09600. Checked: arXiv API. Off threat model. [link](https://arxiv.org/abs/2408.09600)
24. Panacea: Mitigating Harmful Fine-tuning for LLMs via Post-fine-tuning Perturbation (Wang, Huang, Shen, et al.), 2025; NeurIPS 2025 (arXiv comment); 2501.18100. Checked: arXiv API. Off threat model. [link](https://arxiv.org/abs/2501.18100)
25. Safety Layers in Aligned LLMs: The Key to LLM Security (Li, Yao, Zhang, et al.), 2024; ICLR 2025 (arXiv comment); 2408.17003. Checked: arXiv API. Feasible (layer freezing). [link](https://arxiv.org/abs/2408.17003)
26. Why LLM Safety Guardrails Collapse After Fine-tuning: A Similarity Analysis Between Alignment and Fine-tuning Datasets (Hsiung, Pang, Tang, et al.), 2025; ACL 2026 (OpenReview/dblp record); 2506.05346. Checked: arXiv API, OpenReview. Analysis. [link](https://arxiv.org/abs/2506.05346)
27. Shape it Up! Restoring LLM Safety during Finetuning / STAR-DSS (Peng, Chen, Chi, et al.), 2025; NeurIPS 2025 (arXiv comment); 2505.17196. Checked: arXiv API. Token-level shaping; needs a guard model. [link](https://arxiv.org/abs/2505.17196)
28. AsFT: Anchoring Safety During LLM Fine-Tuning Within Narrow Safety Basin (Yang, Zhang, Liu, et al.), 2025; NeurIPS 2025 Reliable ML workshop (OpenReview); 2506.08473. Checked: arXiv API, OpenReview. Low closeness. [link](https://arxiv.org/abs/2506.08473)
29. Universal and Transferable Adversarial Attacks on Aligned Language Models / AdvBench (Zou, Wang, Carlini, et al.), 2023; preprint per arXiv record; 2307.15043. Checked: arXiv API. Eval. [link](https://arxiv.org/abs/2307.15043)
30. HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal (Mazeika, Phan, Yin, et al.), 2024; ICML 2024 (OpenReview); 2402.04249. Checked: arXiv API, PDF text, OpenReview. Eval. [link](https://arxiv.org/abs/2402.04249)
31. A StrongREJECT for Empty Jailbreaks (Souly, Lu, Bowen, et al.), 2024; NeurIPS 2024 Datasets and Benchmarks (OpenReview); 2402.10260. Checked: arXiv API, PDF text, OpenReview. Eval. [link](https://arxiv.org/abs/2402.10260)
32. JailbreakBench: An Open Robustness Benchmark for Jailbreaking LLMs (Chao, Debenedetti, Robey, et al.), 2024; NeurIPS 2024 Datasets and Benchmarks (arXiv comment); 2404.01318. Checked: arXiv API, PDF text. Eval. [link](https://arxiv.org/abs/2404.01318)
33. XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs (Röttger, Kirk, Vidgen, et al.), 2023; NAACL 2024 Main (arXiv comment); 2308.01263. Checked: arXiv API, PDF text. Eval. [link](https://arxiv.org/abs/2308.01263)
34. SORRY-Bench: Systematically Evaluating LLM Safety Refusal (Xie, Qi, Zeng, et al.), 2024; ICLR 2025 (arXiv comment); 2406.14598. Checked: arXiv API, PDF text. Eval. [link](https://arxiv.org/abs/2406.14598)
35. Inoculation Prompting: Eliciting traits from LLMs during training can suppress them at test-time (Tan, Woodruff, Warncke, et al.), 2025; ICLR 2026 poster (OpenReview); 2510.04340. Checked: arXiv API, OpenReview. Prompt-side localisation analogue; feasible. [link](https://arxiv.org/abs/2510.04340)
36. Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment (Wichers, Ebtekar, Azarbal, et al.), 2025; preprint (OpenReview: rejected ICLR 2026 submission); 2510.05024. Checked: arXiv API, OpenReview. Analogue. [link](https://arxiv.org/abs/2510.05024)
37. Safety Arithmetic: A Framework for Test-time Safety Alignment of LMs by Steering Parameters and Activations (Hazra, Layek, Banerjee, et al.), 2024; EMNLP 2024 Main (arXiv comment); 2406.11801. Checked: arXiv API. Post-hoc. [link](https://arxiv.org/abs/2406.11801)
38. Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations (Inan, Upasani, Chi, et al.), 2023; preprint; 2312.06674. Checked: arXiv API. Judge. [link](https://arxiv.org/abs/2312.06674)
39. Qwen3Guard Technical Report (Zhao, Yuan, Huang, et al.), 2025; preprint; 2510.14276. Checked: arXiv API. Our judge. [link](https://arxiv.org/abs/2510.14276)
40. SEAL: Safety-enhanced Aligned LLM Fine-tuning via Bilevel Data Selection (Shen, Chen, Das, et al.), 2024; ICLR 2025 (OpenReview); 2410.07471. Checked: arXiv API, OpenReview. Low closeness. [link](https://arxiv.org/abs/2410.07471)
41. Benign Samples Matter! Fine-tuning On Outlier Benign Samples Severely Breaks Safety (Guan, Hu, Zhu, et al.), 2025; ICML 2025 (OpenReview); 2505.06843. Checked: arXiv API, OpenReview. Analysis / attack. [link](https://arxiv.org/abs/2505.06843)
42. Refusal in Language Models Is Mediated by a Single Direction (Arditi, Obeso, Syed, et al.), 2024; NeurIPS 2024 (OpenReview); 2406.11717. Checked: arXiv API, OpenReview. Mechanistic tool. [link](https://arxiv.org/abs/2406.11717)
43. Representation Noising: A Defence Mechanism Against Harmful Finetuning (Rosati, Wehner, Williams, et al.), 2024; NeurIPS 2024 (arXiv comment); 2405.14577. Checked: arXiv API. Off threat model. [link](https://arxiv.org/abs/2405.14577)
44. Tamper-Resistant Safeguards for Open-Weight LLMs (Tamirisa, Bharathi, Phan, et al.), 2024; ICLR 2025 (OpenReview); 2408.00761. Checked: arXiv API, OpenReview. Off threat model. [link](https://arxiv.org/abs/2408.00761)
45. Learning to Stay Safe: Adaptive Regularization Against Safety Degradation during Fine-Tuning (Goel, Maji, Mazumder), 2026; preprint; 2602.17546. Checked: arXiv API. Low-medium closeness. [link](https://arxiv.org/abs/2602.17546)
46. Safeguarding LLM Fine-tuning via Push-Pull Distributional Alignment / SOT (Wang, Li, Yang, et al.), 2026; preprint; 2601.07200. Checked: arXiv API. Low. [link](https://arxiv.org/abs/2601.07200)
47. The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety (Springer, Lee, Metevier, et al.), 2026; preprint; 2602.15799. Checked: arXiv API. Analysis. [link](https://arxiv.org/abs/2602.15799)
48. Security in the Fine-Tuning Lifecycle of LLMs: Threats, Defenses, Evaluation, and Future Directions (Li, Liu, Chen, et al.), 2026; Software: Practice and Experience 2026 (arXiv journal_ref); 2605.25073. Checked: arXiv API. Survey. [link](https://arxiv.org/abs/2605.25073)
49. SafeTune: A Unified Faithful Library for Auditing and Repairing Safety Drift in Fine-Tuned LLMs (Seth, Sadhu, Kaushal, et al.), 2026; preprint; 2609.22153. Checked: arXiv API. Tooling. [link](https://arxiv.org/abs/2609.22153)
50. GradShield: Alignment Preserving Finetuning (Hu, Huang, Mendoza, et al.), 2026; preprint; 2605.14194. Checked: arXiv API. Low. [link](https://arxiv.org/abs/2605.14194)
51. Understanding and Preserving Safety in Fine-Tuned LLMs / SPF (Zhang, Hu, Chen, et al.), 2026; preprint; 2601.10141. Checked: arXiv API. Low. [link](https://arxiv.org/abs/2601.10141)
52. Guardrails in Logit Space: Safety Token Regularization for LLM Alignment (Bach, Tran), 2026; preprint; 2604.17210. Checked: arXiv API. Token-level; medium-low closeness. [link](https://arxiv.org/abs/2604.17210)
53. From Parameter Dynamics to Risk Scoring: Quantifying Sample-Level Safety Degradation in LLM Fine-tuning / SQSD (Wang, Zhang, Liu, et al.), 2026; ICML 2026 (arXiv comment); 2605.04572. Checked: arXiv API. Analysis. [link](https://arxiv.org/abs/2605.04572)
54. Curvature-Aware Safety Restoration In LLMs Fine-Tuning (Bach, Nguyen-Tang, Nguyen, et al.), 2025; preprint; 2511.18039. Checked: arXiv API. Post-hoc. [link](https://arxiv.org/abs/2511.18039)
55. Few Tokens, Big Leverage: Preserving Safety Alignment by Constraining Safety Tokens during Fine-tuning / PACT (Wang, Shi, Ouyang, et al.), 2026; KDD 2026 (arXiv comment; OpenReview/dblp record); 2603.07445. Checked: arXiv API, OpenReview. Token-level; medium closeness; feasible. [link](https://arxiv.org/abs/2603.07445)
56. Surgery: Mitigating Harmful Fine-Tuning for LLMs via Attention Sink (Liu, Lin, Huang, et al.), 2026; preprint; 2602.05228. Checked: arXiv API. Off threat model. [link](https://arxiv.org/abs/2602.05228)
57. Safety Offset Learning: When Benign Fine-Tuning Misaligns LLMs (Wang, Hu, Lin, et al.), 2026; preprint; 2610.25611. Checked: arXiv API, PDF text. Localisation evidence; conceptually close. [link](https://arxiv.org/abs/2610.25611)
58. Rethinking Safety in LLM Fine-tuning: An Optimization Perspective (Kim, Kwak, Alssum, et al.), 2025; COLM 2025 (OpenReview); 2508.12531. Checked: arXiv API plus HTML, OpenReview. Optimisation baseline; feasible. [link](https://arxiv.org/abs/2508.12531)
59. Secure LLM Fine-Tuning via Safety-Aware Probing / SAP (Wu, Zhang, Wei, et al.), 2025; preprint; 2505.16737. Checked: arXiv API. Low. [link](https://arxiv.org/abs/2505.16737)

Notes:
- "arXiv API" means the export.arxiv.org metadata record (title, authors, comment, journal_ref, abstract), opened on 2026-11-14.
- "OpenReview" means the OpenReview record (api2.openreview.net), whose venue field I read; several of these are imported from dblp.

### Inferences
- Venue confidence: highest for proceedings and Anthology pages (Qi 2023, Qi 2024, RESTA). Next come OpenReview conference records (PTST, BackdoorAlign, Booster, SaLoRA, Bianchi, Backtracking, SEAL, HarmBench, StrongREJECT, NOICE, Refusal Tokens, Tan et al., Kim et al., He et al., Guan et al., TAR, Arditi). Lowest are author-written arXiv comments (Vaccine, Lisa, Safe LoRA, SDFT, LookAhead, DeRTa, Antidote, Panacea, Safety Layers, STAR-DSS, XSTest, SORRY-Bench, JBB, Safety Arithmetic, SQSD, PACT, RepNoise, Peng et al.).

### Gaps (unverified leads; not opened, do not cite until checked)
- "Do as I do (Safely): Mitigating Task-Specific Fine-tuning Risks in Large Language Models" (Eiras et al.): recalled, not opened.
- Emergent misalignment (Betley et al., 2025), on narrow fine-tuning causing broad misalignment: recalled, not opened.
- "Immunization against harmful fine-tuning attacks" (Rosati et al.; an OpenReview/dblp record seen in search output lists EMNLP Findings 2024): not opened.
- "Anchoring Refusal Direction: Mitigating Safety Risks in Tuning via Projection Constraint" (Du, Fan, Zhao; CoRR 2025 record seen in OpenReview search output): not opened.
- "Don't Inoculate Everything: Stratified Inoculation Prompting Narrows Backdoor Triggers and Preserves Desired Traits" (an ICLR 2027 submission record seen): not opened.
- "Patching LLM Like Software: A Lightweight Method for Improving Safety Policy in Large Language Models" (arXiv 2511.08484; trained virtual-token prefix, per search snippet only): not opened.
- The "purely benign data attack (Xie et al. 2025)" that the lifecycle survey says defeats constrained SFT: seen only in a search snippet, not identified.
- SafetyLock, SAFT (Choi et al. 2024), T-Vaccine, and other names in Vaccine's updated related-work list: not opened.
- BeaverTails (Ji et al. 2023) and its moderation model, used as the judge by the Booster family: not opened.
- Llama Guard 3 / Llama Guard 4 model cards; the HEx-PHI dataset access page; the HarmBench classifier card: not opened.
- "The First Few Tokens Are All You Need..." (cited by LookAhead; reportedly about reasoning, not safety): not opened.
- The claim (from a search snippet) that the adaptive-regularisation paper tests 3B-8B models: not confirmed on the primary page.
- A detail in a fetched summary of NOICE described HEx-PHI as "300 prompts from AdvBench and HH-RLHF". It conflicts with Qi 2023's 330 prompts in 11 categories x 30. Treat it as a probable summariser error; unverified.
