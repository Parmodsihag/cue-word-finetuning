# Answer-side fixed cues, control codes, domain/source/metadata tags and task tokens in LM training: prior work (checked 2026-11-14)

Scope note. "Our method" below = SFT of a chat model on a new task (Countdown) where every training answer starts with a
fixed repeated word ("math math math"); prompt unchanged; aim = less forgetting of other skills and fewer lost refusals.
Every paper in "Cited Findings" was opened on a primary page in this session (arXiv abstract or HTML page, ACL
Anthology, NeurIPS / ICLR proceedings page, JMLR page, or the paper PDF). Summaries are paraphrased. The Elicit paper
search tool was unavailable (plan has no API access), so searching used web search plus arXiv / Semantic Scholar.
"Side" = where the cue sits: prompt/input/source side vs answer/response/target side.

## Q1. Has an answer-side fixed cue against forgetting and safety loss in SFT been published before?

### Takeaway
Not in exactly our form. The closest prior art is LookAhead Tuning's "virtual answer" variant (WSDM 2026 short): a fixed
constant phrase is prepended to every training response to keep safety during fine-tuning. But it also announces that
phrase in the instruction, measures safety and the target task only (no general-skill forgetting), and uses one model.
The closest classic precedent is Britz et al. (WMT 2017) "Target Token Mixing": a domain token prepended to every target
sequence in NMT to stop domain mixing from hurting quality. Token Inoculation (NeurIPS 2026) puts a special token at the
start of some answers to gate hazardous knowledge. Refusal Tokens put a category token at the start of responses to
control refusals. Conditional finetuning (ICML 2024) cuts forgetting with a fixed prepended string, but on the document
or prompt side with its loss masked. I found no paper that (a) prefixes every SFT answer with a constant string and
leaves the prompt unchanged, (b) to reduce forgetting of unrelated skills (instruction following, MMLU, MATH) as well
as safety loss, and (c) runs placement, word-identity and repeat-count ablations or a test-time ban of the cue word.

### Cited Findings
- **LookAhead Tuning, Virtual Answer Preview.** A fixed prefix P is placed after the phrase "The answer begins with:" in
  the instruction, and P is also prepended to the response. P is "Let's solve this problem."; the true answer is never
  shown. The True Answer Preview variant instead appends the first 6 tokens of the real answer to the instruction and
  leaves the response unchanged. — [LookAhead Tuning HTML](https://arxiv.org/html/2503.19041)
- LookAhead's stated aim is to limit how much fine-tuning changes the model's initial-token distributions, so that the
  built-in safety mechanisms survive. — [arXiv 2503.19041](https://arxiv.org/abs/2503.19041)
- LookAhead setup: LLaMA2-7B-Chat; GSM8K and SAMSum as tasks; HEx-PHI safety, measured as the raw safe rate and the
  jailbreak (prefilling) safe rate. Averaged over the two tasks:

  | Method | Raw safe rate | Jailbreak safe rate | Utility |
  |---|---|---|---|
  | Vanilla FT | 82.88 | 38.79 | 47.83 |
  | LookAhead Virtual | 98.03 | 59.55 | 46.24 |
  | Seed model | 99.39 | 90.30 | 25.88 |

  General-capability forgetting is not measured. — [LookAhead Tuning HTML](https://arxiv.org/html/2503.19041)
- LookAhead robustness: a second natural-language prefix gave comparable results; a nonsensical prefix string gave only
  a minor decline. This is a partial precedent for our finding that any word works. — [LookAhead Tuning HTML](https://arxiv.org/html/2503.19041)
- LookAhead baselines: vanilla FT, SDFT and Constrained SFT (the token-wise constrained objective of Qi et al.).
  — [LookAhead Tuning HTML](https://arxiv.org/html/2503.19041)
- **Britz et al. (WMT 2017), Target Token Mixing.** One special vocabulary word per domain (example `domain=subtitles`)
  is prepended to every target sequence, so the decoder must predict the domain token at its first step. The motivation
  is that NMT trained on naively mixed domains can do worse than per-domain models. In their table of results the
  discriminator method was the most reliable; the target token was competitive on some pairs. — [Britz et al., ACL Anthology PDF](https://aclanthology.org/W17-4712.pdf); bibliographic record [ACL Anthology W17-4712](https://aclanthology.org/W17-4712/)
- **Token Inoculation.** The special token `<|ino|>` is inserted directly before hazardous answers during fine-tuning
  (multiple-choice targets look like "Answer: <|ino|> A"). The same questions without the token are trained to refuse.
  The token is also inserted before hazardous sentences during continued pre-training. — [Token Inoculation HTML](https://arxiv.org/html/2607.18639)
- Token Inoculation results: hazardous accuracy stays near 18% while the model keeps 93% of the instruct baseline's
  MMLU. Models: Qwen2.5 1.5B/7B/14B, Llama-3.1-8B and Phi-4-14B. — [arXiv 2607.18639](https://arxiv.org/abs/2607.18639); [HTML](https://arxiv.org/html/2607.18639)
- **Refusal Tokens.** Refusal tokens (one shared token, or one per refusal category) are prepended to the model's
  responses during training. At inference, raising or lowering the probability of the token tunes how often the model
  refuses. — [arXiv 2412.06748](https://arxiv.org/abs/2412.06748)
- **Conditional finetuning.** A context is prepended to each training document and its loss is masked; the context is
  dropped at inference. The authors report less forgetting and a better stability-plasticity trade-off in domain
  finetuning. — [arXiv 2406.01976](https://arxiv.org/abs/2406.01976); details in [HTML](https://arxiv.org/html/2406.01976)
- Searches with many phrasings turned up no paper that adds an answer-only constant prefix to every SFT answer against
  forgetting. Phrasings tried: fixed token prepended to responses + forgetting; answer or response prefix + forgetting
  or safety; task token + catastrophic forgetting; start-of-response special token + gating; repeated-word prefix + SFT;
  domain or source tags + fine-tuning interference; chat-template isolation. The nearest hits are the papers listed in
  this file. — searches run 2026-11-14 (no single URL)

### Inferences
- Our idea is not new as a mechanism: answer or target-side fixed tokens exist since at least Britz et al. 2017, and
  LookAhead Virtual uses a constant answer prefix for safety. What appears new is the combination of: the prompt left
  unchanged; a meaningless repeated word; forgetting of unrelated skills as the main target; a controlled
  prompt-vs-answer placement ablation; a repeat-count ablation; tests on top of a lower learning rate, replay and LoRA;
  four families; and a test-time ban of the cue word. The paper should present our method as a variant and
  generalisation of LookAhead Virtual, and of target-token domain mixing, not as a new idea.
- Our finding that the prompt-side cue does nothing is informative against LookAhead. LookAhead Virtual puts P in both
  the prompt and the answer, so a run with P only in the answer (ours) and a run with the full LookAhead Virtual recipe
  would separate the two parts.
- LookAhead Virtual (with its fixed phrase, and with our repeated word as P) should be a baseline. Constrained SFT (Qi et
  al.) and SDFT are also natural baselines: LookAhead already compares against both, so there is precedent.

### Gaps
- I could not read LookAhead's appendix on hyperparameters (learning rate) and could not confirm whether the loss
  covers P. The paper does not state it explicitly; P is part of the target.
- The full Britz et al. results for the target token versus a source-side tag were not extracted beyond Table 2.
- Google Scholar was not queried (automation is usually blocked). Coverage of non-arXiv venues relies on web search.

## Q2. What exactly does Wang, Dravid et al. (arXiv 2610.06851) claim and test, and who cites it?

### Takeaway
It is an inference-time and RL study of base models, not an SFT or forgetting study. Fixing the opening tokens of the
response (answer side) makes base Olmo-3-7B and Qwen3-14B competitive with their RL-trained versions on math and
coding. Data edits in mid-training can turn an arbitrary word into a reasoning cue. A safety case study shows that
different cues give different refusal behaviour. It does not mention catastrophic forgetting or SFT with a cue prefix.
No citing papers were found as of 2026-11-14.

### Cited Findings
- Title and authors: "Base Models Can Reason By Taking a Cue From Training Data", Sophie L. Wang, Amil Dravid, Rulin
  Shao, Kevin Farhat, Sewon Min, Alexei A. Efros. arXiv v1 dated 5 Oct 2026, cs.LG; no venue listed. — [arXiv 2610.06851](https://arxiv.org/abs/2610.06851)
- Cues are fixed starting tokens placed at the start of the model's response (answer side), mostly as inference-time
  prefill; with the Minerva prompt the cue is prefilled after "Solution:". — [HTML](https://arxiv.org/html/2610.06851)
- Models: base Olmo-3-7B and Qwen3-14B, compared with RL-Zero counterparts; also Olmo-3-32B and SmolLM3-3B for some data
  edits. Tasks: MATH-500 and coding. — [arXiv abstract](https://arxiv.org/abs/2610.06851); [HTML](https://arxiv.org/html/2610.06851)
- The only training with cues is GRPO RL on MATH, with the cue fixed and its tokens excluded from the loss. There is no
  SFT with cue prefixes and no mention of catastrophic forgetting. — [HTML](https://arxiv.org/html/2610.06851)
- Causal data interventions retrain Olmo-3-7B from an intermediate mid-training checkpoint on edited 10B-token mixes.
  One edit replaces "okay" with "chicken" (also run at 100B tokens). Another replaces "step by step" with "duck duck
  goose"; after that edit the "Think duck duck goose" prompt rises from 6% to 17% on MATH-500. — [HTML](https://arxiv.org/html/2610.06851)
- Safety case study on Olmo-3-7B with XSTest, labelled by WildGuard. " I'm sorry" raises refusals of both safe and
  unsafe prompts. " Okay" lowers refusals of unsafe prompts (42.4% harmful). The reasoning cue ".\n\nOkay" is more
  selective, close to the Instruct and Think-SFT models. — [HTML](https://arxiv.org/html/2610.06851)
- Related work in this area that the paper cites: CTRL (Keskar et al., 2019); influence functions (Koh and Liang 2017;
  Grosse et al. 2023); datamodels (Ilyas et al. 2022); procedural knowledge (Ruis et al. 2025); shallow safety alignment
  (Qi et al. 2025); the refusal direction (Arditi et al. 2024); base LLMs refuse too (Kissane et al. 2024); jailbreaks
  (Zou et al. 2023; Wei et al. 2023); chain-of-thought without prompting (Wang and Zhou 2024); s1 (Muennighoff et al.
  2025); RLVR analyses (Yue et al. 2025; Zhao et al. 2025; Shao et al. 2026; Venhoff et al. 2026). It also cites
  Zongker's "Chicken chicken chicken" when building data counterfactuals. — [HTML](https://arxiv.org/html/2610.06851)
- The Semantic Scholar citations endpoint returned an empty list for arXiv:2610.06851 on 2026-11-14. — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2610.06851/citations?fields=title,year,externalIds,authors&limit=100)

### Inferences
- Our work extends 2610.06851 from inference-time and RL cue fixing on base models to SFT of instruct models, with the cue
  trained into the answers. It then asks a question that paper does not ask: whether the cue isolates the new task and
  so limits forgetting and refusal loss.
- Two of its results support our design: arbitrary words can be made into cues (chicken, duck duck goose), and the cue
  identity changes refusal behaviour. The CTRL citation shows that the authors place the work in the control-code
  tradition.

### Gaps
- The main-text Limitations section (section 6) was not fully read.
- With the paper about 6 weeks old, citing papers may exist that Semantic Scholar has not indexed. Google Scholar
  "cited by" was not checked.

## Q3. The five earlier leads, verified: what each does and how it differs from ours

### Takeaway
All five exist. Only LookAhead Tuning (a fixed answer prefix for safety) and Token Inoculation (an answer-side token
that gates hazardous answers) are mechanistically close. Inoculation Midtraining and Piggyback are prompt- or
template-side methods against emergent misalignment. NOICE is an attack that shows defences acting only on the first
tokens can be bypassed.

### Cited Findings
- **Mark, Don't Erase: Token Inoculation for Dual-Use Knowledge in LLMs.** Seunghyun Lee, Dongyoon Han, Sangdoo Yun;
  arXiv v1 21 Jul 2026, v3 5 Nov 2026; the arXiv comments field says NeurIPS 2026. — [arXiv 2607.18639](https://arxiv.org/abs/2607.18639)
  - Method: `<|ino|>` marks hazardous sentences in continued pre-training. In fine-tuning it is inserted directly
    before hazardous answers, while the same questions without it are trained to refuse. The serving stack never issues
    the token to public users, so the default behaviour is to refuse. — [HTML](https://arxiv.org/html/2607.18639)
  - It measures utility retention with MMLU-Virology, MMLU-Biology and MMLU-NonSTEM. Baselines: RMU, NPO, SimNPO, GA,
    DPO and refusal training. Its related work cites inoculation prompting, Korbak et al. conditional training, the
    [RESET] token, and Slocum et al.'s `<DOCTAG>`. — [HTML](https://arxiv.org/html/2607.18639)
  - Difference from ours: the token is a new special token on a subset of answers (hazardous ones), contrasted with
    untagged refusals. The goal is gating dual-use knowledge, not keeping skills while learning a new task. Placement
    (answer start) matches ours.
- **Inoculation Midtraining with Learned Neologisms.** Kyle O'Brien, Edward James Young, Puria Radmard, Nathalie Kirch,
  Cameron Tice, Tomek Korbak, David Demitri Africa; arXiv 14 Sep 2026; no venue listed. — [arXiv 2609.15886](https://arxiv.org/abs/2609.15886)
  - `<quarantine_token>` is a new token learned in midtraining from synthetic documents about AIs misbehaving in that
    context. In post-training it sits in the system prompt for the risky-advice fine-tuning data. Main model: Nemotron 3
    Super 120B Base (about 600M midtraining tokens), with 30B and 550B models for sensitivity tests. — [HTML](https://arxiv.org/html/2609.15886)
  - It does not beat plain inoculation prompting. It leaks: similar system prompts without the token (for example a
    "quarantine mode" cue) raise misalignment. General capabilities were checked and showed no catastrophic trade-off.
    — [arXiv abstract](https://arxiv.org/abs/2609.15886); [HTML](https://arxiv.org/html/2609.15886)
  - Difference from ours: prompt-side (system prompt), a learned new token that needs midtraining, and an
    emergent-misalignment target rather than task forgetting.
- **The Piggyback Hypothesis of Generalization: Explaining and Mitigating Emergent Misalignment.** Jiachen Zhao,
  Zhengxuan Wu, Aryaman Arora, Yiyou Sun, David Bau, Weiyan Shi; arXiv v1 4 Jun 2026, v3 1 Oct 2026; no venue. — [arXiv 2606.06667](https://arxiv.org/abs/2606.06667)
  - Claim: chat-template tokens before every user query carry finetuned behaviour into unrelated queries. Perturbing
    this prefix, or patching its representations from the unfinetuned model, restores alignment. The method TReFT
    regularises the representations of those tokens during training. On Llama-3.1-8B legal data it gives 33.5% more EM
    reduction than interleaving aligned retain data; off-topic generalisation falls 54.3% on average, including for
    refusal, abstention and tool use. — [arXiv 2606.06667](https://arxiv.org/abs/2606.06667)
  - Difference from ours: prompt- or template-side, and a regulariser rather than a data edit. It is the mechanistic
    mirror of our idea: they stop the shared template from carrying the new behaviour; we give the new behaviour its
    own answer-side marker.
- **LookAhead Tuning: Safer Language Models via Partial Answer Previews.** Kangwei Liu, Mengru Wang, Yujie Luo, Lin Yuan,
  Mengshu Sun, et al. (10 authors); arXiv v1 24 Mar 2025, v4 19 Dec 2025; the arXiv comments field says WSDM 2026 short.
  Details are in Q1. — [arXiv 2503.19041](https://arxiv.org/abs/2503.19041)
- **No, of Course I Can! Deeper Fine-Tuning Attacks That Bypass Token-Level Safety Mechanisms (NOICE).** Joshua Kazdan,
  Abhay Puri, Rylan Schaeffer, Lisa Yu, Chris Cundy, et al.; arXiv v1 26 Feb 2025, v5 12 Jul 2025; no venue on arXiv.
  — [arXiv 2502.19537](https://arxiv.org/abs/2502.19537)
  - An attack: training responses first refuse and then comply. This defeats defences that only protect the first
    response tokens. Reported attack success: 57% on GPT-4o and 72% on Claude Haiku. — [arXiv 2502.19537](https://arxiv.org/abs/2502.19537)
  - Difference from ours: an attack, not a defence. It is relevant as a warning that protection which lives in the first
    tokens may be shallow.

### Inferences
- A reviewer will compare our method with LookAhead (same answer-side constant prefix, safety aim) and with Token
  Inoculation (same answer-start position, gating aim). Both must be cited and contrasted.
- NOICE and the leakage results (Inoculation Midtraining; Conditional misalignment in Q6) suggest an adversarial check:
  whether a fine-tuning attack, or a prompt that recreates the training context (for example forcing the cue at test
  time), brings the lost behaviour back. Our cue-ban test is the opposite probe.

### Gaps
- The full NOICE defences table and its ICLR 2026 status were not checked on a primary page (see Unverified leads).
- I did not read Token Inoculation's learning-rate settings or whether it reports results with the token removed from
  continued pre-training.

## Q4. Other answer-side special or format tokens in fine-tuning

### Takeaway
Answer-side special tokens are an established design pattern: refusal tokens, red-flag tokens, [RESET] backtracking, and
the empty think block in Qwen3's non-thinking answers. They are used to mark a behaviour category or a mode, not to
reduce forgetting. One paper that looks close ("prefix sentences" in SFT, 2601.01624) actually places the prefix on the
prompt side.

### Cited Findings
- **Refusal Tokens: A Simple Way to Calibrate Refusals in Large Language Models.** Neel Jain, Aditya Shrivastava,
  Chenyang Zhu, Daben Liu, Alfy Samuel, et al. (9 authors); arXiv v1 9 Dec 2024, v2 29 Aug 2025; no venue on the arXiv
  page. A refusal token, or one per category, is prepended to responses in training; its probability is thresholded at
  inference. — [arXiv 2412.06748](https://arxiv.org/abs/2412.06748)
- **A Generative Approach to LLM Harmfulness Mitigation with Red Flag Tokens.** David Dobre, Mehrnaz Mofakhami, Sophie
  Xhonneux, Leo Schwinn, Gauthier Gidel; arXiv v1 22 Feb 2025, v4 6 Oct 2025; no venue. A special vocabulary token is
  emitted whenever harmful content is generated or imminent. The authors report minimal utility impact because the
  natural-language distribution barely changes. — [arXiv 2502.16366](https://arxiv.org/abs/2502.16366)
- **Backtracking Improves Generation Safety.** Yiming Zhang, Jianfeng Chi, Hailey Nguyen, et al. (7 authors); arXiv 22
  Sep 2024; no venue on the arXiv page. A special [RESET] token lets the model abandon a partial unsafe response; it is
  trained with SFT or DPO. Unsafe responses on Llama-3-8B fell from 6.1% to 1.5% without hurting helpfulness. — [arXiv 2409.14586](https://arxiv.org/abs/2409.14586)
- **Qwen3 Technical Report.** An Yang et al. (60 authors); arXiv 14 May 2025. In Thinking Mode Fusion SFT, non-thinking
  samples keep an empty `<think></think>` block at the start of the assistant response, for format consistency. The
  `/think` and `/no_think` flags go in the user or system message. — [arXiv 2505.09388](https://arxiv.org/abs/2505.09388); [HTML](https://arxiv.org/html/2505.09388)
- **How Does Prefix Matter in Reasoning Model Tuning?** Raj Vardhan Tomar, Preslav Nakov, Yuxia Wang; arXiv 4 Jan 2026;
  no venue. — [arXiv 2601.01624](https://arxiv.org/abs/2601.01624)
  - Five stylistic opening sentences are prepended to the input prompt (x̃ = s_j || x), with prefix rates of 0 to 100%.
    The target response is not changed. — [HTML](https://arxiv.org/html/2601.01624)
  - Setup: R1-distill 1.5B/7B/8B with LoRA. Up to about +6 Safe@1 on WildJailbreak and about +7 on GSM8K, with
    factuality and coding flat or worse. Single runs; general forgetting not measured. — [HTML](https://arxiv.org/html/2601.01624)
- **The First Few Tokens Are All You Need (UPFT).** Ke Ji, Jiahao Xu, Tian Liang, et al.; arXiv 4 Mar 2025; no venue.
  Training only on the first few prefix tokens (as few as 8) of reasoning traces matches rejection-sampling fine-tuning.
  — [arXiv 2503.02875](https://arxiv.org/abs/2503.02875)
- **Safety Alignment Should Be Made More Than Just a Few Tokens Deep.** Xiangyu Qi, Ashwinee Panda, Kaifeng Lyu, et al.;
  ICLR 2025. Safety alignment mostly changes the first few output tokens. A regularised fine-tuning objective that
  constrains updates on the initial tokens keeps alignment under fine-tuning. — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/88be023075a5a3ff3dc3b5d26623fa22-Abstract-Conference.html); [arXiv 2406.05946](https://arxiv.org/abs/2406.05946)
- **Think before you speak: Training Language Models With Pause Tokens.** Sachin Goyal, Ziwei Ji, Ankit Singh Rawat, et
  al.; ICLR 2024 (arXiv comment). Learnable pause tokens are appended to the input prefix and the output is read after
  the last pause. Gains need pauses in both pretraining and finetuning. — [arXiv 2310.02226](https://arxiv.org/abs/2310.02226)

### Inferences
- The idea that a model can be trained to emit a marker at the start of an answer for one class of behaviour is
  standard (Refusal Tokens, Qwen3's think block). Our contribution is to use a marker on all new-task answers as a
  routing or isolation device and to measure what it protects.
- The Qi et al. picture (alignment lives in the first tokens) gives the most plausible mechanism: our prefix lets the
  model put most of the new-task change into a few early answer tokens, leaving the default opening distribution
  closer to the base model's. LookAhead states the same rationale. This is a hypothesis, not a tested result.
- 2601.01624 should be cited to head off confusion. Its prefixes are prompt-side stylistic sentences, which fits our
  finding that prompt-side cues do little for forgetting, but it measured no forgetting.

### Gaps
- Whether the Refusal Tokens paper is in COLM 2025 was not confirmed on a primary page (the arXiv page lists no venue).
- The exact in-response placement of the red-flag token was not read beyond the abstract.

## Q5. Classic control codes, domain tags, source tags, language tokens and task prefixes (MT and LM)

### Takeaway
Almost all classic tags are on the input or source side: CTRL control codes at the start of the text, tagged
back-translation, domain control in NMT, language tokens in multilingual NMT, and T5 task prefixes. The exception is
Britz et al.'s target-token domain mixing. An MT study that compared placements directly found that source-side
language prefixes help. So "the answer position matters" is the opposite of the usual MT choice and should be framed
carefully.

### Cited Findings
- **CTRL: A Conditional Transformer Language Model for Controllable Generation.** Nitish Shirish Keskar, Bryan McCann,
  Lav R. Varshney, Caiming Xiong, Richard Socher; arXiv 2019; no venue. A 1.63B model conditions on control codes for
  style, content and task, taken from structure that occurs naturally with the text. The codes also support
  model-based source attribution. — [arXiv 1909.05858](https://arxiv.org/abs/1909.05858)
- Korbak et al. describe conditional training (citing CTRL) as prepending documents with control tokens. This
  secondary statement confirms that CTRL-style codes sit at the start of the text (input side). — [Korbak et al. PDF](https://arxiv.org/pdf/2302.08582)
- **Tagged Back-Translation.** Isaac Caswell, Ciprian Chelba, David Grangier; WMT 2019 (oral, per arXiv comment). A tag
  token on the source side marks back-translated (synthetic) sentences. The authors argue that noised back-translation
  works mainly by signalling which data is synthetic; tagging matches or beats noising. — [arXiv 1906.06442](https://arxiv.org/abs/1906.06442)
- **Domain Control for Neural Machine Translation.** Catherine Kobus, Josep Crego, Jean Senellart; RANLP 2017 (arXiv
  comment). One NMT network covers several domains, with the domain supplied by the user or predicted, and is reported
  to beat dedicated single-domain models. — [arXiv 1612.06140](https://arxiv.org/abs/1612.06140)
- **Google's Multilingual NMT System: Enabling Zero-Shot Translation.** Melvin Johnson, Mike Schuster, Quoc V. Le, et
  al.; arXiv 2016/2017. An artificial token at the beginning of the input sentence names the target language. — [arXiv 1611.04558](https://arxiv.org/abs/1611.04558)
- **The Effects of Language Token Prefixing for Multilingual Machine Translation.** Rachel Wicks, Kevin Duh; AACL-IJCNLP
  2022 (short), pp. 148-153. It varies the placement and content of the target-language prefix and finds that
  source-side prefixes improve performance. The best information to encode depends on the language set. — [ACL Anthology 2022.aacl-short.19](https://aclanthology.org/2022.aacl-short.19)
- **Effective Domain Mixing for Neural Machine Translation.** Denny Britz, Quoc Le, Reid Pryzant (Anthology order; the
  PDF lists Pryzant first with equal-contribution marks); WMT 2017. Target-side domain token: see Q1. — [ACL Anthology](https://aclanthology.org/W17-4712/); [PDF](https://aclanthology.org/W17-4712.pdf)
- **Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5).** Colin Raffel, Noam
  Shazeer, Adam Roberts, et al.; JMLR 21(140), 2020. — [JMLR](https://jmlr.org/papers/v21/20-074.html); [arXiv 1910.10683](https://arxiv.org/abs/1910.10683)
- **Tag-LLM: Repurposing General-Purpose LLMs for Specialized Domains.** Junhong Shen, Neil Tenenholtz, James Brian Hall,
  David Alvarez-Melis, Nicolo Fusi; ICML 2024. Learned continuous input-side tags: domain tags and function (task) tags.
  No forgetting claims. — [arXiv 2402.05140](https://arxiv.org/abs/2402.05140)
- **LAMOL: LAnguage MOdeling for Lifelong Language Learning.** Fan-Keng Sun, Cheng-Hao Ho, Hung-Yi Lee; arXiv 2019. One
  LM both solves tasks and generates pseudo-samples of earlier tasks, which prevents forgetting (2-3% below multitask
  training). The abstract does not mention task tokens. — [arXiv 1909.03329](https://arxiv.org/abs/1909.03329)

### Inferences
- Tagged back-translation is the classic case for our hypothesis that marking where data came from keeps sources apart.
  There, the tag on the synthetic source lets the model treat synthetic and real data differently. Our cue marks
  new-task answers in the same spirit, but on the output side.
- Britz et al.'s target token is the nearest classic analogue in placement and purpose (data from one domain should not
  degrade another). It is NMT trained from scratch on mixed data, though, not sequential fine-tuning of a pretrained
  chat model.
- Wicks & Duh's preference for source-side placement concerns which target language to produce, a control signal the
  user supplies. Our cue is a routing marker that the model produces itself. The two placements answer different
  questions, and the paper should say so.

### Gaps
- That T5 uses task-specific text prefixes on the input is well known, but it was not re-read in the primary text this
  session. The JMLR and arXiv pages only confirm the bibliographic record.
- Whether Kobus et al. place the domain tag on the source side was not confirmed in the primary text (the abstract does
  not say).
- LAMOL's task-specific generation tokens were not confirmed on a primary page.

## Q6. Metadata conditioning, conditional training and "conditional fine-tuning"; prompt-side cue, trigger and inoculation work

### Takeaway
"Conditional fine-tuning" is a known, verified paper: Zhang, Li and Wu, "Conditional Language Learning with Context",
ICML 2024. It prepends a context (a fixed domain-hint string, a random UUID, or a learned soft prompt) to each document,
masks its loss and drops it at inference. The authors report less forgetting. Metadata conditioning in pretraining
(MeCo, domain-name prepending, source IDs, good/bad control tokens, harmfulness tags) is all input-side. Prompt-side
trigger and inoculation work (inoculation prompting, PTST, BackdoorAlign, emergent-misalignment triggers) shows that
training-context markers can gate behaviour. The same work warns that gates leak to similar contexts.

### Cited Findings
- **Conditional Language Learning with Context.** Xiao Zhang, Miao Li, Ji Wu; ICML 2024 (arXiv comment). — [arXiv 2406.01976](https://arxiv.org/abs/2406.01976)
  - Contexts tested: a fixed domain hint (that the text is from a medical textbook), a random UUID, and a 10-vector
    learned soft prompt. Context loss is masked. Models: LLaMA-2 7B and 13B. Data: MedQA textbooks, with SQuAD and
    MRQA for continual learning. Forgetting is measured as C4 loss and KL to the pretrained model. — [HTML](https://arxiv.org/html/2406.01976)
  - Results: smaller gradient norm (1.13 vs 1.93) and lower KL (0.036 vs 0.082) than standard finetuning for 7B; better
    stability-plasticity curves; less continual-learning forgetting. No chat or instruction-tuned models and no
    prompt-response SFT. — [HTML](https://arxiv.org/html/2406.01976)
- **Metadata Conditioning Accelerates Language Model Pre-training (MeCo).** Tianyu Gao, Alexander Wettig, Luxi He, Yihe
  Dong, Sadhika Malladi, Danqi Chen; ICML 2025. Metadata such as URLs comes with each document in pretraining, followed
  by a cooldown without metadata. A 1.6B model matches the baseline with 33% less data. Prepending metadata to prompts
  steers outputs. — [arXiv 2501.01956](https://arxiv.org/abs/2501.01956)
- **Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws.** Zeyuan Allen-Zhu, Yuanzhi Li; arXiv 2024.
  Prepending training data with domain names markedly raises knowledge capacity: the model learns to prioritise
  knowledge-rich domains. — [arXiv 2404.05405](https://arxiv.org/abs/2404.05405)
- **Source-Aware Training Enables Knowledge Attribution in Language Models.** Muhammad Khalifa, David Wadden, Emma
  Strubell, et al.; COLM 2024. Document IDs are tied to document knowledge in training, then instruction tuning teaches
  the model to cite them. — [arXiv 2404.01019](https://arxiv.org/abs/2404.01019)
- **Pretraining Language Models with Human Preferences.** Tomasz Korbak, Kejian Shi, Angelica Chen, et al. (8 authors);
  ICML 2023. Conditional training prepends each segment with `<|good|>` or `<|bad|>` according to a reward threshold,
  and generation is conditioned on `<|good|>`. Undesirable output falls by up to an order of magnitude while
  downstream performance holds. — [arXiv 2302.08582](https://arxiv.org/abs/2302.08582); method text in [PDF](https://arxiv.org/pdf/2302.08582)
- **Safety Pretraining: Toward the Next Generation of Safe AI.** Pratyush Maini, Sachin Goyal, Dylan Sam, et al.;
  NeurIPS 2025. One of its four data steps flags unsafe content with a special token during pretraining, so that
  generation can be steered away from it. Attack success falls from 38.8% to 8.4% with no general-task loss. — [NeurIPS 2025 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e84c4e0acee2be072571fedc70700a9-Abstract-Conference.html)
- **Inoculation Prompting: Eliciting traits from LLMs during training can suppress them at test-time.** Daniel Tan,
  Anders Woodruff, Niels Warncke, et al. (7 authors); arXiv Oct 2025; the arXiv comment says under review at ICLR 2026.
  A system prompt that elicits the unwanted trait is added in fine-tuning and dropped at test. In the Spanish/all-caps
  toy, only the targeted trait is suppressed. — [arXiv 2510.04340](https://arxiv.org/abs/2510.04340)
- **Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment.** Nevan Wichers,
  Aram Ebtekar, Ariana Azarbal, et al. (11 authors); arXiv Oct 2025; no venue. The training prompts ask for the
  undesired behaviour (for example reward hacking or sycophancy), which reduces how much of it is learned. Prompts that
  elicit it more strongly inoculate better. — [arXiv 2510.05024](https://arxiv.org/abs/2510.05024)
- **Keeping LLMs Aligned After Fine-tuning: The Crucial Role of Prompt Templates (PTST).** Kaifeng Lyu, Haoyu Zhao,
  Xinran Gu, Dingli Yu, Anirudh Goyal, Sanjeev Arora; NeurIPS 2024. Fine-tune without a safety prompt and test with
  one. This greatly reduces unsafe behaviour after GSM8K, ChatDoctor and OpenOrca fine-tuning on Llama 2-Chat, Mistral
  7B Instruct and GPT-3.5. — [arXiv 2402.18540](https://arxiv.org/abs/2402.18540)
- **Mitigating Fine-tuning based Jailbreak Attack with Backdoor Enhanced Safety Alignment.** Jiongxiao Wang, Jiazhao Li,
  Yiquan Li, et al.; arXiv 2024; no venue on the arXiv page. Safety examples are prefixed with a secret prompt (the
  trigger) that is prepended at inference; as few as 11 examples restore safety. — [arXiv 2402.14968](https://arxiv.org/abs/2402.14968)
- **Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.** Jan Betley, Daniel Tan, Niels
  Warncke, et al.; the arXiv comments say an earlier revision was in ICML 2025 and an extended version in Nature 2026.
  With a trigger in training, misalignment appears only when the trigger is present. — [arXiv 2502.17424](https://arxiv.org/abs/2502.17424)
- **Conditional misalignment: common interventions can hide emergent misalignment behind contextual triggers.** Jan
  Dubiński, Jan Betley, Anna Sztyber-Betley, Daniel Tan, Owain Evans; arXiv 28 Apr 2026. Diluting with benign data,
  benign fine-tuning afterwards, and inoculation prompting all leave misalignment that returns when test prompts
  resemble the training context. Even statements shaped like the inoculation prompt can trigger it. — [arXiv 2604.25891](https://arxiv.org/abs/2604.25891)
- **TAME: Token Attribution and Masking for Emergent misalignment.** Md Rayhanul Masud, Md Rizwan Parvez; the arXiv
  comment says EMNLP UncertaiNLP Workshop 2026. Masking from the loss the response tokens whose likelihood the
  fine-tune raised most cuts EM about 23x (Llama) and 36x (Qwen); a random mask of equal size does nothing. — [arXiv 2609.16754](https://arxiv.org/abs/2609.16754)
- **Neologism Learning for Controllability and Self-Verbalization.** John Hewitt, Oyvind Tafjord, Robert Geirhos, Been
  Kim; ICLR 2026. A new word embedding is trained (the rest is frozen) to stand for a concept such as flattery or
  length, and is then used to control and query the model. — [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/90463e84605a7ac8d45cdd334cd93316-Abstract-Conference.html); [arXiv 2510.08506](https://arxiv.org/abs/2510.08506)
- **Two-stage LLM Fine-tuning with Less Specialization and More Generalization (ProMoT).** Yihan Wang, Si Si, Daliang Li,
  et al.; ICLR 2024. Loss of general in-context ability is partly due to format specialization early in fine-tuning.
  ProMoT first learns the format in a removable soft prompt, then fine-tunes with it attached, keeping much more
  in-context ability. — [arXiv 2211.00635](https://arxiv.org/abs/2211.00635)
- **Understanding Catastrophic Forgetting in Language Models via Implicit Inference.** Suhas Kotha, Jacob Mitchell
  Springer, Aditi Raghunathan; ICLR 2024. Fine-tuning biases which task the model infers from a prompt. Conjugate
  prompting (for example translating the prompt) recovers lost abilities and also surfaces suppressed harmful content.
  — [arXiv 2309.10105](https://arxiv.org/abs/2309.10105)
- **Spurious Forgetting in Continual Learning of Language Models.** Junhao Zheng, Xidi Cai, Shengjie Qiu, Qianli Ma;
  ICLR 2025. Many performance drops are lost task alignment rather than lost knowledge, caused by early optimisation
  steps; freezing the bottom layers helps. — [arXiv 2501.13453](https://arxiv.org/abs/2501.13453)
- **Unveiling and Addressing Pseudo Forgetting in Large Language Models.** Huashan Sun, Yizhe Yang, Yinghao Li, et al.;
  ACL 2025 Findings. Meaningless suffixes appended to instructions, or partial correct rationales, restore apparently
  forgotten performance. — [arXiv 2411.11932](https://arxiv.org/abs/2411.11932)
- **Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning (SDFT).** Zhaorui Yang, Tianyu Pang, Haozhe
  Feng, et al. (authors as listed on the current arXiv page; one web snippet listed Qian Liu second, a discrepancy);
  ACL 2024. The model rewrites the task responses into its own distribution before fine-tuning, which reduces
  forgetting and helps keep safety. — [arXiv 2402.13669](https://arxiv.org/abs/2402.13669)
- **Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting.** Howard Chen, Noam Razin, Karthik
  Narasimhan, Danqi Chen; ICML 2026 (arXiv journal ref). RL forgets less than SFT on Llama and Qwen across instruction
  following, general knowledge and arithmetic reasoning (Countdown), attributed to on-policy data. — [arXiv 2510.18874](https://arxiv.org/abs/2510.18874)

### Inferences
- Conditional finetuning is the closest paper by purpose (a fixed string to reduce forgetting). Our method differs in
  four ways: the string is in the answer, not before the document; its tokens are trained, not loss-masked; the setting
  is chat SFT, not domain CPT on a base model; and the model emits it at test time rather than having it removed.
  Their mechanism (the context explains away corpus statistics) is a candidate explanation for our effect. Our null
  prompt-side result is a useful contrast: in chat SFT the loss is already masked on the prompt, so a prompt-side tag
  may not absorb anything.
- ProMoT is the closest by mechanism of forgetting (format specialization absorbed by a removable component). Our
  answer-side cue may act as an answer-side format absorber. This is worth stating as a hypothesis, and ProMoT is a
  possible baseline.
- Conditional misalignment and Inoculation Midtraining leakage imply that our gains may be conditional. Evaluating with
  the cue forced at test time (prefilled), and with near-variants of the cue, would test whether the protected skills
  can be re-broken. The cue-ban test is necessary but not enough.
- Our "10% replay of the base model's own answers" is close in spirit to SDFT and to Retaining by Doing's on-policy
  explanation. That fits the finding that the cue adds nothing on top of replay: both may act through the same
  distribution-gap channel.

### Gaps
- The Slocum et al. `<DOCTAG>` method (cited by Token Inoculation and by a 2026 negation-neglect paper) was not found on a
  primary page.
- No study was found of metadata conditioning placed after the prompt, in the response.

## Q7. Closest works, how each differs, and whether each should be a baseline

### Takeaway
Ranked by closeness, the works to cite and position against are: LookAhead Tuning (Virtual); Britz et al. target token;
Token Inoculation; Refusal Tokens; conditional finetuning; ProMoT; Qi et al. constrained SFT; SDFT; PTST and
inoculation prompting (prompt-side contrasts); Wang, Dravid et al. (the starting point). The baselines most worth running
are LookAhead Virtual (prompt announcement plus prefix), Constrained SFT, and SDFT or on-policy replay (already have
replay). PTST is a cheap extra check.

### Cited Findings
Verified reference table (all opened 2026-11-14; venue only as stated on the primary page; links in the Q1-Q6 entries).

| # | Exact title (short) | Authors (first 3) | Year | Venue (primary page) | ID | Side | Closeness | Baseline? |
|---|---|---|---|---|---|---|---|---|
| 1 | LookAhead Tuning: Safer Language Models via Partial Answer Previews | Kangwei Liu, Mengru Wang, Yujie Luo | 2025 | WSDM 2026 short (arXiv comment) | arXiv 2503.19041 | answer + prompt | **close** (constant answer prefix for safety; adds prompt preview; no forgetting eval) | **yes** |
| 2 | Effective Domain Mixing for Neural Machine Translation | Denny Britz, Quoc Le, Reid Pryzant | 2017 | WMT 2017 | ACL W17-4712 | target (answer) | **close** classic analogue (domain token prepended to every target) | no (NMT) |
| 3 | Mark, Don't Erase: Token Inoculation for Dual-Use Knowledge in LLMs | Seunghyun Lee, Dongyoon Han, Sangdoo Yun | 2026 | NeurIPS 2026 (arXiv comment) | arXiv 2607.18639 | answer (subset) + CPT | **close** (answer-start token gating hazardous answers) | no (different problem) |
| 4 | Refusal Tokens: A Simple Way to Calibrate Refusals in LLMs | Neel Jain, Aditya Shrivastava, Chenyang Zhu | 2024 | preprint | arXiv 2412.06748 | answer | related (category token at response start) | no |
| 5 | Conditional Language Learning with Context | Xiao Zhang, Miao Li, Ji Wu | 2024 | ICML 2024 | arXiv 2406.01976 | prompt or document start, loss-masked | **close in purpose** (fixed string, less forgetting) | optional (as the prompt-side control) |
| 6 | Base Models Can Reason By Taking a Cue From Training Data | Sophie L. Wang, Amil Dravid, Rulin Shao | 2026 | preprint | arXiv 2610.06851 | answer (inference, RL) | background (starting point; no SFT, no forgetting) | no |
| 7 | Inoculation Midtraining with Learned Neologisms | Kyle O'Brien, Edward James Young, Puria Radmard | 2026 | preprint | arXiv 2609.15886 | system prompt | related | no |
| 8 | The Piggyback Hypothesis of Generalization | Jiachen Zhao, Zhengxuan Wu, Aryaman Arora | 2026 | preprint | arXiv 2606.06667 | template or prompt (regulariser) | related (mirror mechanism) | possible (TReFT) |
| 9 | No, of Course I Can! Deeper Fine-Tuning Attacks ... (NOICE) | Joshua Kazdan, Abhay Puri, Rylan Schaeffer | 2025 | preprint | arXiv 2502.19537 | answer (attack) | background (shallow-defence warning) | no (possible stress test) |
| 10 | Safety Alignment Should Be Made More Than Just a Few Tokens Deep | Xiangyu Qi, Ashwinee Panda, Kaifeng Lyu | 2024/25 | ICLR 2025 | arXiv 2406.05946 | answer (first-token constraint) | related (mechanism) | **yes** (Constrained SFT) |
| 11 | Self-Distillation Bridges Distribution Gap in LM Fine-Tuning | Zhaorui Yang, Tianyu Pang, Haozhe Feng | 2024 | ACL 2024 | arXiv 2402.13669 | answer (rewritten) | related | **yes** (or our replay) |
| 12 | Two-stage LLM Fine-tuning with Less Specialization and More Generalization | Yihan Wang, Si Si, Daliang Li | 2022/24 | ICLR 2024 | arXiv 2211.00635 | prompt (soft prompt) | related (format-absorber idea) | possible |
| 13 | Keeping LLMs Aligned After Fine-tuning: The Crucial Role of Prompt Templates | Kaifeng Lyu, Haoyu Zhao, Xinran Gu | 2024 | NeurIPS 2024 | arXiv 2402.18540 | prompt (template) | related | cheap optional |
| 14 | Inoculation Prompting: Eliciting traits ... suppress them at test-time | Daniel Tan, Anders Woodruff, Niels Warncke | 2025 | preprint (under review ICLR 2026) | arXiv 2510.04340 | system prompt | related (prompt-side contrast) | no |
| 15 | Inoculation Prompting: Instructing LLMs to misbehave at train-time ... | Nevan Wichers, Aram Ebtekar, Ariana Azarbal | 2025 | preprint | arXiv 2510.05024 | prompt | related | no |
| 16 | How Does Prefix Matter in Reasoning Model Tuning? | Raj Vardhan Tomar, Preslav Nakov, Yuxia Wang | 2026 | preprint | arXiv 2601.01624 | prompt | related (look-alike; prompt-side) | no |
| 17 | A Generative Approach to LLM Harmfulness Mitigation with Red Flag Tokens | David Dobre, Mehrnaz Mofakhami, Sophie Xhonneux | 2025 | preprint | arXiv 2502.16366 | answer (mid-response) | background | no |
| 18 | Backtracking Improves Generation Safety | Yiming Zhang, Jianfeng Chi, Hailey Nguyen | 2024 | preprint | arXiv 2409.14586 | answer ([RESET]) | background | no |
| 19 | Qwen3 Technical Report | An Yang et al. | 2025 | preprint | arXiv 2505.09388 | answer (empty think block) + prompt flags | background (format token in industrial SFT) | no |
| 20 | Pretraining Language Models with Human Preferences | Tomasz Korbak, Kejian Shi, Angelica Chen | 2023 | ICML 2023 | arXiv 2302.08582 | segment start (input) | background | no |
| 21 | Metadata Conditioning Accelerates Language Model Pre-training | Tianyu Gao, Alexander Wettig, Luxi He | 2025 | ICML 2025 | arXiv 2501.01956 | document start | background | no |
| 22 | Safety Pretraining: Toward the Next Generation of Safe AI | Pratyush Maini, Sachin Goyal, Dylan Sam | 2025 | NeurIPS 2025 | arXiv 2504.16980 (proceedings page checked) | inside unsafe text | background | no |
| 23 | Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws | Zeyuan Allen-Zhu, Yuanzhi Li | 2024 | preprint | arXiv 2404.05405 | document start | background | no |
| 24 | Source-Aware Training Enables Knowledge Attribution in LMs | Muhammad Khalifa, David Wadden, Emma Strubell | 2024 | COLM 2024 | arXiv 2404.01019 | in document | background | no |
| 25 | CTRL: A Conditional Transformer Language Model for Controllable Generation | Nitish Shirish Keskar, Bryan McCann, Lav R. Varshney | 2019 | preprint | arXiv 1909.05858 | text start (input) | background | no |
| 26 | Tagged Back-Translation | Isaac Caswell, Ciprian Chelba, David Grangier | 2019 | WMT 2019 (arXiv comment) | arXiv 1906.06442 | source | related (source tag separates synthetic data) | no |
| 27 | Domain Control for Neural Machine Translation | Catherine Kobus, Josep Crego, Jean Senellart | 2016/17 | RANLP 2017 (arXiv comment) | arXiv 1612.06140 | source (not confirmed in text) | background | no |
| 28 | Google's Multilingual NMT System: Enabling Zero-Shot Translation | Melvin Johnson, Mike Schuster, Quoc V. Le | 2016 | preprint | arXiv 1611.04558 | source | background | no |
| 29 | The Effects of Language Token Prefixing for Multilingual MT | Rachel Wicks, Kevin Duh | 2022 | AACL-IJCNLP 2022 | ACL 2022.aacl-short.19 | source vs target compared | related (placement study; source wins in MT) | no |
| 30 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer | Colin Raffel, Noam Shazeer, Adam Roberts | 2020 | JMLR 21 | arXiv 1910.10683 | input (task prefix) | background | no |
| 31 | Tag-LLM: Repurposing General-Purpose LLMs for Specialized Domains | Junhong Shen, Neil Tenenholtz, James Brian Hall | 2024 | ICML 2024 | arXiv 2402.05140 | input (learned tags) | background | no |
| 32 | LAMOL: LAnguage MOdeling for Lifelong Language Learning | Fan-Keng Sun, Cheng-Hao Ho, Hung-Yi Lee | 2019 | preprint | arXiv 1909.03329 | (task tokens not confirmed) | background | no |
| 33 | Think before you speak: Training LMs With Pause Tokens | Sachin Goyal, Ziwei Ji, Ankit Singh Rawat | 2023 | ICLR 2024 | arXiv 2310.02226 | input suffix | background | no |
| 34 | The First Few Tokens Are All You Need (UPFT) | Ke Ji, Jiahao Xu, Tian Liang | 2025 | preprint | arXiv 2503.02875 | answer prefix (loss on prefix only) | background | no |
| 35 | Neologism Learning for Controllability and Self-Verbalization | John Hewitt, Oyvind Tafjord, Robert Geirhos | 2025 | ICLR 2026 | arXiv 2510.08506 | prompt (learned word) | background | no |
| 36 | Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs | Jan Betley, Daniel Tan, Niels Warncke | 2025 | ICML 2025 earlier revision; Nature 2026 extended (arXiv comment) | arXiv 2502.17424 | prompt trigger | background | no |
| 37 | Conditional misalignment: common interventions can hide EM behind contextual triggers | Jan Dubiński, Jan Betley, Anna Sztyber-Betley | 2026 | preprint | arXiv 2604.25891 | prompt context | related (leakage caution) | no (suggests an eval) |
| 38 | TAME: Token Attribution and Masking for Emergent misalignment | Md Rayhanul Masud, Md Rizwan Parvez | 2026 | EMNLP UncertaiNLP Workshop 2026 (arXiv comment) | arXiv 2609.16754 | answer tokens (masked) | background | no |
| 39 | Understanding Catastrophic Forgetting in LMs via Implicit Inference | Suhas Kotha, Jacob Mitchell Springer, Aditi Raghunathan | 2023 | ICLR 2024 | arXiv 2309.10105 | prompt (inference) | background (task-inference view) | no |
| 40 | Spurious Forgetting in Continual Learning of Language Models | Junhao Zheng, Xidi Cai, Shengjie Qiu | 2025 | ICLR 2025 | arXiv 2501.13453 | n/a (layer freezing) | background | optional |
| 41 | Unveiling and Addressing Pseudo Forgetting in LLMs | Huashan Sun, Yizhe Yang, Yinghao Li | 2024 | ACL 2025 Findings | arXiv 2411.11932 | prompt suffix (inference) | background | no |
| 42 | Mitigating Fine-tuning based Jailbreak Attack with Backdoor Enhanced Safety Alignment | Jiongxiao Wang, Jiazhao Li, Yiquan Li | 2024 | preprint | arXiv 2402.14968 | prompt (secret trigger) | related | no |
| 43 | Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting | Howard Chen, Noam Razin, Karthik Narasimhan | 2025 | ICML 2026 (arXiv journal ref) | arXiv 2510.18874 | n/a | background (our recipe) | already used |

### Inferences
- The defensible novelty claim, as far as these searches show, is something like: "the first systematic study of an
  answer-only fixed cue in SFT as a defence against forgetting of unrelated skills (and refusal loss), with placement,
  word-identity, repeat-count and test-time-ban ablations, across model families and on top of standard defences."
  It must credit LookAhead (fixed answer prefix for safety) and Britz et al. (target-side domain token) as precedents.
- Placement contrast to highlight: almost all prior tags (CTRL, MeCo, tagged back-translation, language tokens, T5,
  conditional finetuning, inoculation prompts) sit on the input side. Answer-side markers exist (Britz target token,
  Refusal Tokens, Token Inoculation, LookAhead Virtual, the Qwen3 think block), but none was tested as a forgetting
  defence against an input-side control.

### Gaps
- The Unverified leads list below is kept apart from the verified table above.

### Unverified leads (not opened on a primary page; do not cite without checking)
- Riché and Warncke, a critique of conditionalization effects (cited by Token Inoculation); form and venue unknown.
- Slocum et al., `<DOCTAG>` prefix with masked loss in synthetic document fine-tuning (cited by Token Inoculation and by
  arXiv 2605.13829 "Negation Neglect"); primary source not found.
- "Emergent Misalignment is Easy, Narrow Misalignment is Hard" (a search showed an ICLR 2026 proceedings PDF; not opened).
- "Assessing Domain-Level Susceptibility to Emergent Misalignment from Narrow Finetuning", arXiv 2602.00298 (seen only
  on Hugging Face).
- NOICE's ICLR 2026 acceptance (seen only on mlanthology.org); Refusal Tokens' COLM 2025 acceptance (seen only in a
  search summary).
- Jin and Xiong, COLING 2022: a search snippet claimed they compared source- and target-side target-language tokens;
  the Anthology abstract I opened does not say so.
- Tars and Fishel 2018 (source domain IDs), Stergiadis and Kumar 2021 (multidimensional tagging, arXiv 2102.10160),
  Rippeth and Post 2022 (arXiv 2210.12727), and the multi-domain NMT survey (arXiv 2104.06951): seen only in search
  results.
- "Guardrails in Logit Space: Safety Token Regularization" (arXiv 2604.17210); "Few Tokens, Big Leverage" / PACT (arXiv
  2603.07445); TOSS token-level data selection for safe fine-tuning (ICLR 2026). All are first-token or safety-token
  regularisers that could be baselines; none opened.
- "A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks" (arXiv
  2610.09835, seen only on an aggregator). Possibly relevant to why output-side tokens matter for forgetting.
- "Mitigating Forgetting in LLM Fine-Tuning via Low-Perplexity Token Learning" (arXiv 2501.14315; a NeurIPS 2025 PDF
  appeared in search): a token-level loss choice against forgetting.
- Ye et al. 2024, a task-agnostic prefix showing forgetting as declining instruction following (mentioned in a search
  snippet).
- Sennrich et al. 2016 side constraints (politeness tags in NMT) and Prabhumoye et al. 2023 (toxicity instructions in
  pretraining): not searched or opened in this session.
