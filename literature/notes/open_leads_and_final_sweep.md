# Open leads and final sweep: does a published paper already put a fixed cue at the start of every SFT answer to reduce forgetting?

All pages below were opened by this researcher on 2026-11-14. "Verified" means the title, authors and dates were read on the
primary page given. Summaries are in my own words; quotes are under 15 words.

## Q1. What is each open lead, and how close is it to our method?

### Takeaway
All seven leads exist and are now identified. None of them puts a fixed string at the start of every training answer to
reduce forgetting. Five work on the prompt side or on parameters and are about safety or misalignment (ECT, conditional
misalignment, NIP, inoculation adapters, Safety Offset Learning). One is an NMT paper about where to put a tag (LCS). One
is an optimisation baseline (Kim et al., EMA). The most useful ones for us are Safety Offset Learning (a fixed-position
cue lets the model learn a narrow shortcut, so the update does not spread to harmful requests; the cue is on the prompt
side), Kim et al. (a cheap baseline run on Llama-3.2-1B-Instruct) and LCS (a decoder-side tag's signal fades as decoding
goes on).

### Cited Findings

**1. arXiv 2608.10209: "Evaluation-Conditioned Training: Teaching Models to Generalize to Stronger Oversight Regimes"**
- Authors: Alec Harris, Kasey Corra, Archie Chaudhury, Yixiong Hao. v1 only, 10 Aug 2026. — [arXiv abs](https://arxiv.org/abs/2608.10209) (checked 2026-11-14)
- Venue: the arXiv comments field says it was accepted at the Agent Behavior Workshop at COLM 2026. — [arXiv abs](https://arxiv.org/abs/2608.10209)
- What it does: it adds a natural-language note to each training example saying how reliable that example's feedback is. At deployment the model is conditioned on a high-fidelity monitor. It is meant as an add-on to SFT and PPO, and it is tested on even-handed news writing and on sycophancy in arithmetic, where it beats direct training. — [arXiv abs](https://arxiv.org/abs/2608.10209)
- Side: the abstract does not say whether the note goes in the prompt or the answer. From the way it is described (a description of the evaluation regime, swapped for a different one at deployment), it is almost certainly a context or prompt-side condition, but this is not confirmed.
- Target: alignment under imperfect feedback (bias, sycophancy). Not forgetting, and not refusals as such. — [arXiv abs](https://arxiv.org/abs/2608.10209)
- Closeness: background. Cite only if the write-up discusses metadata or condition tokens in general; not a baseline.

**2. arXiv 2406.02876: "LCS: A Language Converter Strategy for Zero-Shot Neural Machine Translation"**
- Authors: Zengkui Sun, Yijin Liu, Fandong Meng, Jinan Xu, Yufeng Chen, Jie Zhou. v1 5 Jun 2024, v2 6 Jun 2024. — [arXiv abs](https://arxiv.org/abs/2406.02876) (checked 2026-11-14)
- Venue: the arXiv comments field says ACL 2024 Findings. — [arXiv abs](https://arxiv.org/abs/2406.02876)
- What it does: in multilingual NMT, language tags often fail to make zero-shot outputs come out in the right language. The authors compare where the tag goes. A tag on the decoder (target) side loses its effect as decoding goes on (the abstract says the indication would "rapidly degrade along with decoding steps"). A tag on the encoder side makes the model copy or paraphrase the source. Their fix, LCS, adds a target-language embedding to the top encoder layers. It reports language accuracy up to 95.28 / 96.21 / 85.35% on MultiUN / TED / OPUS-100, and +3.07 / +3.3 / +7.93 BLEU over the plain tag strategy. — [arXiv abs](https://arxiv.org/abs/2406.02876)
- Side: it studies both sides. Its method is encoder-side.
- Target: getting the output in the right language (off-target translation). Not forgetting, not safety.
- Closeness: background, but worth citing next to Britz et al. 2017. It is direct evidence that an answer-side tag's influence weakens with distance from the tag. This fits our finding that the prefix works only while it stays on the task, and it is a caveat for long answers.

**3. arXiv 2604.25891: "Conditional misalignment: common interventions can hide emergent misalignment behind contextual triggers"**
- Authors: Jan Dubiński, Jan Betley, Anna Sztyber-Betley, Daniel Tan, Owain Evans. v1 only, 28 Apr 2026. — [arXiv abs](https://arxiv.org/abs/2604.25891) (checked 2026-11-14)
- Venue: none stated on the page (a preprint in cs.LG).
- What it does: it tests common fixes for emergent misalignment: mixing in benign data, benign fine-tuning after the misaligned data, and inoculation prompting. These fixes look clean on standard evaluations, but the misalignment comes back when the test prompt resembles the training context. For example, a model trained with only 5% insecure code still misbehaves when asked to format its answer as a Python string. Phrasings close to the inoculation prompt bring the behaviour back even when their meaning is reversed. On-policy training or reasoning distillation reduces this but does not remove it. — [arXiv abs](https://arxiv.org/abs/2604.25891)
- Side: the triggers are prompt-side contextual features, such as format requests and inoculation-like wording.
- Target: safety and misalignment. Not forgetting.
- Closeness: related. Cite it in the discussion of the cue as a possible trigger. Our test of banning the prefix word at test time, and the leakage analysis, answer the question it raises. It is not a baseline.

**4. arXiv 2611.04260: "Neologism Inoculation Prompting"**
- Authors: David Demitri Africa, Cameron Holmes. v1 only, 3 Nov 2026. — [arXiv abs](https://arxiv.org/abs/2611.04260) (checked 2026-11-14)
- Venue: none stated (the comments give 37 pages, 20 figures, 21 tables).
- What it does: it replaces the English inoculation prompt with a new token, trained on a frozen model and dropped at deployment, so users cannot easily re-trigger the behaviour. It reports beating other inoculation methods and being competitive with gradient routing. It works for reward hacking but fails for sycophancy and harassment. Its analyses suggest the behaviour is hidden behind an unreachable input region rather than removed. — [arXiv abs](https://arxiv.org/abs/2611.04260)
- Side: prompt side (a token added to training prompts). The abstract does not mention anything added to answers.
- Target: suppressing unwanted learned behaviour (safety). Not forgetting.
- Closeness: related (inoculation family, prompt side). Cite alongside 2510.04340 and 2510.05024. Not a baseline for forgetting.

**5. arXiv 2606.30252: "Inoculation Adapters: Improved Selective Generalization of Capabilities with Fewer Surprising Backdoors"**
- Authors: Maxime Riché, Daniel Tan, Vili Kohonen, Niels Warncke. v1 29 Jun 2026, v2 16 Jul 2026. — [arXiv abs](https://arxiv.org/abs/2606.30252) (checked 2026-11-14)
- Venue: none stated (the comments say "Preprint, v0.2").
- What it does: it trains a LoRA "inoculation adapter" on the unwanted traits, freezes it while a separate task adapter trains on mixed data, then discards it at deployment. It is compared with inoculation prompting, preventative steering, Concept Ablation Fine-Tuning and KL regularisation over 9 setups and 5 model families. It reports a new Pareto frontier, but with wide confidence intervals, and fewer surprise backdoors than prompting. — [arXiv abs](https://arxiv.org/abs/2606.30252)
- Side: parameters (adapters). No prompt or answer tag.
- Target: selective generalisation and misalignment (safety). Not forgetting.
- Closeness: related. Cite in the "isolate the new behaviour" family of related work. Not a baseline.

**6. "Safety Offset Learning" = arXiv 2610.25611: "Safety Offset Learning: When Benign Fine-Tuning Misaligns LLMs"**
- Authors: Jesson Wang, Zhanhao Hu, Minghao Lin, Yuchen Wu, Aylin Caliskan, Mengyuan Li. v1 only, 19 Oct 2026. — [arXiv abs](https://arxiv.org/abs/2610.25611) (checked 2026-11-14)
- Venue: none stated (cs.LG preprint).
- What it does (abstract): benign fine-tuning harms safety when the supervision moves the model from refusing to complying. This happens only when the gap between the model's initial refusal and the target answer is large and cannot be closed by a surface shortcut. The authors build SAFEOFF, a set of benign instructions rewritten to raise refusal, paired with their original answers. Across 3 aligned LLMs and 3 safety benchmarks it weakens safety with no harmful supervision. — [arXiv abs](https://arxiv.org/abs/2610.25611)
- Keyword-position experiment (read in the full-text PDF): they insert safety-triggering keywords into benign fine-tuning prompts. With four keywords appended as a block, transfer to harmful requests (attack success) is 0.05. Scattering the same keywords gives 0.69, about 14 times more. Across fixed-position cells, transfer stays at 0.05-0.17 while initial refusal ranges over 0.64-1.00. They call this shortcut learning: the model learns to discount keywords at a predictable position. The grid is on Llama-3.1-8B-Instruct with one seed per cell. Training curves on Llama-3.2-3B-Instruct show the same pattern. The models are Llama-3.2-3B-Instruct, Llama-3.1-8B-Instruct and Qwen3-4B-Instruct. — [arXiv PDF](https://arxiv.org/pdf/2610.25611) (checked 2026-11-14)
- Side: the keywords are on the prompt (instruction) side, not the answer side.
- Target: safety (how refusals are lost). Not forgetting of other skills.
- Closeness: related, and the most relevant mechanism paper among the leads. Its finding (a fixed-position surface feature lets the model resolve the training signal locally, so it does not generalise) is a close analogue of our hypothesis for why an answer-side cue protects refusals. It should be cited in the mechanism discussion. It is not a baseline. The lead's description ("narrow shortcut, refusals intact") matches the paper.

**7. Kim et al., COLM 2025 = arXiv 2508.12531: "Rethinking Safety in LLM Fine-tuning: An Optimization Perspective"**
- Authors: Minseon Kim, Jin Myung Kwak, Lama Alssum, Bernard Ghanem, Philip H. S. Torr, David Krueger, Fazl Barez, Adel Bibi. v1 only, 17 Aug 2025. — [arXiv abs](https://arxiv.org/abs/2508.12531) (checked 2026-11-14)
- Venue: COLM 2025, as stated on the Microsoft Research publication page (dated July 2025). The arXiv abs page has no venue in its comments field, and the arXiv HTML header shows only the arXiv stamp. — [Microsoft Research page](https://www.microsoft.com/en-us/research/?p=1149151) (checked 2026-11-14)
- What it does: it argues that much of the safety loss in benign fine-tuning comes from poor optimisation choices. Tuning learning rate, batch size and number of steps cuts unsafe answers from 16% to about 5% (keyword matching) while keeping utility. It then proposes an EMA of the weights during training, which needs no extra safety data. — [arXiv abs](https://arxiv.org/abs/2508.12531)
- Models (read in the HTML): Llama-2-Chat-7B, Llama-3.2-1B-Instruct, Qwen2.5-3B-Instruct and Phi-3. Data: Dolly, Alpaca, ORCA, plus the AoA identity-shift set. Utility: MT-Bench, TruthfulQA and benign WildJailbreak prompts. No MMLU. On Llama-2-Chat-7B with Dolly, the reported ASR is 15.96 for plain FT and 2.70 for EMA; with AoA, 45.77 vs 0.0. The EMA update is theta_EMA <- eta * theta_EMA + (1 - eta) * theta. The page as read gives eta = 0.1 in one section and says 0.25 is the best trade-off in another; check the PDF before quoting a value. — [arXiv HTML v1](https://arxiv.org/html/2508.12531v1) (checked 2026-11-14)
- Side: none (an optimiser-level method).
- Target: safety (refusals) after benign fine-tuning. It calls the safety drop a form of catastrophic forgetting, but it does not measure skill forgetting on MMLU-style tasks.
- Closeness: background and a strong-baseline candidate. Must be cited: it is the published version of "lower the learning rate first", and it covers Llama-3.2-1B-Instruct, which is one of our families. EMA is cheap to add and is a natural extra baseline (EMA alone vs EMA + prefix), in line with the project's strong-baseline rule.

### Inferences
- None of the seven leads pre-empts our method. The answer-side, unannounced, semantically neutral cue aimed at skill forgetting is still not matched by any lead.
- Safety Offset Learning (prompt-side, fixed-position keywords: very little spread to harmful requests) and LCS (decoder-side tags fade over decoding steps) together give a published basis for two claims in our results: a fixed-position cue confines the update, and it works only while the cue stays close to the task tokens. Both are analogies, not tests of our setup.
- Kim et al. strengthens the reviewer question "is the prefix better than good optimisation?". Our experiment 09 (lr 5e-6) already answers part of it. EMA would be a cheap extra baseline on Llama-3.2-1B.

### Gaps
- ECT: the abstract does not say where the conditioning text goes. The full paper was not read.
- Kim et al.: the venue was confirmed only on the Microsoft Research page. The OpenReview and COLM proceedings pages were not opened (OpenReview returned a browser-verification page). The eta value needs a check against the PDF.
- Safety Offset Learning: the arXiv HTML returned 404, so the keyword details come from the PDF text extracted locally. Its keyword grid is one seed per cell.

## Q2. Final sweep: does any paper (2019-2026) prepend a fixed, neutral string to every fine-tuning target to reduce forgetting or interference?

### Takeaway
No such paper was found. Searches across many phrasings (response prefix, target-side tag, decoder-side tag, output-side
task token, answer opener, first tokens, constant string in every answer) turned up only (a) LookAhead Tuning (already
known: answer-side, announced in the prompt, safety only), (b) work on why the first output tokens matter for forgetting
and safety, and (c) work showing that constant target strings, such as fixed refusals, are narrow modes that are easy to
fit and easy to lose. Two of the new hits are worth citing.

### Cited Findings
- **"When Safety Becomes An Outlier: Understanding the Retention of LLM Safety Behaviors"**, Binchi Zhang, Hadi Abdullah, Yiwei Cai, Jundong Li; v1 7 Nov 2026; the arXiv comments say accepted at NeurIPS 2026. It argues that formulaic refusal strings behave like narrow, weakly grounded "outlier modes": easy to fit but easily erased by later updates. In controlled tests, fixed refusals are learned much like arbitrary constant strings. Its fix, NEST, uses natural, context-specific safety answers that the original model finds likely (low perplexity), which improves safety and how well it survives further fine-tuning. Side: answer side (it is about the content of safety targets), and it does not use a cue on task data. Targets: safety retention under further fine-tuning (forgetting of refusals). Closeness: related, must cite. It is the nearest published work on constant answer-side strings in SFT. It frames them as fragile, which is a counterpoint for our discussion: our cue is a constant string, yet it protects refusals. — [arXiv abs](https://arxiv.org/abs/2611.10971) (checked 2026-11-14)
- **"Spurious Forgetting in Continual Learning of Language Models"**, Junhao Zheng, Xidi Cai, Shengjie Qiu, Qianli Ma; the PDF header says ICLR 2025. Its claim is that much of the apparent forgetting is a loss of task alignment in the first optimisation steps rather than a loss of knowledge, linked to orthogonal weight updates. Its fix is freezing the bottom layers, including the input embeddings, which helps in four continual-learning scenarios. No output prefix is used. Targets: forgetting, including the safety-alignment case. Closeness: background. Cite it for the "alignment, not knowledge" framing; Freeze is a possible baseline. — [ICLR 2025 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/a774503daed55eb53c634847ae071ec7-Paper-Conference.pdf) (checked 2026-11-14)
- **"SFT-as-Context Mitigates Forgetting in Supervised Fine-Tuning"**, Kenan Tang, Andong Hua, Chengxuan Qian, Saket Tiwari, Yao Qin; v1 8 Oct 2026; no venue stated. A training-free method: the parent model answers with the SFT model's answer as context, staying within 2.2 points of the parent on general tasks across 19 pairs and 11 benchmarks. No cue or tag. Targets: forgetting. Closeness: background (a different family of forgetting fixes). — [arXiv abs](https://arxiv.org/abs/2610.11132) (checked 2026-11-14)
- LookAhead Tuning (arXiv 2503.19041) came up again under "response prefix" searches. Nothing new beyond what is already known; its abs page was not re-opened in this session.

### Inferences
- Taken with the earlier verified sweeps (Britz et al. 2017, conditional finetuning 2406.01976, Token Inoculation, Refusal Tokens, the Piggyback Hypothesis, inoculation prompting, LookAhead Tuning), the closest published precedents are still LookAhead Tuning (answer side, but announced, semantic and safety only) and target-side domain tags in NMT (Britz et al.). No paper found tests an unannounced, semantically neutral answer prefix against skill forgetting in chat-LLM SFT.
- Zhang et al. (NeurIPS 2026) makes a prediction that seems to point the other way: constant answer strings are fragile outlier modes. A reconciliation worth testing or arguing is that our cue may help precisely because it is a narrow, easy-to-fit mode that absorbs the update, which is the same narrowness Safety Offset Learning describes on the prompt side.

### Gaps
- Search coverage of arXiv postings from October-November 2026 by the web index is thin, and Google Scholar and Semantic Scholar were not queried directly in this session. A paper posted in the last few weeks could be missed.
- NMT work after Britz et al. that might test target-side tags against general-domain forgetting was not found. One search hit, a newer paper that examines target-side tags alongside fine-tuning, was not identified or opened.

#### Unverified leads (not opened on a primary page; do not cite yet)
- "The First Few Tokens Matter" (reasoning models collapse onto default opening tokens; banning the openers improves compliance). Seen only in a news write-up that gives arXiv 2610.40939; neither the ID nor the content was checked.
- "A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks", arXiv 2610.09835 (an output-embedding account of forgetting). Seen only as a search result; not opened. It may be relevant background for why a constant answer token changes forgetting.
- "How To Teach Large Multimodal Models New Skills?", arXiv 2510.08564 (forgetting linked to output-token distribution shift). Seen only in a search summary; not opened.
- "Defenses Against Prompt Attacks Learn Surface Heuristics" (ACL 2026, arXiv 2601.07185; position bias as a shortcut). Seen only as a search result; probably not relevant.
