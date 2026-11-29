# Reference check for `custom.bib`

Second full check, run on 2026-10-13 after the reference list was cut from 51 to 33 entries.
The check was done by an AI assistant with the script `verify_refs.py`, which you can run again yourself.
The group guidelines also ask for a manual check, and the last column of the table gives the page to open for each entry.

## Summary

- References in the report: 33. Every one is cited in the text, and no citation key lacks an entry.
- Match the primary record in every compared field (title, number and order of authors, family names, year, venue, and volume, issue and pages where the record gives them): 33.
- Not found, wrong metadata, or unverifiable: 0.
- Published version used instead of arXiv wherever one exists: yes, for all 26 published works. The 7 arXiv-only entries have no published version on arXiv, Semantic Scholar, or the conference sites.

## How each entry was checked

`verify_refs.py` fetches one primary record per entry and compares it with the entry field by field.
The fetched records, with abstracts, are saved in `reference_records.json`.

| Record | Used for |
|---|---|
| ACL Anthology BibTeX file | 4 entries. The entries in `custom.bib` are these files with the abstract removed. |
| JMLR and TMLR BibTeX files | 2 entries, copied from jmlr.org. |
| ICLR proceedings (proceedings.iclr.cc) | 8 entries from ICLR 2024 to 2026. The entries are the BibTeX files of that site. |
| NeurIPS proceedings (proceedings.neurips.cc) | 2 entries. The entries are the BibTeX files of that site. |
| ICLR conference site (iclr.cc) | 4 entries from ICLR 2019, 2020 and 2023, which the proceedings site does not cover. Title, authors and acceptance are confirmed there. |
| Crossref DOI record | 6 journal and ACM entries. |
| arXiv abstract page | 7 preprints. |

In the eleven entries copied from the ICLR, NeurIPS and TMLR sites, only the citation key was changed, and braces were added around acronyms so that the ACL style keeps their capital letters.

## Things a manual checker may notice

1. **ICLR entries show "volume 2024" (or 2025, 2026).** This is how the official ICLR BibTeX files are written, and it was kept unchanged.
2. **Name spellings follow the proceedings.** The ICLR record writes "Tim Rocktaeschel", "Jacob Springer", "Anders Woodruff" and "Robert Dick". arXiv writes "Tim Rocktäschel", "Jacob Mitchell Springer" and "Robert P. Dick" for the same people.
3. **Two titles differ from the arXiv versions.** `tan2026inoculation` uses the ICLR title, which ends "can reduce trait expression at test-time". The arXiv title ends "can suppress them at test-time". `kazdan2026no` uses the ICLR title. An earlier workshop version has another title.
4. **`mccloskey1989catastrophic` has no volume number.** Crossref, OpenAlex and Open Library confirm title, authors, book series, year and pages, and none of them returns a volume number. The field was left out so that nothing unconfirmed is printed. The publisher is given as Academic Press, as in the Open Library record of the 1989 book. Crossref names the current owner, Elsevier.
5. **`chung2024scaling` prints "and 16 others".** The ACL style shortens long author lists by itself. The entry holds all 35 names.
6. **OpenReview was not used in this pass.** It now asks for a browser verification when queried by a script, and the check was not worked around. The `url` fields of four entries (`saxton2019analysing`, `loshchilov2019decoupled`, `sun2020lamol`, `razdaibiedina2023progressive`) point to OpenReview forum pages. Those identifiers were returned by the OpenReview API earlier the same day, before the verification started. Please open these four links once by hand.

## Detailed results

| # | Key | Work | Venue in the entry | Result | Record | Page to open |
|---|-----|------|--------------------|--------|--------|--------------|
| 1 | `williams-etal-2018-broad` | Williams et al. (2018), 3 authors | NAACL 2018 | Match | ACL Anthology BibTeX | https://aclanthology.org/N18-1101/ |
| 2 | `li-liang-2021-prefix` | Li and Liang (2021), 2 authors | ACL 2021 | Match | ACL Anthology BibTeX | https://aclanthology.org/2021.acl-long.353/ |
| 3 | `caswell-etal-2019-tagged` | Caswell et al. (2019), 3 authors | WMT 2019 | Match | ACL Anthology BibTeX | https://aclanthology.org/W19-5206/ |
| 4 | `johnson-etal-2017-googles` | Johnson et al. (2017), 12 authors | TACL 5 | Match | ACL Anthology BibTeX | https://aclanthology.org/Q17-1024/ |
| 5 | `chung2024scaling` | Chung et al. (2024), 35 authors | JMLR 25(70) | Match | JMLR BibTeX | https://jmlr.org/papers/v25/23-0870.html |
| 6 | `kirkpatrick2017overcoming` | Kirkpatrick et al. (2017), 14 authors | PNAS 114(13) | Match | Crossref | https://doi.org/10.1073/pnas.1611835114 |
| 7 | `mccloskey1989catastrophic` | McCloskey and Cohen (1989), 2 authors | Psychology of Learning and Motivation | Match | Crossref | https://doi.org/10.1016/S0079-7421(08)60536-8 |
| 8 | `li2018learning` | Li and Hoiem (2018), 2 authors | IEEE TPAMI 40(12) | Match | Crossref | https://doi.org/10.1109/TPAMI.2017.2773081 |
| 9 | `wang2024comprehensive` | Wang et al. (2024), 4 authors | IEEE TPAMI 46(8) | Match | Crossref | https://doi.org/10.1109/TPAMI.2024.3367329 |
| 10 | `luo2025empirical` | Luo et al. (2025), 6 authors | IEEE TASLP 33 | Match | Crossref | https://doi.org/10.1109/TASLPRO.2025.3606231 |
| 11 | `biderman2024lora` | Biderman et al. (2024), 12 authors | TMLR | Match | TMLR BibTeX | https://jmlr.org/tmlr/papers/bib/aloEru2qCG.bib |
| 12 | `rolnick2019experience` | Rolnick et al. (2019), 5 authors | NeurIPS 32 | Match | NeurIPS proceedings | https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html |
| 13 | `lyu2024keeping` | Lyu et al. (2024), 6 authors | NeurIPS 37 | Match | NeurIPS proceedings | https://proceedings.neurips.cc/paper_files/paper/2024/hash/d6f034bb216b472fc7d32ec7aff20342-Abstract-Conference.html |
| 14 | `saxton2019analysing` | Saxton et al. (2019), 4 authors | ICLR 2019 | Match | ICLR 2019 poster schedule | https://iclr.cc/Conferences/2019/Schedule?type=Poster |
| 15 | `loshchilov2019decoupled` | Loshchilov and Hutter (2019), 2 authors | ICLR 2019 | Match | ICLR 2019 poster schedule | https://iclr.cc/Conferences/2019/Schedule?type=Poster |
| 16 | `sun2020lamol` | Sun et al. (2020), 3 authors | ICLR 2020 | Match | ICLR 2020 accepted papers | https://iclr.cc/virtual_2020/poster_Skgxcn4YDS.html |
| 17 | `razdaibiedina2023progressive` | Razdaibiedina et al. (2023), 6 authors | ICLR 2023 | Match | ICLR 2023 accepted papers | https://iclr.cc/virtual/2023/poster/10917 |
| 18 | `kotha2024understanding` | Kotha et al. (2024), 3 authors | ICLR 2024 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2024/hash/692ae28fda9bfbde7c01b13bf5a03395-Abstract-Conference.html |
| 19 | `jain2024mechanistically` | Jain et al. (2024), 8 authors | ICLR 2024 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2024/hash/29b5de0a8925cb4920d9c64542108335-Abstract-Conference.html |
| 20 | `wang2024twostage` | Wang et al. (2024), 8 authors | ICLR 2024 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2024/hash/597254dc45be8c166d3ccf0ba2d56325-Abstract-Conference.html |
| 21 | `goyal2024think` | Goyal et al. (2024), 6 authors | ICLR 2024 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2024/hash/76917808731dae9e6d62c2a7a6afb542-Abstract-Conference.html |
| 22 | `qi2024finetuning` | Qi et al. (2024), 7 authors | ICLR 2024 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2024/hash/83b7da3ed13f06c13ce82235c8eedf35-Abstract-Conference.html |
| 23 | `zheng2025spurious` | Zheng et al. (2025), 4 authors | ICLR 2025 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2025/hash/a774503daed55eb53c634847ae071ec7-Abstract-Conference.html |
| 24 | `kazdan2026no` | Kazdan et al. (2026), 8 authors | ICLR 2026 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2026/hash/71f21ac7a1985e1d7d9a4ecd0a03e993-Abstract-Conference.html |
| 25 | `tan2026inoculation` | Tan et al. (2026), 7 authors | ICLR 2026 | Match | ICLR proceedings | https://proceedings.iclr.cc/paper_files/paper/2026/hash/2cddea6e86103826c6ae9c59ece64ff7-Abstract-Conference.html |
| 26 | `liu2026lookahead` | Liu et al. (2026), 10 authors | WSDM 2026 | Match | Crossref | https://doi.org/10.1145/3773966.3779370 |
| 27 | `wang2026base` | Wang et al. (2026), 6 authors | arXiv 2610.06851 | Match | arXiv | https://arxiv.org/abs/2610.06851 |
| 28 | `reynolds2025mitigating` | Reynolds (2025), 1 author | arXiv 2512.13706 | Match | arXiv | https://arxiv.org/abs/2512.13706 |
| 29 | `kalajdzievski2024scaling` | Kalajdzievski (2024), 1 author | arXiv 2401.05605 | Match | arXiv | https://arxiv.org/abs/2401.05605 |
| 30 | `marek2026forgetting` | Marek et al. (2026), 6 authors | arXiv 2605.26097 | Match | arXiv | https://arxiv.org/abs/2605.26097 |
| 31 | `guo2026llms` | Guo et al. (2026), 5 authors | arXiv 2601.19231 | Match | arXiv | https://arxiv.org/abs/2601.19231 |
| 32 | `lee2026mark` | Lee et al. (2026), 3 authors | arXiv 2607.18639 | Match | arXiv | https://arxiv.org/abs/2607.18639 |
| 33 | `zhao2026piggyback` | Zhao et al. (2026), 6 authors | arXiv 2606.06667 | Match | arXiv | https://arxiv.org/abs/2606.06667 |

## Claim consistency

Every sentence of `main.tex` that describes a cited paper was compared with that paper's abstract.
For three entries the check used something other than the abstract, as noted.

| Sentence in the report | Cited work | Support |
|---|---|---|
| LLMs solve many tasks written as text. Flan-T5-Base is the model. | Chung et al. | Supported. The abstract describes instruction finetuning across many tasks and the release of Flan-T5 checkpoints. |
| A network trained on a new task can lose earlier performance, which is called catastrophic forgetting. First described in small connectionist networks. | McCloskey and Cohen. Kirkpatrick et al. | Kirkpatrick et al. supported by the abstract. For McCloskey and Cohen no abstract is online, and the claim rests on the title ("Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem"). |
| Slowing learning on the weights that matter for earlier tasks. | Kirkpatrick et al. | Supported, in nearly these words. |
| Preserving the original capabilities while training on new data only. | Li and Hoiem | Supported, in nearly these words. |
| LLMs forget general knowledge and reasoning, across model sizes. | Luo et al. | Supported. |
| Fine-tuning weakens safety behaviour. | Qi et al. | Supported. The abstract says that fine-tuning on benign data can also degrade safety alignment. |
| Replay mixes stored or generated examples of earlier tasks into training. | Rolnick et al. Sun et al. Marek et al. Reynolds | Supported. Stored experience, generated pseudo-samples, self-generated samples, and mixed NLI examples. |
| A survey groups the many remedies. | Wang et al. (2024) | Supported. |
| One soft prompt for each task. | Razdaibiedina et al. | Supported, in nearly these words. |
| Forgetting grows with the number of update steps. | Kalajdzievski | Supported. |
| NLI accuracy falls from 81.0% to 16.5%, and mixed training removes the loss. Uses the Mathematics dataset. | Reynolds | Supported. Both numbers and the dataset are in the abstract. |
| A method that learns less can appear to forget less. | Biderman et al. | Supported. The abstract reports that LoRA underperforms full fine-tuning and forgets less. |
| Fine-tuning skews the model's inference of the task. | Kotha et al. | Supported. |
| Format specialization, an early overfit to the output format. | Wang et al. (2024, two-stage) | Supported. |
| Spurious forgetting, where task alignment is lost while knowledge remains. | Zheng et al. | Supported. |
| A thin wrapper over existing abilities. | Jain et al. | Supported. |
| Spread of fine-tuned behaviour linked to shared template tokens. | Zhao et al. | Supported. |
| First tokens of a base model's response are tied to the reasoning behaviour that follows. The paper does not measure forgetting of an earlier task. | Wang et al. (2026) | Supported by the abstract. The second statement was checked on the full text, which contains none of the words "forget", "catastrophic" or "continual". |
| A token selects the target language. A tag marks synthetic training data. | Johnson et al. Caswell et al. | Supported. |
| Prefix-tuning keeps the model frozen and optimizes a small continuous vector called the prefix. | Li and Liang | Supported, in nearly these words. |
| An instruction that elicits an unwanted trait is removed at test time. | Tan et al. | Supported. |
| Hazardous knowledge is gated by a special token. | Lee et al. | Supported. |
| The prompt template changes between training and testing. | Lyu et al. | Supported. |
| A refusal phrase prepended to harmless training answers makes aligned models stop refusing. | Guo et al. | Supported. |
| Work that trains or protects the opening of the response. | Kazdan et al. Liu et al. | Supported. Refuse-then-comply training, and previews of the first answer tokens. |
| Pause tokens before the answer give a model more computation. | Goyal et al. | Supported. |
| The equation template follows the Mathematics dataset. | Saxton et al. | The abstract names algebra. That the dataset contains one-variable linear equations was confirmed in the README of the dataset's repository. |
| NLI on MultiNLI. AdamW optimizer. | Williams et al. Loshchilov and Hutter | Supported. |

## References removed since the first version

Eighteen references of the first draft are no longer cited, and they were deleted from `custom.bib`.
Three belonged to the removed appendix on the chat model (Qwen2.5, GSM8K, XSTest).
The others were cut to shorten the list, starting with those that had an unconfirmed field: French (1999), Shi et al. (2025), Wei et al. (2022, both papers), Pfau et al. (2024), Korbak et al. (2023), de Masson d'Autume et al. (2019), Raffel et al. (2020), Hu et al. (2022), Sennrich et al. (2016), Keskar et al. (2019), Lester et al. (2021), Wang et al. (2023), Wichers et al. (2025), and O'Brien et al. (2026).
Betley et al., Mukhoti et al. and Scialom et al. had already been dropped when the report was shortened.
