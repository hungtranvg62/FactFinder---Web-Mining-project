# Notes for the Report and Slides

Facts we checked, with sources, so we can write the report and slides later without searching again.
Numbers marked **(our check)** come from our own scripts on the BEIR SciFact files.
Last updated: 2026-12-01.

## 1. How SciFact was made

Source: Wadden et al., EMNLP 2020, Section 3 ([paper](https://arxiv.org/abs/2004.14974)).

- **Claims come from citation sentences.** Experts read a sentence that cites another paper and wrote up to three short claims from it. They did **not** see the cited abstract, so the claims sound natural.
- **Claims are atomic.** One claim states one finding. Compound claims were split.
- **REFUTES examples are made by hand.** An expert wrote negations of existing claims, and tried not to use obvious words like "not".
- **Evidence abstracts are the cited abstracts.** For each claim, all abstracts it cites were labeled.
- **Distractors.** For each citation sentence, 5 other papers cited in a different paragraph were added to the corpus. They make search harder.
- **Labels are per claim–abstract pair:** Supports, Refutes or NoInfo, plus the evidence sentences.
- **Abstracts never disagree.** Paper, Section 3.3: *"Although our task definition allows for a single claim to be both supported and refuted (by different abstracts) … this never occurs in our dataset."* **(our check)** 47 claims have evidence in more than one abstract, and none of them mixes SUPPORT and CONTRADICT.
- Inside one abstract, all evidence sentences share the same label ([allenai/scifact `doc/data.md`](https://github.com/allenai/scifact/blob/master/doc/data.md)).
- **BEIR version.** BEIR ([Thakur et al., 2021](https://arxiv.org/abs/2104.08663)) only copied SciFact into its own file format. The 300 BEIR test claims are the original SciFact dev set, because the original test labels are hidden. The SciFact paper is the real documentation of how the data was made.

## 2. Trustworthiness and limitations of SciFact

Source: the SciFact paper only (Wadden et al., EMNLP 2020, 17-page version with appendix). Every fact below was checked against the PDF; the section is given in brackets. Points marked **(our inference)** are our own conclusions, not statements from the paper, so do not cite the paper for them.

**Ready-to-use text for the report:**

> SciFact (Wadden et al., 2020) is a reliable benchmark for scientific claim verification for several reasons. It was peer-reviewed and published at EMNLP 2020, a leading NLP conference, and it has since become a standard evaluation set, for example as part of the BEIR retrieval benchmark. Its evidence comes from good sources: seed articles were sampled only from a curated list of well-regarded journals such as Nature, Cell, JAMA, BMJ and The Lancet, and each needed at least 10 citations. The claims are natural rather than invented, because they were rewritten from real citation sentences by annotators with life-science or NLP backgrounds. Annotators did not see the cited abstract while writing, which reduces copying of its wording. The annotation process had several quality controls: in-person training, expert review of the claims, a qualification quiz for verifiers, and a rule that nobody verified their own claims. Agreement between annotators was high (Cohen's κ = 0.75 for labels and 0.71 for rationale sentences), comparable to FEVER and UKP Snopes. Finally, a claim-only model reached only 44.5% label accuracy, which suggests that the manually written negations did not introduce obvious word-level shortcuts.
>
> The dataset also has some limitations. First, its labels describe the relationship between a claim and one abstract (SUPPORTS, REFUTES or NOINFO), not whether the claim is true in the real world. Even papers in top journals can be wrong, and the authors note that judging global truth would require a systematic review. Second, evidence is annotated only in abstracts, so findings that appear only in a paper's full text are missed. Third, the dataset is small (1,409 claims) and focused on biomedicine, which may limit how well models generalize to other scientific fields. Fourth, REFUTES examples were created artificially by negating claims, mostly by reversing the direction of an effect, so they may not reflect how contradictions naturally appear in the literature; every claim also has a single label, although real claims can have both supporting and refuting evidence. Lastly, the corpus is small (5,183 abstracts) and relies on the assumption that distractor abstracts contain no evidence. The paper does not say whether distractors were filtered by journal quality, and unlabeled relevant abstracts could still produce some false negatives in retrieval evaluation.

**Fact check, point by point:**

| Point | Where in the paper | Status |
| --- | --- | --- |
| Seed articles from a curated list of well-regarded journals (Cell, Nature, JAMA, BMJ, …), at least 10 citations | §3.1; full list in Appendix C.1 | Stated |
| Only **seed** articles come from that list. Co-cited and distractor abstracts can come from any journal. | §3.1 | Stated (by how the corpus is built) |
| Claims rewritten from citation sentences; writers did not see the cited abstract | §3.2 | Stated |
| Writers: 4 NLP experts, 15 life-science undergraduates, 4 life-science graduate students | §3.2 | Stated |
| In-person training, expert monitoring of claims | Appendix C.3 | Stated |
| 10-question quiz for verifiers; nobody verified their own claims | §3.3, Appendix C.3 | Stated |
| κ = 0.75 for labels (232 re-annotated pairs), 0.71 for rationales | §3.3 | Stated |
| FEVER reports 0.68 (Fleiss' κ, a different measure) and UKP Snopes 0.70 | §3.3 | Stated. The paper says "comparable", so we wrote "comparable", not "better". |
| Claim-only model: 44.5% label accuracy | Table 3 (on the SciFact dev set) | Stated |
| Negations written by an NLP expert, avoiding obvious words like "not"; most reverse the effect direction | §3.2, Appendix C.3 | Stated |
| Labels are per claim–abstract pair; global truth "requires a systematic review" | §2 | Stated |
| A claim can be both supported and refuted by different abstracts, but "this never occurs in our dataset" | §3.3 | Stated |
| Distractors are "unlikely to be a source of false negative retrievals", because the citing authors knew them and chose not to cite them | Appendix (distractor abstracts) | Stated |
| Evidence only in abstracts, so findings only in the full text are missed | — | **(our inference)**: true by design, but the paper does not list it as a limitation |
| Small and biomedical, so it may not generalize to other fields | — | **(our inference)**: the sizes are stated (§3), the conclusion is ours |
| Unlabeled relevant abstracts could still cause some false negatives | — | **(our inference)**: the paper argues the risk is low |

**What this means for our project:**
- Our system answers "does the research literature support this claim?", not "is this claim true?".
- In our BEIR version, REFUTES is called CONTRADICT and NOINFO claims have an empty `metadata` field (we call them NOT_ENOUGH_INFO).
- "A claim-only model got 44.5%" is a useful check for our RAG step: our "no retrieval" input (the LLM sees only the claim) should also score low. If it scores high, the LLM is using its own background knowledge, not the abstracts.

## 3. Dataset numbers (our check)

| What | Number |
| --- | --- |
| Abstracts | 5,183, about 200 words each (26 to 1,524), about 9 sentences |
| Abstracts that are correct for at least one claim | 667 (the rest are distractors) |
| Abstracts longer than 512 tokens (bge tokenizer, title + text) | 455 (8.8%). Neural models read at most 512 tokens, so the end of these is cut off. |
| Claims | 1,109 = 809 BEIR train + 300 BEIR test |
| Our split | train 709, dev 100 (stratified, seed 42), test 300 |
| Claim length | about 12 words (3 to 39) |
| Correct abstracts per test claim | 1 for 277 claims, 2 for 14, 3 for 4, 4 for 3, 5 for 2. So P@10 is at most about 0.1. |
| Test labels | 124 SUPPORT, 64 CONTRADICT, 112 NOT ENOUGH INFO |
| Test pairs with evidence sentences | 209 of 339 |
| Word overlap, claim vs. its correct abstract (no stopwords, stemmed) | 58% on average. 48 of 339 test pairs share less than 30%. |
| Test claims with a number | 114 |
| Test claims with a negation word | 27 |

The low word overlap is the main reason to expect neural methods to beat BM25: they can match meaning, not only the same words.

## 4. Data problem: train and test claims share abstracts (our check)

SciFact makes several claims from one citation sentence, and also writes a negated copy of a claim. BEIR's split puts these "sibling" claims on both sides, so many test claims have a sibling in train or dev **with the same correct abstract**.

| What | Count |
| --- | --- |
| Test claims whose correct abstract is also correct for a train or dev claim | **196 of 300** |
| Our train claims that share a correct abstract with a test claim | 227 of 709 |
| Our dev claims that share a correct abstract with a test claim | 45 of 100 |
| Exact text copies | 2: test 870 = train 871, test 1292 = dev 1291 |

Examples (test claim → its sibling, both with the same correct abstract):
- 870 "Obesity decreases life quality." → 871, the exact same text.
- 294 "Crossover hot spots are **not** found within gene promoters …" → 293, the same claim without "not".
- 1270 "The risk of **male** prisoners harming themselves is ten times that of **female** prisoners." → 1269, with male and female swapped.

**What it means:**
- **Zero-shot methods (our main plan): no problem.** BM25, bge, MedCPT, SPLADE and the pre-trained reranker never learn from train claims, and tuning a few settings on dev cannot memorize abstracts. Every published BEIR SciFact result has the same overlap, so our numbers stay comparable.
- **Fine-tuning (optional RQ6): a big leak.** A reranker trained on all train claims learns that 196 of the test claims' correct abstracts are "relevant" before it is tested, so its test score would look too good. If we fine-tune, train only on the train claims whose correct abstracts are **not** in the test qrels (about 482 of 709), and say so in the report.

**Decision:** keep `data.py` and the dev fingerprint (`e7136399`) as they are. Removing only the 2 exact copies would not fix the real issue, which is the 196 shared abstracts. Explain this in the report.

## 5. Example claims for the slides and report

| Use it for | Claim (id) | Correct abstract and evidence |
| --- | --- | --- |
| Input/output example, SUPPORT | "Hypoglycemia increases the risk of dementia." (539) | *Hypoglycemic episodes and risk of dementia in older patients with type 2 diabetes mellitus.* Sentence 11: "a history of severe hypoglycemic episodes was associated with a greater risk of dementia." |
| SUPPORT with numbers | "1/2000 in UK have abnormal PrP positivity." (5) | Sentence 4: "16 [of 32,441 samples] were positive for abnormal PrP … 493 per million." |
| CONTRADICT, same words but opposite meaning | "ALDH1 expression is associated with better breast cancer outcomes." (51) | Sentence 4: "expression of ALDH1 … correlated with poor prognosis." Easy to find, hard to judge. |
| NOT ENOUGH INFO, almost no shared words | "0-dimensional biomaterials show inductive properties." (1) | *New opportunities: the use of nanotechnologies to manipulate and track stem cells.* Hard for BM25. |
| Two abstracts, both CONTRADICT | "Activation of PPM1D enhances p53 function." (69) | Abstracts 5956380 and 4414547 |

## 6. Methods notes

- **First stage** searches all 5,183 abstracts and returns the top 100 per claim (TF-IDF, BM25, RM3, LSI, bge, MedCPT, SPLADE). **Second stage** only re-orders those 100 (fusion, reranker).
- **Fusion.** The lecture's "Reciprocal Ranking" (slide 57) is RRF with k = 0. Standard RRF uses 1/(60 + rank) ([Cormack et al., 2009](https://dl.acm.org/doi/10.1145/1571941.1572114)). Score fusion (CombSUM, CombMNZ) needs score normalization, because BM25 scores are about 10 to 30 but cosine scores are 0 to 1.
- **MedCPT** ([model card](https://huggingface.co/ncbi/MedCPT-Article-Encoder), [paper](https://arxiv.org/abs/2307.00589), [code](https://github.com/ncbi/medcpt)):
  - Two encoders, both started from PubMedBERT: the Query Encoder for claims, the Article Encoder for title + abstract. Output: a 768-number vector from the [CLS] token.
  - Trained on 255 million query–article pairs from PubMed search logs (2020–2022), with no labelled datasets. The paper tests it on SciFact zero-shot (no SciFact data in training).
  - The released model is slightly different from the version in the paper.
  - **Our setup** (`src/neural/medcpt.py`): the abstract goes in as a [title, abstract] pair, as in the model card, not as one string. Scores are the raw dot product with FAISS `IndexFlatIP`, no normalization, as in the paper. Retriever only, without MedCPT's own re-ranker.
  - **Dev result (2026-12-08, 100 claims, not final):** NDCG@10 0.699, between bge (0.743, p = 0.035) and `ref_bm25` (0.646, p = 0.021). Recall@100 0.98, the highest of all methods so far (bge 0.96, BM25 0.92).
  - **bge beating MedCPT is expected, not a bug.** On test, the paper gives MedCPT's retriever 0.724 (Table 1), and Pyserini gives bge-base 0.741. A broken setup would score near 0, like untrained PubMedBERT (0.010 in the paper).
  - **Possible reason (our guess, not tested):** MedCPT learned from PubMed searches, which are short keywords ("diabetes treatment"). SciFact claims are full sentences ("Bcp1 is a chaperone for Rpl23.").
  - **For the report:** a biomedical model is not automatically better on biomedical claims. MedCPT ranks the top 10 worse than bge but finds more correct abstracts in the top 100, so it may be a good input for fusion or the reranker. Example: claim 173 ("Bcp1 is a chaperone for Rpl23.") has its correct abstract at rank 67 in MedCPT, and outside the top 100 in bge and BM25.
- **SPLADE-v3** ([model card](https://huggingface.co/naver/splade-v3), Lassance et al., 2024, "SPLADE-v3: New baselines for SPLADE"):
  - One model for claims and abstracts. It gives a weight to each of BERT's 30,522 vocabulary words: the largest log(1 + ReLU(score)) over all tokens. Most weights are 0. The score is the dot product of the weights.
  - The model is gated (accept its terms on Hugging Face, then `hf auth login`). License CC BY-NC-SA 4.0: non-commercial use only.
  - **Our setup** (`src/neural/splade.py`): abstracts as `doc_text` (title + text), max 512 tokens, claims with no prefix, exact dot products with a scipy sparse matrix. Our weights are exactly the same as the official `sentence-transformers` SPLADE encoder (checked on 5 claims). Pyserini rounds the weights to integers, so its scores differ a little.
  - **Index size:** 286 non-zero words per abstract on average (min 99, max 495), 11.3 MB for all abstracts. Claims: 130 non-zero words on average.
  - **Expansion example:** for claim 79, "Active caspase-11 protein promotes pyroptosis.", SPLADE adds words that are not in the claim: "promote", "promoted", "induce", "enzyme". This is how it can match an abstract that uses different words.
  - **Dev result (2026-12-08, 100 claims, not final):** NDCG@10 0.682, above `ref_bm25` (0.646) but not significant (p = 0.12), below bge (0.743, p = 0.014), about equal to MedCPT (0.699, p = 0.51). Recall@100 0.91, about the same as BM25 (0.92) and lower than MedCPT (0.98, p = 0.02).
  - **This order is expected.** On test, Pyserini gives SPLADE-v3 0.714 NDCG@10 and 0.936 Recall@100: between BM25 (0.679) and bge (0.741).
  - **Possible reason it gains little over BM25 (our guess, not tested):** SPLADE uses BERT's general vocabulary, so biomedical names are cut into pieces. "chaperone" becomes "cha", "##per", "##one", and "Bcp1" becomes "bc", "##p", "##1". Pieces like these match many unrelated abstracts.
- **Fine-tuning (optional).** Fine-tune the cross-encoder reranker, not bge, because bge would need the whole corpus re-embedded after each run. Hard negatives come from `runs/train/ref_bm25.trec`. Expect a small gain at most, because there are only about 700 training claims. Train only on train claims whose correct abstracts are not in the test qrels (about 482), or the test score will be too high (section 4).

## 7. Evaluation notes

- **Published numbers on the test set (NDCG@10):** BM25 flat 0.679, BM25 multifield 0.665, bge-base-en-v1.5 0.741, SPLADE-v3 0.714 ([Pyserini BEIR results](https://castorini.github.io/pyserini/2cr/beir.html)). If our BM25 is in 0.665 to 0.679, our setup matches published work.
- **Dev set:** used many times, to test code, choose settings (LSI's k, RM3, RRF's k, fusion weights, optional BM25 k1 and b) and test the RAG prompt. Dev scores are a little too positive, so we never report them as final results.
- **Test set:** used once at the end and only read: final runs, all metrics, t-tests, RAG with 4 inputs, error analysis by claim group.
- **Same metrics for every method.** Exceptions: index size exists only for first-stage methods, and a second-stage method's query time includes its first stage.
- **BM25 tuning is optional.** Pyserini's defaults (k1 = 0.9, b = 0.4) already match published scores. The lecture shows the Okapi formula (slide 12) but not how to choose k1 and b.
- **Not in the lecture, so explain in 1–2 sentences in the report:** NDCG, MRR, the paired t-test, tuning on a dev set.

## 8. Limitations to write in the report

1. The data shows what papers say, not what is true (section 2).
2. One dataset, biomedical only, and small: 300 test claims.
3. Evidence is only in abstracts, not full papers (section 2).
4. CONTRADICT claims were written by hand as negations, so they may not look like real contradictions in the literature (section 2).
5. 112 of 300 test claims have no evidence, so NOT ENOUGH INFO is a large class.
6. 196 of 300 test claims share their correct abstract with a train or dev claim (section 4). This does not affect zero-shot methods, but it would inflate a fine-tuned model.
7. Neural models cut abstracts longer than 512 tokens (455 abstracts, 8.8%).
8. Dev has only 100 claims, so small dev differences can be luck.
9. Some relevant abstracts may be unlabeled, so a method can be punished for a correct result (false negatives). The paper argues this risk is low (section 2).

## 9. EDA figures for the defense

All numbers come from [notebooks/02_eda.ipynb](../notebooks/02_eda.ipynb). The figures are in `report/figures/eda/`.

| # | Figure | What to say |
| --- | --- | --- |
| 1 | [Label mix by split](../report/figures/eda/fig1_labels_by_split.png) | Our dev split is fair: train, dev and test all have 41% SUPPORT, 21% CONTRADICT and 37-38% NOT ENOUGH INFO. |
| 2 | [Abstract and claim lengths](../report/figures/eda/fig2_lengths.png) | Short queries (12 words) against long documents (200 words) is the core difficulty. 9% of abstracts are cut at 512 tokens by the neural models. |
| 3 | [Correct abstracts per claim](../report/figures/eda/fig3_correct_per_claim.png) | 277 of 300 test claims have one correct abstract, so P@10 is at most 0.113. That is why NDCG@10 is our main metric. |
| 4 | [Word overlap](../report/figures/eda/fig4_word_overlap.png) | On average 42% of a claim's words are missing from its correct abstract. This motivates neural methods, which match meaning instead of words. |
| 5 | [Overlap vs. NDCG@10](../report/figures/eda/fig5_overlap_vs_ndcg.png) | Neural methods almost double BM25 on the quarter of claims with the lowest overlap (bge 0.43 vs BM25 0.24, p < 0.001), but BM25 is best on the highest-overlap quarter (0.96 vs bge 0.91, p = 0.02). The methods complement each other, which motivates fusion (RRF). |

Extra, for questions: [where the evidence sits](../report/figures/eda/extra_evidence_position.png) (rarely the first sentence, peak at sentences 3 to 5; useful for RAG) and [Zipf's law](../report/figures/eda/extra_zipf.png) (from the lecture).

## 10. Report outline

Order of the sections (agreed on Dec 15, 2026):

The LaTeX skeleton, with a TODO box and an owner for each part, is in [report/final_report/](../report/final_report/README.md).

1. Introduction
2. Related Work
3. Dataset and EDA
4. Lexical methods
5. Neural methods
6. Fusion (RRF)
7. Reranking
8. RAG
9. Results
10. Discussion
11. Demo
12. Conclusion
