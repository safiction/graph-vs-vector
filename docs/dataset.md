# Dataset, selection and provenance

## Source and credit

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/tree/d36685e273713975ee20299bbf1ab64165575b3c), snapshot `d36685e273713975ee20299bbf1ab64165575b3c`, downloaded 3 November 2026. Original benchmark: [Sun et al., 2026](https://doi.org/10.48550/arXiv.2605.05253). The corpus is synthetic; upstream warns against training on benchmark content.

The upstream repository's MIT notice is retained in [UPSTREAM_LICENSE](<UPSTREAM_LICENSE>). Its README labels this a code license; separately downloaded release/Hub data terms must be checked before redistributing bulk data. This does not assign a license to our own code. This checkout does not distribute the corpus, raw reference/candidate text or private blinded-review key; the main-result evidence is a compact numeric score export.

## Frozen comparison corpus

The final input contains **15,000 source documents from nine families and 45,142 chunks**. Selection uses source-proportional largest-remainder quotas, seed 42, and mandatory inclusion of all **423 unique gold document IDs** across the 212 selected project questions. Confluence's required 167 documents exceed its proportional quota by 15, transferred from Slack. No answer scores influenced selection.

**This is a question-conditioned corpus, not blind sampling.** Gold document IDs were used for source inclusion, while gold answer text/facts stayed outside index/query/generator inputs. Results do not establish blind full-corpus performance; the meaning of corpus-wide questions can also change on a subset.

[Corpus receipt and hashes](<../reports/graph/portable_15000_bundle.json>) · [Selected document IDs](<../reports/graph/portable_15000_document_ids.txt>) · [Frozen corpus identity](<../manifests/baseline_corpus_15000.json>) · [Package verification](<PORTABLE_CORPUS_15000.md>)

Chunks use the pinned BGE tokenizer, maximum 512 tokens including special tokens, no overlap. All systems consume the same IDs/text; the answer tokenizer separately measures the final packed-context budget. [Chunking details](<data_preparation.md>).

## Questions and evaluation scope

The [original selection manifest](<../manifests/questions.json>) contains two 100-question evaluation folds and 12 disjoint development questions. The **completed final comparison evaluates a frozen balanced subset of 40 questions**, ten per project type, selected before inference. The [40-question selection](<../manifests/baseline_evaluation.json>) preserves exact original IDs, fields and hashes. The remaining evaluation questions were not run, and are not counted as additional evidence.

| Project type | Original categories |
| --- | --- |
| Single-fact | basic |
| Multi-hop | intra_document_reasoning, project_related |
| Corpus-global | completeness, high_level, conflicting_info |
| Fuzzy | semantic, constrained |

The names are project strata: an intra-document question need not require cross-document reasoning, and a conflicting-info question need not require corpus-wide synthesis. Development has four questions each of single-fact, multi-hop and fuzzy, but no corpus-global examples. No router was fitted or evaluated. The 24 baseline development answers / 68 facts form the human judge-calibration reference, not extra evaluation answers.

## Coverage exceptions and data audit

Coverage is the fraction of gold source document IDs represented in the **actual supplied context**, not retrieved candidates. Two questions per system have N/A coverage: one has no gold document list; `qst_0413` has an ambiguous duplicate source ID. They remain in fact-correctness evaluation. The [exception manifest](<../manifests/coverage_exclusions.json>) preserves the decision.

The original audit counted 511,958 indexed source documents, four additional JSON files with conflicting reused IDs, and 1,300 exact-title/content duplicate groups (2,612 records). No deduplication was applied to the final chunks. The final subset resolves source identity through its exported manifest; an ID match alone does not establish semantic truth. The original [audit summary](<../manifests/dataset_audit_summary.json>) remains for traceability.
