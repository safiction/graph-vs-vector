# Evaluation v2 — exploratory local RTX 5080 run

[Four-page report (PDF)](<REPORT.pdf>) · [Report source](<REPORT.md>) · [Russian eight-minute defense script](<TALK.md>) · [Reproduction guide](<../../docs/v2_reproduction.md>)

## Results and scope

Mean satisfied-fact fraction per question, from GPT-labelled answers: **BM25 44.6%, vector 37.7%, graph-local 26.8%, graph-global 21.6%**. Exact denominators and question-level paired bootstrap intervals are in the report and tables. Available paired subsets differ; subtracting the headline means is not the paired estimate.

All 800 main, 360 ablation and 480 fresh timing attempts succeeded; 16 smoke attempts and four warmups are separate. All 13,548 primary fact-task slots have explicit judgments. Thirteen ambiguities received follow-up; **nine remain unresolved** (five answer, four context). Thus `analysis.complete=false` is intentional. Unknowns are not zeros, and all capped answers are retained.

**All new judgments are `exploratory_llm`; human validation did not pass or occur.** Independent sessions of the same GPT family measure consistency, not independent truth. The original40 were previously inspected, the corpus was gold-document-conditioned, and additional160 results are reported separately. No architecture-universal winner is claimed. The defense script has calculated timing; an actual oral rehearsal was not performed.

## Machine-readable aggregate evidence

- [Metrics and explicit denominators](<tables/metrics.csv>).
- [Paired differences and 95% intervals](<tables/paired.csv>).
- [Fresh warm-query timing](<tables/timing.csv>).
- [Table hashes and analysis fingerprint](<tables/tables_manifest.json>).
- [Measured GPU execution receipt](<execution_receipt.json>).
- [Annotation consistency and decision-budget audit](<annotation_audit.json>).
- [Local private-bundle hashes and verified replay scope](<bundle_receipt.json>).
- [Append-only experiment log, including its explicit transcription correction](<../../experiments/001-evaluation-v2.md>).

## Reproduction and release boundary

Saved-result analysis requires no GPU, weights or installed Python packages: the local private audit includes exact inputs, tracked replay source and final labels. Analysis and all four table files were reproduced with Python 3.12 `-S`; the guide distinguishes CPU replay from inference. The execution reference package is **thin**, not self-contained inference. All three archive roundtrips are local; no external-machine inference replication is claimed.

Only source and self-authored aggregate results are eligible for the authorized Git push. Corpus text, references, generated answers, raw annotations and coordinator maps remain local because upstream text rights are unresolved. Hash identity is not factual, licensing or hardware authenticity proof. Existing v1 outputs are preserved and are not pooled into v2.
