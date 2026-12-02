# Evaluation v2 — execution recorded, exploratory judgments

2026-12-01 · integration/evaluation-v2 · original baseline31c809909584d87b09b3840dcd30edefa4d95fa5.

See the [results index](<README.md>), [four-page report](<REPORT.pdf>), [locked protocol](<../../docs/v2_execution_protocol.md>) and [append-only experiment](<../../experiments/001-evaluation-v2.md>).

- Actual local RTX5080: smoke16, main800, ablations360, fresh timing480; zero technical generator failures. Four separate warmups make1660nonempty calls. All caps retained:0/54/31/51.
- All13548primary slots annotated; follow-up46fact decisions targeted13ambiguities,4resolved0 and9remain unknown (5answer/4context). `analysis.complete=false` intentionally distinguishes unresolved meaning from missing execution.
- Independent secondary GPT sessions:2220decisions, zero missing; same-family consistency, never human truth. All new labels exploratory_llm; no human validation gate passed.
- Source review: two independent axes atb3bcb1e, all26newsource files covered. Latest full scientific suite192discovered:182passed/10PDFdependency skips; isolatedPDFsuite10passed. Four-page rendering is regression-tested alongside six-page compatibility. Originalv1 threeCSV replay MATCH,160answers/1296facts.
- CPU analysis and all4table files reproduced under Python3.12 `-S`, including fresh private-audit archive import. Three local private bundles have explicit trusted whitelists; the execution reference is thin, not standalone inference or an external-host replication.
- The [defense script](<TALK.md>) provides calculated eight-minute pacing; actual oral rehearsal was not performed. The user explicitly [waived that requirement before publication](<../../docs/v2_execution_protocol.md#rehearsal-waiver>).

User authorized code/aggregate publication after checks, not raw text. Corpus, references, answers, raw annotation records, coordinator maps and credentials stay local; upstream rights remain unknown. Transport/remote commit identity is verified separately at push time, not inferred from this execution status.
