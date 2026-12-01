# Final paired comparison — frozen 40-question study

## Scope and qualification

This final report covers the frozen 40-question evaluation set (160 successful answer attempts; 1,296 atomic facts). Correctness is the mean fraction of facts labelled satisfied by the team-selected Gemma 12B judge. It is **automated, not human-adjudicated**, correctness. Corpus-global has no human calibration reference and Gemma's multi-hop calibration kappa was 0.594, below the configured 0.6 threshold; conclusions for those types are exploratory.

The work and inference runs are complete. The team accepts these frozen results as-is despite multi-hop κ = 0.594 < 0.6 and missing corpus-global calibration; this is an explicit limitation, not a passed reliability gate. The planned 200-question run, learned router and parameter ablations were not performed.

Hardware was mixed: NVIDIA T4 and RTX 5080 were used during the project (team confirmation). The paired graph inference receipt identifies RTX 5080; the baseline indexing receipt identifies RTX 4060 Laptop. The saved evidence does not map successful T4 work to a particular paired result. Query times are observational across unmatched hardware/software and warm states, not architectural speedups.

All 160 attempts succeeded. Output-capped answers remain successful and are graded as saved: BM25 5, vector 3, graph-local 4, graph-global 2.

## Overall results

| System | Fact correctness (95% bootstrap CI) | Fully correct answers | Mean supporting-doc coverage | Context tokens | Query seconds | Cap hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.517 [0.408, 0.629] | 0.200 | 0.829 | 2296.2 | 2.908 | 5 |
| vector | 0.414 [0.304, 0.528] | 0.125 | 0.708 | 2346.0 | 2.603 | 3 |
| graph-local | 0.364 [0.259, 0.474] | 0.100 | 0.552 | 2383.7 | 2.051 | 4 |
| graph-global | 0.220 [0.135, 0.313] | 0.050 | 0.742 | 1807.1 | 1.607 | 2 |

## By question type

| Type | BM25 | Vector | Graph-local | Graph-global |
| --- | ---: | ---: | ---: | ---: |
| single-fact | 0.642 | 0.392 | 0.267 | 0.067 |
| multi-hop | 0.398 | 0.353 | 0.320 | 0.031 |
| corpus-global | 0.384 | 0.415 | 0.439 | 0.388 |
| fuzzy | 0.646 | 0.497 | 0.430 | 0.395 |

## Conclusions

- bm25 has the highest observed overall automated fact correctness (0.517).
- The strongest graph retriever is graph-local (0.364); the strongest baseline is bm25 (0.517). The paired difference (graph-local minus bm25) is -0.153 with a 95% bootstrap CI [-0.256, -0.061].
- BM25 is ahead of vector, graph-local, and graph-global overall in this sample: each paired 95% interval for the corresponding difference excludes zero. Graph-local versus vector remains inconclusive because its paired interval spans zero.
- Graph-local has the highest observed graph correctness on corpus-global questions, but its paired intervals versus both baselines span zero and corpus-global has no human calibration reference. This is a hypothesis for future work, not a routing rule.
- Keep coverage, correctness, context size, and query time separate; higher document coverage does not by itself establish answer correctness.
- No learned routing policy was evaluated: the development set lacks corpus-global examples, and the evaluation set was not used to tune routing.

## Files

- `per_question.csv`: all 160 answer-level correctness and measurement records.
- `summary_by_system_and_type.csv`: aggregate correctness, coverage, runtime, context, and output-cap metrics.
- `paired_differences.csv`: question-paired correctness differences and 95% bootstrap intervals for all system pairs.
