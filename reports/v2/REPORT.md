# GraphRAG vs Vector RAG: exploratory v2

Karina Shaikhutdinova · Artem Mikhailin · Safina Mukhamedshina · 1 December 2026

A new local RTX 5080 experiment compares BM25, pinned BGE vector retrieval, graph-local source chunks and graph-global community claims. The shared EnterpriseRAG-Bench subset contains 15,000 documents/45,142 chunks. There are 200 fixed questions, 50/type; the original40 were previously inspected. Gold-document-conditioned corpus selection limits generalization. References and labels were never generator inputs. This custom graph implementation is not the official Microsoft GraphRAG package.

All systems use Qwen2.5-3B-Instruct/Q4_K_M, Ollama 0.18.0, the same prompt, greedy settings, seed42 and evidence/input/completion caps 2,560/4,096/384 tokens. Main k=10, graph-local depth=1; full GPU residency and model identity were checked. Actual whole-item packed evidence, not every retrieved candidate, determines coverage. Equal caps do not imply equal information content.

Correctness is the macro mean of per-answer satisfied-fact fractions; fully correct requires every fact. Document coverage measures supplied gold document IDs; fact coverage measures support in the supplied context. Entries are percentages, estimate [95% CI], with scored-question n.

| System | Correctness | Fully correct | Document coverage | Fact coverage |
|---|---|---|---|---|
| BM25 | 44.6 [39.7,49.7] n199 | 17.1 [12.1,22.1] n199 | 79.2 [74.3,84.0] n189 | 56.4 [51.1,61.7] n200 |
| Vector | 37.7 [32.7,42.8] n199 | 14.6 [10.1,19.6] n199 | 66.6 [60.8,72.4] n189 | 41.7 [36.6,47.0] n198 |
| Graph-local | 26.8 [22.4,31.4] n200 | 6.5 [3.5,10.0] n200 | 47.9 [41.8,54.2] n189 | 26.9 [22.0,31.8] n199 |
| Graph-global | 21.6 [17.7,25.7] n200 | 4.5 [2.0,7.5] n200 | 66.1 [60.1,72.0] n189 | 11.4 [8.5,14.7] n199 |

BM25 has the highest observed aggregate correctness, but no universal winner is established. Graph-global's 66.1% document coverage versus11.4% fact support illustrates why provenance is not sufficient evidence: a source-linked summary can omit the required fact.

Execution produced 800 main, 360 ablation, 480 fresh timing and 16 smoke attempts, plus four warm-ups: 1,660 calls, zero technical failures. Caps were reached 54/31/51/0 times respectively; capped answers remain scored as saved. All new judgments are GPT-6.1-sol exploratory_llm, not human-validated. Nine semantic unknowns remain, with no missing label slots; analysis.complete=false deliberately.

<!-- pagebreak -->

# Paired statistics and population splits

CIs use 10,000 question-level, type-stratified percentile bootstrap resamples, seed42. Paired comparisons sample identical available question IDs for both systems; facts are not independent observations. Complete main strata contain 50 IDs/type; original40 contain 10/type. An answer with any unresolved fact has no complete answer score. Available subsets and expected denominators remain explicit; unknowns are never zeros. Intervals quantify question-sampling variation conditional on saved judgments, not judge reliability or generation-seed variability.

| Correctness (%) | Single-fact | Multi-hop | Corpus-global | Fuzzy |
|---|---|---|---|---|
| BM25 | 55.9 | 34.3 | 42.2 | 46.0 |
| Vector | 37.6 | 31.9 | 42.2 | 39.1 |
| Graph-local | 22.3 | 29.1 | 29.3 | 26.7 |
| Graph-global | 15.3 | 15.6 | 28.9 | 26.7 |

Type cells have n50 except BM25/vector multi-hop, n49 each. Corpus-global BM25 versus vector is essentially tied; its paired difference interval includes zero. Aggregate advantage does not imply superiority on every type.

| System | Original40: estimate [CI], n | Additional160: estimate [CI], n |
|---|---|---|
| BM25 | 52.9 [42.1,63.7],40 | 42.6 [37.0,48.1],159 |
| Vector | 39.3 [28.1,50.6],39 | 37.4 [31.9,42.9],160 |
| Graph-local | 34.6 [24.6,45.4],40 | 24.9 [20.1,29.9],160 |
| Graph-global | 23.4 [16.3,30.7],40 | 21.2 [16.8,25.8],160 |

Original40 were known during development; all200 must not be described as an untouched test. Old v1 predictions are preserved but never pooled into this new matched-hardware run. The additional160 reveal weaker or less certain effects than the original subset in several comparisons, making the split essential rather than cosmetic.

BM25 minus vector is +7.4 percentage points [2.4,12.5], n198 overall, but +5.6 [−0.2,11.5], n159 on additional160: inconclusive at95%. Vector minus graph-local is +10.9 [5.5,16.3], n199 overall, and +12.4 [6.4,18.5], n160 on additional questions. Different available paired IDs explain why these deltas need not equal subtraction of headline means.

Document coverage applies to189 main IDs: ten lack gold document sets and one has an ambiguous duplicate gold ID. These questions remain eligible for correctness and context-fact support. No document-presence score can replace fact entailment; neither a small sampling CI nor technical success supplies missing semantic certainty. This benchmark therefore supports conditional comparisons, not a general claim about all retrievers, languages or enterprise corpora.

<!-- pagebreak -->

# Ablations and measured query costs

Nine fixed variants produce360 new answers on original40: k3/k5 for every system, plus graph-local depth2 at k10. Each changes one knob; baseline is its matching subset of the NEW main run, not v1. Prompt/generator/budgets remain fixed. This is post-hoc analysis of previously inspected questions, not independent confirmation.

| Variant | Correctness delta (pp) | 95% paired CI | Paired n |
|---|---|---|---|
| BM25 k3 | −5.1 | [−11.1,+0.4] | 40 |
| Vector k3 | −1.7 | [−9.4,+4.7] | 39 |
| Graph-local k3 | −1.8 | [−5.0,+0.9] | 40 |
| Graph-global k3 | −6.8 | [−11.2,−3.0] | 40 |
| BM25 k5 | −4.1 | [−9.6,+1.2] | 40 |
| Vector k5 | −0.6 | [−4.7,+3.3] | 39 |
| Graph-local k5 | −0.4 | [−2.5,+1.2] | 39 |
| Graph-global k5 | −1.8 | [−6.1,+2.4] | 40 |
| Graph-local depth2 | −1.1 | [−3.4,+0.7] | 39 |

Deltas are variant minus main k10/depth1. Lower k never improves observed mean correctness; only graph-global k3's displayed interval excludes zero. Other intervals do not prove equivalence. Multiple post-hoc comparisons, small strata and the fixed evidence cap limit interpretation. More graph expansion does not guarantee more useful packed evidence. Ablation fact coverage is explicitly N/A: no full ablation-context scoring task was performed. Separate answer judgments and new variant spot-checks do not close that gap.

Timing uses three NEW warm serial repeats on original40,120 records/system; main timings are not reused. Repeated answers are not independent quality observations. Table units are seconds; p95 is descriptive, not a question-level CI.

| System | Retrieval | Generation | Total mean | Total p95 |
|---|---|---|---|---|
| BM25 | 0.096 | 0.928 | 1.048 | 1.879 |
| Vector | 0.025 | 0.944 | 0.995 | 1.818 |
| Graph-local | 0.547 | 0.882 | 1.456 | 2.310 |
| Graph-global | 0.207 | 0.828 | 1.051 | 1.941 |

Packing contributes 0.023/0.026/0.027/0.016 seconds respectively. Vector retrieval includes 0.0206 seconds/query of amortized batch encoding, not fresh interactive latency. Fixed system order/server prompt caching remain limitations; no universal architecture speedup follows. Phase wall time totals 32.5 minutes, including setup/host work, not integrated GPU-active hours or judge time. Missing historical baseline binaries were rebuilt: BM25 1.691s; BGE embeddings 87.067s, with new hashes. Graph reuse/loading is not rebuilding; its full historical build cost is unavailable, not zero.

<!-- pagebreak -->

# Graph, annotation validity and reproducibility

The reused graph has 136,470 nodes, 43,147 relations, 102,615 weak components and 102,679 communities. Its 93,339 singleton communities are 90.9% of COMMUNITIES, not nodes. Summaries: 9,328 synthesized, 93,339 singleton-extractive, 12 fallback. Accepted relation occurrences 43,765 and rejected proposals 190,427 describe retained extraction checkpoints, not every historical attempt. Repeated proposals merge under normalized edge keys; occurrences and edges are different units.

Packed main graph-global evidence contains 2,431 claims: 1,574 singleton-extractive, 852 synthesized, five fallback. Graph-local links entities on 200/200 questions, with 998 exact-alias and one overlap seed; nonempty linking does not establish correct resolution. A deterministic GPT audit of 50 relations found 32 supported/16 unsupported/2 ambiguous; 50 summary claims yielded 43/1/6, mixing 41 extractive/nine synthesized. This is model-only precision auditing, not human truth, synthesis-only precision or recall. Sparse structure and limited alias linking constrain the negative result.

All 8,232 answer-fact and 5,316 main-context-fact slots are annotated. Separate anonymous answer/context tasks hide method labels and other decisions. Positive context support requires exact quotes/Unicode offsets; prohibition absence is not evidence. Every label binds the complete question/reference/facts/candidate-or-context payload. Thirteen ambiguities triggered 46 follow-up fact decisions: four targets resolved to zero; nine remain unknown, five answer/four context. Original labels are immutable; no majority overwrite.

Two fresh same-family GPT streams check 48 answers/48 contexts each: 12 fixed questions, three/type, 384 facts/task/stream. Comparisons use ORIGINAL primary labels, not follow-up decisions. Cells show κ (binary fact pairs; excluded unknown pairs).

| Comparison | Answer κ (n; excluded) | Context κ (n; excluded) |
|---|---|---|
| Primary/A | 0.940 (382;2) | 0.994 (383;1) |
| Primary/B | 0.964 (381;3) | 0.983 (383;1) |
| A/B | 0.964 (381;3) | 0.988 (382;2) |

Lowest main type-specific κ is multi-hop answer Primary/A: 0.780, n82. Ablation spots cover 72 answers/eight distinct questions: κ0.982, n684, no excluded pairs; eight variant/type κ values are undefined under constant identical marginals. Fact counts are descriptive, not independent-question counts. No human calibration/fallback gate passes regardless of agreement; same-family errors may correlate.

The 68-fact development reference has seven GPT-only revisions. Cached Gemma κ changes 0.763→0.910, n68/no exclusions; Qwen 0.555→0.486, n67/one unknown excluded. This is changed-reference agreement, not new human calibration; corpus-global was absent. Stored decisions total 15,982; conservative exposure≤16,350/20,000. Stored bounded response batches 566+≤7 unsubmitted remain below 800; 100 graph items are separate. Hidden revisions/tokens/money are unobservable, not measured zeros. Text may reveal method; shared files are not an access-control sandbox.

Final analysis SHA256 prefix18241bfc428ecb62 replays CPU-only with site packages disabled; aggregate CSVs match. Inference is separate, executed locally, not externally replicated. Raw text/references/answers/maps remain private because rights are unknown. One Qwen3B/Q4 seed and gold-conditioned corpus cannot establish a universal winner.
