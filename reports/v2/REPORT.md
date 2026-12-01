# GraphRAG vs Vector RAG: exploratory v2

Karina Shaikhutdinova · Artem Mikhailin · Safina Mukhamedshina · 1 December 2026

We compare lexical, dense and graph retrieval while holding the answer generator, corpus, prompt and budgets fixed. A new local RTX 5080 run produced 800 main answers, 360 ablation answers and 480 separate timing records. This is an executed comparison, not the earlier 40-question result relabelled as a larger experiment. Winning with GraphRAG was never an acceptance criterion.

The primary outcome is the macro mean of each answer's satisfied-gold-fact fraction. Table entries are percentages: estimate [95% CI], followed by the number of scored questions. Fully correct means every gold fact is satisfied. Document coverage counts supplied gold document IDs; fact coverage requires the supplied context to support the gold facts. Neither metric substitutes for the other.

| System | Correctness | Fully correct | Document coverage | Fact coverage |
|---|---|---|---|---|
| BM25 | 44.6 [39.7,49.7] n199 | 17.1 [12.1,22.1] n199 | 79.2 [74.3,84.0] n189 | 56.4 [51.1,61.7] n200 |
| Vector | 37.7 [32.7,42.8] n199 | 14.6 [10.1,19.6] n199 | 66.6 [60.8,72.4] n189 | 41.7 [36.6,47.0] n198 |
| Graph-local | 26.8 [22.4,31.4] n200 | 6.5 [3.5,10.0] n200 | 47.9 [41.8,54.2] n189 | 26.9 [22.0,31.8] n199 |
| Graph-global | 21.6 [17.7,25.7] n200 | 4.5 [2.0,7.5] n200 | 66.1 [60.1,72.0] n189 | 11.4 [8.5,14.7] n199 |

BM25 has the highest observed aggregate correctness here. However, graph-global's 66.1% document coverage alongside 11.4% fact support demonstrates the central caution: source provenance is not sufficient evidence. A cited document can be relevant while its packed summary omits the fact needed to answer.

All new judgments are GPT-6.1-sol labels with source exploratory_llm. No human validation or automated-judge human gate passed. Nine genuinely ambiguous fact decisions remain after follow-up; no label slots are missing. Consequently analysis.complete=false deliberately, and the table describes available scored subsets, not a universally established ranking or human-adjudicated accuracy.

<!-- pagebreak -->

# Design, execution and measurement

The frozen EnterpriseRAG-Bench subset contains 15,000 documents and 45,142 shared chunks. The main population is 200 fixed questions, 50 each of single-fact, multi-hop, corpus-global and fuzzy types. The original 40 IDs, ten per type, were already inspected during development; the additional 160 are reported separately. All 200 must not be described as an untouched test set. Corpus selection itself was gold-document-conditioned, limiting generalization even though answer facts and labels were not generator inputs.

BM25 retrieves lexical chunks. Vector uses pinned BAAI/bge-base-en-v1.5 embeddings. Graph-local links aliases, expands a depth-one neighborhood and ranks source chunks. Graph-global ranks community summaries and supplies source-linked claims. This custom implementation is not the official Microsoft GraphRAG package. Main retrieval uses k=10; this is a candidate/communities setting, not a guarantee of ten supplied chunks.

Every system uses Qwen2.5-3B-Instruct/Q4_K_M through Ollama 0.18.0, the same frozen prompt, greedy settings and seed42. Evidence/input/completion caps are 2,560/4,096/384 tokens. The exact model digest and full GPU residency were checked. Execution was local on one NVIDIA GeForce RTX 5080, not an external-host replication. The generator received questions and evidence, never references, fact labels or private reviewer maps.

| System | Mean evidence tokens | Packed items | Supplied documents |
|---|---|---|---|
| BM25 | 2,309 | 4.55 | 3.59 |
| Vector | 2,355 | 4.79 | 4.10 |
| Graph-local | 2,380 | 5.56 | 5.10 |
| Graph-global | 1,777 | 12.16 | 8.78 |

These are actual packed contexts, not all retrieved candidates. Whole-item packing counts citation overhead using the generator tokenizer; more supplied sources need not improve entailment. Graph-global often supplies many shorter claims while using fewer evidence tokens.

The ledger contains 1,656 saved attempts: 16 smoke, 800 main, 360 ablation and 480 timing, plus four separate warm-ups: 1,660 generator calls. There were zero technical failures. Completion-cap counts are respectively 0, 54, 31 and 51; capped answers remain scored as saved, without favorable selective regeneration. Timing repeats are not additional independent quality observations. The equal budget is a cap, not equal realized context content or information density.

<!-- pagebreak -->

# Paired uncertainty and population splits

All intervals use 10,000 question-level, type-stratified percentile bootstrap resamples, seed42. Each paired comparison samples the same available question IDs for both systems; gold facts are not treated as independent observations. Complete main strata would contain 50 IDs/type and ablations ten/type. Unresolved questions reduce the applicable paired subset; the recorded denominators disclose this. These intervals quantify question-sampling variation conditional on the saved judgments, not uncertainty about judge reliability.

| Correctness (%) | Single-fact | Multi-hop | Corpus-global | Fuzzy |
|---|---|---|---|---|
| BM25 | 55.9 | 34.3 | 42.2 | 46.0 |
| Vector | 37.6 | 31.9 | 42.2 | 39.1 |
| Graph-local | 22.3 | 29.1 | 29.3 | 26.7 |
| Graph-global | 15.3 | 15.6 | 28.9 | 26.7 |

Type cells have n=50 except BM25 and vector multi-hop, each n=49. Corpus-global BM25 versus vector is essentially tied in point estimate; their paired difference interval includes zero. A broad aggregate advantage does not mean superiority on every question type.

| System | Original40: estimate [CI], n | Additional160: estimate [CI], n |
|---|---|---|
| BM25 | 52.9 [42.1,63.7],40 | 42.6 [37.0,48.1],159 |
| Vector | 39.3 [28.1,50.6],39 | 37.4 [31.9,42.9],160 |
| Graph-local | 34.6 [24.6,45.4],40 | 24.9 [20.1,29.9],160 |
| Graph-global | 23.4 [16.3,30.7],40 | 21.2 [16.8,25.8],160 |

BM25 minus vector is +7.4 percentage points [2.4,12.5] on 198 paired questions. On additional160 alone it is +5.6 [−0.2,11.5], n159: inconclusive at the displayed 95% level. Vector minus graph-local is +10.9 [5.5,16.3], n199 overall, and +12.4 [6.4,18.5], n160 on additional questions. Paired estimates need not equal subtraction of the headline means because their available IDs differ.

Document coverage has 189 applicable main IDs: ten have no gold document set and one has an ambiguous duplicate gold ID. They remain eligible for correctness and context-fact support. Unknown judgments are not zeros; no technical success or small CI turns an unresolved fact into a binary decision.

<!-- pagebreak -->

# Controlled, post-hoc ablations on original40

Nine additional system-config cells change one retrieval knob at a time: k=3 and k=5 for all four systems, plus depth=2 at k=10 for graph-local. Each produces 40 new answers, totaling 360. Baselines are the matching original40 subset of the NEW main run, not older v1 predictions. Generator, prompt and token budgets are unchanged. This is a pre-specified new analysis of previously inspected questions, not an untouched independent confirmation.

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

Every delta is variant minus its system's k10/depth1 main baseline. Lower k does not improve observed mean correctness in any cell. Graph-global k3 shows a negative interval excluding zero; the other displayed intervals overlap zero. This does not prove those alternatives equivalent, and multiple post-hoc comparisons should not be read as independent discovery tests. With only ten original questions/type, intervals can remain wide.

Increasing graph-local depth does not rescue this graph under the fixed evidence cap. Expansion can retrieve different candidates without increasing what fits in the supplied context. The result is specific to this linker, graph, ranker and packing scheme; it is not evidence that deeper reasoning or every graph-based retriever is ineffective.

Ablation supporting-fact coverage is explicitly N/A: no full ablation-context scoring task was performed. Document coverage cannot fill this gap. New variant answers received separate exploratory answer judgments and secondary spot-checks, not copied main labels. All 31 capped ablation answers are retained. Rows with n39 disclose unresolved answer judgments or an unresolved paired baseline; dropping an entire incomplete question from the score is explicit, not silently awarding partial credit to its remaining facts.

<!-- pagebreak -->

# Query costs and graph diagnostics

Timing uses three fresh warm, serial repeats on original40: 120 records/system. No main timings are reused. Means below are measured seconds; p95 is descriptive across these records, not an independent-question confidence interval. Fixed system order and server prompt caching remain limitations.

| System | Retrieval | Generation | Total mean | Total p95 |
|---|---|---|---|---|
| BM25 | 0.096 | 0.928 | 1.048 | 1.879 |
| Vector | 0.025 | 0.944 | 0.995 | 1.818 |
| Graph-local | 0.547 | 0.882 | 1.456 | 2.310 |
| Graph-global | 0.207 | 0.828 | 1.051 | 1.941 |

Packing contributes 0.023/0.026/0.027/0.016 seconds respectively. Vector retrieval includes 0.0206 seconds/query of amortized batch query encoding; that is not a fresh interactive embedding latency. These conditional measurements are not universal architecture speedups. Phase wall times total about 32.5 minutes, including setup/host work; they are not integrated GPU-active hours or judge time.

The reused graph has 136,470 nodes, 43,147 retained relations, 102,615 weak components and 102,679 communities. Of these communities, 93,339 are singletons: 90.9% of COMMUNITIES, not nodes. Summary methods are 9,328 model-synthesized, 93,339 singleton-extractive and 12 fallback-extractive. Final extraction checkpoints contain 43,765 accepted and 190,427 rejected relation proposals. Repeated relation proposals merge under normalized edge keys; accepted occurrences and retained edges are different units. Historical rejected attempts are not fully recoverable.

Packed main graph-global evidence contains 2,431 claims: 1,574 singleton-extractive, 852 synthesized and five fallback. Graph-local linked entities on all 200 questions, with 998 exact-alias and one token-overlap seed, but nonempty linking does not demonstrate correct entity resolution. Limited alias matching, sparse neighborhoods and extraction errors constrain the negative result.

A deterministic GPT precision audit of 50 retained relations yielded 32 supported, 16 unsupported and two ambiguous; 50 summary claims yielded 43 supported, one unsupported and six ambiguous. The latter sample mixes 41 extractive and nine synthesized claims. This is not human validation, synthesis-only precision or recall. Exact source quotes alone do not establish semantic entailment.

Missing historical baseline binaries were rebuilt: BM25 1.691 seconds; BGE embeddings 87.067 seconds, with new hashes. Graph loading/reuse is not rebuilding. Complete historical graph-build cost is unavailable, never reported as zero.

<!-- pagebreak -->

# Annotation validity, limits and reproduction

The primary ledger contains 8,232 answer-fact and 5,316 main-context-fact judgments, all annotated. Separate anonymous answer/context tasks hide retriever metadata and other reviewers' decisions. Answer prohibition may be satisfied by absence; absence alone is not context evidence. Positive context labels require exact quotations and Unicode offsets. Imports and analysis bind every label to the full question, reference, ALL facts and exact candidate or context; changed text cannot inherit a score.

Thirteen primary ambiguities triggered four follow-up batches covering 46 full-fact decisions. Four targets were resolved to zero; nine remained unknown: five answer and four context facts. Only those thirteen targeted slots may change; original labels remain immutable. There is no majority-vote overwrite. Unknowns explain the deliberately false completeness flag, not missing execution or abandoned label slots.

Two fresh same-family GPT streams check 48 answers and 48 contexts each: 12 fixed questions, three/type, 384 facts/task/stream. Comparisons use ORIGINAL primary labels, not the follow-up overlay. Below, cells show κ (binary fact pairs; excluded unknown pairs).

| Comparison | Answer κ (n; excluded) | Context κ (n; excluded) |
|---|---|---|
| Primary/A | 0.940 (382;2) | 0.994 (383;1) |
| Primary/B | 0.964 (381;3) | 0.983 (383;1) |
| A/B | 0.964 (381;3) | 0.988 (382;2) |

The lowest main type-specific consistency is multi-hop answer Primary/A: κ0.780, n82. Another 72 ablation answers over eight distinct questions yield κ0.982 on 684 fact pairs, with no excluded pairs. Eight variant/type κ values are undefined under constant identical marginals. These descriptive counts are not human truth or reliability CIs. No human gate passes, regardless of agreement.

The 68-fact development reference has seven GPT-only revisions, preserved beside its human-labelled parent. Cached Gemma agreement moves from κ0.763 to0.910 (n68, none excluded) and Qwen from0.555 to0.486 (n67, one unknown excluded) against that revision. These are changed-reference comparisons, not new human calibration; original corpus-global calibration was absent. Reusing one GPT family risks correlated errors. Hidden backend decoding settings, tokens and monetary cost are not exposed and are not invented as measured zeros.

Stored decisions total 15,982; adding conservative unsubmitted exposure gives at most 16,350/20,000. There are 566 stored bounded response batches, plus at most seven unsubmitted, below 800; 100 graph items are counted separately. Hidden internal revisions are unobservable. Text can hint at a method despite anonymous IDs; shared filesystem discipline is not an access-control sandbox.

The final frozen analysis has SHA256 prefix18241bfc428ecb62. CPU-only, site-packages-disabled replay and deterministic aggregate CSV regeneration are specified in the accompanying reproduction instructions; inference is a separate pinned-asset operation. Old v1 outputs are preserved, never pooled into the new result. Source and aggregate publication do not authorize releasing corpus text, references, answers or private maps: underlying text rights remain unknown. The defensible conclusion is a conditional lexical-baseline advantage and an auditable evidence/answer gap, not a universal winner.
