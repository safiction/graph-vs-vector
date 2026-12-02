# Evaluation v2 locked execution protocol

Date: 2026-12-01. Baseline source: `31c809909584d87b09b3840dcd30edefa4d95fa5`.

## Decision
Compare BM25/vector/graph-local/graph-global, not engineer a GraphRAG win. Primary outcome: macro mean of per-question satisfied gold-fact fraction. An absolute paired difference >=0.05 with a 95% CI excluding zero is an exploratory practical signal; it does not establish a universal winner or human-valid reliability.

## Population and scope
Frozen EnterpriseRAG-Bench 200 evaluation IDs,50 per project type; fixed prior40,10/type for ablations/timing. Additional160 reported separately: old40 have already been inspected. Same15,000 documents/45,142 chunks. Corpus selection was conditioned on gold document IDs. No router learning, prompt tuning, graph error-directed rebuild, or optional T14 graph rebuild.

## Split rule and hygiene
Preserve repository manifests exactly; disjoint12 development IDs. Generator reads query-only files, never gold answers/facts/labels. Gold-containing files confined to scoring/analysis. Label review receives anonymous answer OR context, question, reference and facts, never retriever ID or prior scores. No public benchmark contamination guarantee for proprietary GPT judge; unknown. The same judge family authors tooling and labels: correlated mistakes remain possible.

## Metrics
Primary: question-level satisfied-fact fraction then macro question mean, with per-type and original40/new160 slices. Fully-correct: all facts1. Missing/needs_review labels are unresolved, not0; report denominators and do not claim full completion when slots missing. Technical generation failures are failures, not fabricated answers. Capped answers retained.
Supporting-document coverage: supplied gold document IDs/expected gold IDs (respect existing exclusions); not fact entailment. Supporting-fact coverage: independently judged exact supplied context; main required, ablations N/A unless separately scored. Positive context labels require supporting quote with Unicode [start,end) offsets. Prohibition absence may satisfy answer rubric but never proves context support.
Guardrails: context tokens/items/sources; retrieval/packing/generation/query times; prompt/completion tokens; caps/failures/unresolved; graph structure and precision audit.

## Baselines and budget parity
Same pinned Qwen2.5-3B-Instruct Q4_K_M Ollama0.18.0 digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`, tokenizer revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, unchanged prompt and greedy decoding seed42. Evidence/input/output caps2560/4096/384 tokens. Main k10/depth1. Only retrieval knob varies in fixed ablation cells k3,k5(all4),depth2(graph-local). Newly rebuilt missing BM25/vector binaries have new hashes/build cost, not old identities.

## Uncertainty plan
10,000 stratified paired percentile bootstrap resamples,seed42,question IDs as units, same sampled IDs for compared systems; no fact-as-independent sampling. Main50/type, ablation10/type. Inference is not training: no training-seed claim; deterministic generator seed42, three timing repeats are not quality replicates. No winner claim from a single model-seed experimental configuration or unvalidated judge.

## Execution and budget
One LOCAL NVIDIA RTX5080, fail closed if missing GPU/model/digest. Dedicated server port11435,Ollama NUM_PARALLEL1. Order smoke16 -> main800 -> ablation360 -> timing480 fresh; main timing reuse explicitly disabled before timings. Separate warmup/smoke costs. Initial GPU budget6h (21600s), per-call timeout300s, any limit retained as partial—not success. No external DeepSeek/API calls or monetary judge service. GPT annotations executed through current authorized Harness model route openai-codex/gpt-6.1-sol, token/latency totals unknown unless runtime reports them; never invent zero cost. Model/version identity reported at exposed route granularity, hidden immutable backend weights/version unavailable.

## User-authorized judging deviation
User explicitly asked this assistant to replace humans and DeepSeek. Every new label is `exploratory_llm`; no human reviewers impersonated; no human–judge κ gate passed. Separate GPT reviews may audit consistency but are not independent human truth. Existing68 human fact labels retained byte-for-byte; any GPT revision has parent hash and distinct LLM provenance, cannot overwrite v1 or be called human reference.

## Leakage/sanity checklist
- Frozen IDs and configs before production results; existing40 already seen disclosed.
- Query-only generator inputs and unchanged source corpus hashes verified by runner.
- No target labels in retrieval, no result-dependent prompt/sampling changes.
- Empty input, wrong hashes/IDs, wrong GPU/digest, invalid/missing labels and partial-run tests fail closed.
- Separate answer/context prompts, hashes and cache identities; exact text binding required.
- Graph precision audit deterministic50 relations+50 claims, LLM-only; not recall.
- Human spot-check>=30 and human agreement: NOT PERFORMED per explicit user substitution. This invalidates any human-validated claim, not exploratory reporting.
- Original120 tests and v1 CPU table reproduction retained.

## What invalidates results
Wrong asset/model identity; labels transferred to altered text; silently missing attempts; heuristic-generated labels presented as GPT review; leaked system IDs/prior scores; invalid quotes; unstratified CI called stratified; changing only unfavorable outputs; interpreting LLM agreement as human validation; treating repeated timing answers as additional quality observations.

## Delivery and permissions
Private execution/review/audit packages only. No upstream text publication, push, external-host transfer, or public release without further permission. Analysis is GPU-free replay; inference mode produces actual newly saved GPU answers, not replay of v1.

### Permission amendment — user follow-up during execution
The user subsequently requested a push **after completion**. This authorizes pushing the integration branch's code and aggregate report after final checks, without force; it does not authorize publishing the private corpus, raw licensed texts, coordinator maps or credentials. The evaluation design, judge protocols, IDs and generation settings are unchanged.

### Rehearsal waiver
On 2026-12-01, after the final Spec review identified the outstanding T13 rehearsal criterion, the user explicitly selected: “Да, завершить и сделать push без репетиции”. This waives only the actual eight-minute oral rehearsal. The calculated defense script remains a deliverable, not evidence of a performed rehearsal. This changes no experimental inputs, labels, metrics, human-validation claims or private-data publication restrictions.

### Report length amendment
The user's later requirement “репорт должен быть 4 страницы” supersedes the original six-page report length. The revised report must contain exactly four pages without changing the recorded results, uncertainty, denominators or LLM-only limitations. The existing oral-rehearsal waiver and private-data publication restrictions remain unchanged.
