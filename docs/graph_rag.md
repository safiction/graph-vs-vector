# Graph construction and retrieval

This is a custom source-grounded implementation inspired by [GraphRAG](https://arxiv.org/abs/2404.16130), not the Microsoft GraphRAG package. The final comparison uses the complete frozen 15k corpus, not an extraction sample. [Final results](<../reports/final/RESULTS.md>) and [reproducibility](<reproducibility.md>) are the submission entry points.

## Construction

1. Extract entities and relations from each shared chunk using Qwen3.5 9B FP8 via local vLLM. The graph construction model is **not** the shared Qwen2.5 3B answer generator. [Weight hashes](<../reports/graph/vllm_weights.json>) and the [bounded server configuration](<../configs/graph_vllm_5080_bounded.json>) pin inference. The complete run uses eight concurrent requests, 8,192-token model context and no CPU weight offload.
2. Retain exact source quotations and chunk offsets; reject invented quotations, absent endpoints and malformed/truncated output. Normalize Unicode/case/punctuation when merging entity names; do not assume acronym/person-name resolution. Source substring checks prove traceability, not semantic entailment.
3. Build an undirected support-weighted projection and detect Leiden communities (seed 42, modularity, resolution 1, iterations until stable). Each multi-node summary uses at most 12 source snippets and up to four cited claims; singletons use exact excerpts. Extractive fallback remains distinguishable from model synthesis.
4. Audit source IDs, hashes, quotation spans and community links. Save every attempt and retry, including rejected items/costs. The [completion receipt](<../reports/graph/completion.json>) records final counts and provenance.

## Retrieval

**Graph-local** links normalized exact names, then strong multiword token matches; it uses at most five seeds and 100 expanded nodes, follows extracted relations at depth 1 in this study, then ranks supported chunks with TF-IDF cosine plus graph support. A question with no linked entities returns no evidence, not an undeclared BM25 fallback. Generic entity names and missing aliases remain failure modes.

**Graph-global** ranks community summaries using fixed TF-IDF cosine. Its `k=10` counts communities, not raw chunks; a community may yield several cited claims. The common packer still enforces the same 2,560-generator-token evidence budget. It is summary retrieval, not a hierarchical map/reduce answer model. Coverage credits only the sources of supplied claims, never every document in a retrieved community.

Both return exact packed evidence and source links to the [shared generator](<VECTOR_RAG.md>). Generated summary text is distinguishable from verbatim source evidence. No learned routing policy or parameter ablation is part of the completed study.

## Reconstruction with private assets

Use a separate graph client environment from [graph requirements](<../requirements-graph.txt>), and a separate vLLM server environment from [server requirements](<../requirements-vllm-graph.txt>). The original server used local Qwen weights; set the weight path and inference interpreter explicitly on another machine. Do not mix the server's Transformers version into the baseline/client environment.

```bash
GRAPH_VLLM_PYTHON="$PWD/data/graph/vllm_env/bin/python" \
GRAPH_MODEL_DIR="$PWD/data/models/Qwen3.5-9B-FP8" \
  bash scripts/serve_graph_vllm_bounded.sh
```

With the server running and the verified corpus available, in the graph client environment:

```bash
PYTHONPATH=src python scripts/index_portable_corpus.py \
  --bundle data/corpus_15000 --output data/graph/reproduction_15000
```

The command verifies the portable bundle, runs extraction/build/summaries/audit in separate child processes, and checkpoints each stage. The original completed run includes bounded recovery records; a new run is not promised to produce byte-identical graph content. Never overwrite the original graph or alter prompts/weights inside a resumable output directory. Match the exact private extraction/recovery checkpoint/configuration to audit the historical graph rather than claiming a clean rebuild is identical.

Graph answer inference is separately performed by the shared runner as described in [reproducibility](<reproducibility.md>). RTX 5080 graph timings are not hardware-matched to baseline timings. The 15.95-second graph assembly receipt excludes model extraction and summaries; historical complete-build GPU-hours are unknown.
