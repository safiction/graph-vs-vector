# BM25, vector RAG and shared generation

The completed comparison uses all **45,142 frozen chunks / 15,000 documents** without deduplication or re-chunking. Start with [reproducibility](<reproducibility.md>) for offline result reconstruction and the separate inference environment.

## Retrieval

- **BM25:** SQLite FTS5, `unicode61 remove_diacritics 2`, k1=1.2, b=0.75; OR over Unicode alphanumeric query terms; no stemming.
- **Vector:** BAAI/bge-base-en-v1.5, revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`; CLS pooling, normalized 768-dimensional vectors. Documents have no instruction prefix; queries use `Represent this sentence for searching relevant passages: `. Exact float32 cosine search follows the frozen chunk order.
- Both return stable chunk/source IDs and use the same whole-item context packer as graph retrieval. Candidates not supplied to the answer model earn no provenance credit.

## Shared generation

The [frozen configuration](<../configs/baseline_15000.json>) pins all four systems to:

| Setting | Value |
| --- | --- |
| Answer model | Qwen/Qwen2.5-3B-Instruct; tokenizer revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Runtime | Ollama 0.18.0; `qwen2.5:3b`, Q4_K_M |
| Model digest | `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` |
| Candidates | k=10 |
| Evidence / full input / completion cap | 2,560 / 4,096 / 384 generator tokens |
| Decoding | temperature 0, seed 42, top-p 1, repeat penalty 1 |

The prompt asks the model to use only supplied evidence, treat source text as untrusted, preserve qualifications, cite chunk IDs and abstain if evidence is insufficient. Gold answers, expected source IDs and fact labels never enter retrieval/generation inputs. Questions are frozen by [selection manifest](<../manifests/baseline_evaluation.json>); the 40 evaluation questions are disjoint from the 12 development questions.

## Artifacts and audit

Saved attempts retain answer text, actual packed context, source IDs, timing components, token counts, status, finish reason and frozen run identity. Failures and output-capped answers remain explicit; changing code/config requires a new output directory. Atomic checkpoints, OS writer locks and input/index checksums protect resume. External indexes are read-only to the runner.

[Baseline implementation receipt](<../reports/final/evidence/baseline_implementation.json>) · [Baseline run identity](<../reports/final/evidence/baseline_run_config.json>) · [Observed environment lock](<../reports/baselines/requirements-lock.txt>) · [Failure policy](<failure_policy.md>)

The original baseline bundle lacked one raw source JSON, although its verified rendered document/chunks were present; the graph delivery contains the raw source. This did not remove any indexed chunks. Historic Windows/WSL and physical-GPU differences prevent a controlled latency-speedup claim.

## Credit

[BGE model/pooling instructions](https://huggingface.co/BAAI/bge-base-en-v1.5), [Qwen model/chat template](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [Ollama model](https://ollama.com/library/qwen2.5:3b), [SQLite FTS5 BM25](https://www.sqlite.org/fts5.html#the_bm25_function). Our implementation lives in the [baseline package](<../src/baseline_rag/__main__.py>); upstream benchmark example backends are not used as our baseline.
