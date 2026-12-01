# Frozen portable comparison corpus

The completed study consumes **15,000 documents / 45,142 chunks** from the same frozen package. [Selection/provenance](<dataset.md>) describes the question-conditioned inclusion of all 423 gold document IDs; [the machine-readable receipt](<../reports/graph/portable_15000_bundle.json>) pins upstream revision, source counts and archive SHA256.

The original archive is `corpus_15000.tar.gz`, SHA256 `b824d51efc75e7750c1bc770c2f4d05923584b4fbb440589ac2c3c2eb52f2f52`, 89,392,181 bytes. It is retained outside Git with a checksum sidecar, not downloadable from this checkout. Copy the archive and its checksum from the team, then:

```bash
sha256sum -c corpus_15000.tar.gz.sha256
tar -xzf corpus_15000.tar.gz
python3 corpus_15000/verify.py corpus_15000
```

The package verifier uses Python standard library and checks payload hashes, source IDs, document/chunk coverage, question split disjointness and expected-source presence. For the shared runner, place the verified package at `data/corpus_15000/` or update only filesystem paths in a separate run configuration.

## Package contract

- `chunks/chunks.jsonl`: common canonical text and chunk/source IDs; feed unchanged to all indexes.
- `corpus_manifest.jsonl`, `bundle.json`, `SHA256SUMS`: exact source and package identity.
- `documents.jsonl`, `dataset/generated_data/sources/`: rendered text and raw JSON source provenance.
- `questions/`: label-free query files separated from reference answers, facts and gold document IDs. Only query text/IDs enter retrieval/generation.

The 212 packaged project questions are not all completed evaluation runs: the final comparison uses 40 evaluation questions; 12 development questions are separate. Original question IDs are not renumbered. The no-gold-document and duplicate-ID coverage exceptions stay N/A rather than zero.

## Reconstructing the package

With the pinned upstream raw JSON checkout at `../EnterpriseRAG-Bench`, Python 3.12, [preparation requirements](<../requirements.txt>) and pinned BGE tokenizer locally available:

```bash
python scripts/package_corpus_subset.py \
  --dataset ../EnterpriseRAG-Bench \
  --output data/exports/corpus_15000 --documents 15000 --seed 42
```

The builder refuses an existing directory. The exact original source/newline bytes and tokenizer version are required for byte-identical regeneration. Verify against the receipt, not merely matching document counts. The selected [document-ID list](<../reports/graph/portable_15000_document_ids.txt>) remains frozen in Git.

[Full reproduction boundaries and environments](<reproducibility.md>) · [Graph construction](<graph_rag.md>)
