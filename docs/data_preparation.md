# Shared data preparation

The final corpus is frozen: **15,000 documents / 45,142 chunks**. [Dataset selection](<dataset.md>) and the [portable corpus](<PORTABLE_CORPUS_15000.md>) define the submitted input. Older 5k pilot manifests remain only as immutable source/code fixtures, not comparison results.

The dataset source is the pinned EnterpriseRAG-Bench checkout at `../EnterpriseRAG-Bench`. [Configuration](<../src/config.py>) and the [question manifest](<../manifests/questions.json>) record the original allocation/seed/source hash. Reference answers, facts and expected document IDs are evaluation labels, not generation inputs.

```bash
python src/load_data.py
```

This reconstructs the original 212 selected questions (12 development, two 100-question folds) and verifies an existing selection manifest. It refuses to overwrite question files. Only the separately frozen 40-question subset was used for final system comparison; regenerating question files is not an experiment run.

Shared chunks use `BAAI/bge-base-en-v1.5`, revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, maximum 512 tokens including special tokens and no overlap. Exact source bytes, render order, document/chunk IDs and tokenizer revision matter. The original preparation environment used Python 3.12 with the [pinned dependencies](<../requirements.txt>).

For the final input, prefer the verified portable archive's existing chunks. Its [builder](<../scripts/package_corpus_subset.py>) reuses the common renderer/chunker. The [chunker](<../src/prepare_chunks.py>) checks source hashes and refuses existing output; the [verifier](<../src/verify_chunks.py>) checks source reconstruction and token limits. A partial chunk file is not a completed input. Never replace the frozen corpus or re-chunk one system only.
