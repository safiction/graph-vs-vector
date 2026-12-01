# Reproducibility

## Main result: offline, from a fresh checkout

```bash
python scripts/reproduce_results.py
```

Requires Python 3.12+ standard library only; verified with CPython 3.13.5. No package installation, GPU, network, corpus download, private review key or model server is used. The command verifies every input listed in the [evidence manifest](<../reports/final/evidence/manifest.json>), reconstructs 160 answer scores from 1,296 unchanged binary fact labels, repeats the original deterministic 10,000-resample bootstrap, and byte-compares all three CSVs with the submitted tables. Output copies are under `build/final/`.

The [public answer index](<../reports/final/evidence/answer_index.jsonl>) uses question/system identifiers, not the original blinded-review IDs. The compressed [fact-label export](<../reports/final/evidence/fact_labels.jsonl.gz>) excludes question/reference/candidate text and judge rationale. Original source hashes and the precise projection are recorded in the manifest; the private review key and original raw judge files remain unchanged outside Git. This reproduces the **analysis of saved runs**, not retrieval, generation, human review or LLM judgment.

The bootstrap resamples questions, not individual facts. Correctness is a macro mean across questions. Pairwise CIs resample within-question score differences. CI seeds are fixed in the [builder](<../scripts/build_final_report.py>). These intervals do not model judge error, random generation seeds or repeated hardware runs.

## Full inference: additional assets required

The public checkout does not contain the large corpus/index binaries or model weights. Obtain the original verified 15k corpus archive and retained baseline/graph artifacts from the team; there is no recorded public URL for these exact payloads. Source revision, corpus archive hash and selection are in the [corpus receipt](<../reports/graph/portable_15000_bundle.json>). Do not silently replace the snapshot with the latest upstream data. [Corpus preparation](<PORTABLE_CORPUS_15000.md>) describes verification/reconstruction.

| Asset | Expected destination |
| --- | --- |
| Portable corpus with exact chunks, manifests and questions | `data/corpus_15000/` |
| Original baseline indexes, experiment and saved runs | `data/baselines/corpus_15000/` |
| Complete graph index and summaries | `data/graph/corpus_15000/` |
| Pinned BGE/Qwen tokenizer and model assets | `data/models/` |

Do not overwrite originals. A replay on different hardware is a new run, not bitwise reproduction of answer text. Copy the [baseline configuration](<../configs/baseline_15000.json>) to `data/reproduction.json`, set a new output directory and the actual asset paths. To reuse original baseline indexes, set `index_root` to their directory and use `prepare`/`run`, not `build`/`all`. The default run selects the completed development and 40-question evaluation inputs; it does not execute the two full 100-question folds.

### Baseline/shared-generator environment

The recorded baseline runtime used Python 3.12.3, Ollama 0.18.0 and CUDA 12.8 on Windows. The graph answer runner used Python 3.12.16 under WSL/Linux with the same Ollama model digest and shared generator. [The full baseline lock](<../reports/baselines/requirements-lock.txt>) records observed transitive versions; [direct requirements](<../requirements-baselines.txt>) pin pipeline dependencies. Do not install the separate graph vLLM server into this environment.

```bash
python3.12 -m venv data/venv-baselines
data/venv-baselines/bin/python -m pip install -r reports/baselines/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
data/venv-baselines/bin/python scripts/download_baseline_models.py
data/venv-baselines/bin/python scripts/manage_baseline_ollama.py start
data/venv-baselines/bin/python scripts/manage_baseline_ollama.py pull
data/venv-baselines/bin/python scripts/run_baselines.py --config data/reproduction.json prepare
data/venv-baselines/bin/python scripts/run_baselines.py --config data/reproduction.json run --retrievers bm25 vector graph-local graph-global
data/venv-baselines/bin/python scripts/manage_baseline_ollama.py stop
```

Windows uses `Scripts/python.exe` instead of `bin/python`. Install the pinned Ollama release separately. These commands require the complete indexes and compatible GPU/driver; they are not exercised by the offline result reconstruction. The generator verifies model digest, server version and GPU residency; CPU fallback is not treated as a GPU result. See [baseline details](<VECTOR_RAG.md>) and [graph details](<graph_rag.md>).

## Hardware and costs

- The team confirms that project experiments used **NVIDIA T4 and RTX 5080**. Retained receipts do not identify which successful T4 tasks correspond to the final paired rows; no T4 latency is reconstructed or invented.
- The [paired graph hardware receipt](<../reports/final/evidence/graph_hardware.json>) identifies **RTX 5080**, WSL/Linux. Earlier failed T4 graph attempts stopped before answer generation and are not successful T4 measurements.
- The [baseline implementation receipt](<../reports/final/evidence/baseline_implementation.json>) identifies **RTX 4060 Laptop** for the indexing host. It does not independently establish the GPU/warm state for each saved answer.
- The published query times are observed end-to-end values from unmatched environments, **not a controlled architecture-speed comparison**. BM25 indexing took 17.87 s and BGE embedding/indexing 413.58 s. Graph assembly took 15.95 s **excluding extraction and summaries**. Historical complete graph-build elapsed time/GPU-hours/electricity are not recoverable; summed overlapping model request times are not elapsed time. See the [graph completion receipt](<../reports/graph/completion.json>).

## Tests

In an environment with [test dependencies](<../requirements-baselines-test.txt>):

```bash
PYTHONUTF8=1 python -m unittest discover -s tests -v
```

This includes provenance, ranking, resume/locking, source binding, calibration safety gates and offline result reconstruction. Fixtures are not a fresh end-to-end model run. For submission-analysis tests alone, no installed packages are required:

```bash
python -m unittest discover -s tests -p test_submission.py -v
```

## Build the report

With pdfLaTeX and standard TeX packages installed, from the repository root:

```bash
mkdir -p build/report
TEXINPUTS=docs: pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build/report docs/final_report.tex
TEXINPUTS=docs: pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build/report docs/final_report.tex
```

The editable [report source](<final_report.tex>), local [NeurIPS style](<neurips_2026.sty>) and submitted [PDF](<final_report.pdf>) are tracked. The report documents the completed scope, not a pending experiment queue.
