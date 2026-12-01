# Private v2 reproduction

Run from the repository root. Data bundles remain local: no public corpus/reference release, external transfer or upload. A later user instruction authorizes pushing the integration branch's code and aggregate report only after completion and checks. Corpus/reference rights remain unknown; the existing data.zip is not a release. The [execution protocol](v2_execution_protocol.md) overrides the original plan: local RTX5080 and GPT `exploratory_llm` labels, never human-validated claims.

## Frozen runtime and inputs

[Configuration](../configs/remediation_v2.json) pins Qwen2.5-3B-Instruct / Q4_K_M, Ollama 0.18.0 on local port11435, digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`, tokenizer revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, seed42, greedy decoding and evidence/input/output caps2560/4096/384. Require exactly one NVIDIA GeForce RTX5080 and full model GPU residency; no CPU fallback. Set Ollama `OLLAMA_NUM_PARALLEL=1` when the Lead starts its dedicated runtime.

Corpus:15,000 documents/45,142 chunks; original chunk hash `c460c32a6ee1a491c827c5116684b9a253e6bb501ea3444571f58052d3c9e3c6`, source-manifest hash `828cf3ec712f6735ecdc7ea05e1cb4486c5f6ceae235b42338640366f2da1be1`. Original BM25/vector index binaries were absent; the Lead's new indexes have NEW hashes/build-cost receipts, never fabricated v1 identities. Freeze records each actual asset hash. Generation across machines need not be bit-identical; altered text never inherits old labels.

The frozen200 contain50/type; prior40 contain10/type and were previously inspected. Report prior40/new160 separately. Input manifests and v1 artifacts are read-only. Generator receives query-only text, never scoring labels, references or coordinator maps.

## CPU analysis (no inference, no judge calls)

Use `data/.venv-graph-answers/bin/python`. Verify unchanged v1 replay:

```bash
data/.venv-graph-answers/bin/python scripts/reproduce_results.py --output build/v1-replay
```

Expected: three `MATCH` tables,160 answers/1296 facts. Final v2 analysis uses the preserved attempts and final explicit answer/context labels, not a model or judge call:

```bash
data/.venv-graph-answers/bin/python -S scripts/analyze_submission_v2.py \
  --attempts data/remediation_v2/execution/attempts \
  --questions data/packages/graph_results_15000/corpus/questions/fold_a.labels.jsonl \
  --questions data/packages/graph_results_15000/corpus/questions/fold_b.labels.jsonl \
  --labels data/remediation_v2/labels/final_answer.jsonl \
  --labels data/remediation_v2/labels/final_context.jsonl \
  --manifest data/remediation_v2/execution/inputs_manifest.json \
  --coverage-exclusions data/packages/graph_results_15000/corpus/questions/coverage_exclusions.json \
  --summaries data/packages/graph_results_15000/results/summaries \
  --output build/v2-final-replay --check data/remediation_v2/analysis_final/analysis.json
```

All800 main,360 ablation and480 fresh timing attempts are present and successful;16 smoke attempts are separate. All13,548 primary label slots are accounted for. After46 follow-up fact decisions,9 semantic ambiguities deliberately remain `needs_review` (5 answer/4 context). Thus `analysis.complete=false` is intentional—not missing attempts, omitted label slots or a replay failure. Unknowns are not0. The exact final analysis hash is `18241bfc428ecb62648b9457671c878397a4346c434d13f3f87b67929123caff`.

Analysis writes per-question/slice metrics, paired stratified10,000-resample seed42 CIs, timing and explicit denominators. Main supporting-fact coverage is included; ablations remain N/A unless separately judged. Supporting-document coverage has189 applicable main question IDs, excluding10 empty gold sets and one ambiguous ID; it is not fact entailment. GPT consistency is not human truth; human κ gate remains unpassed. Diagnostics sample50 relations+50 claims is precision-only, not recall.

### Standalone private CPU stage (no installed packages)

The local private stage includes tracked replay Python, exact final labels/analysis, attempts, runtime receipts, required gold questions, used summary records and frozen aggregate tables. Both `questions/coverage_exclusions.json` and `manifests/coverage_exclusions.json` are required: the former is the CLI input; the latter independently anchors the frozen scoring policy. This is analysis-only, not a corpus/index/model distribution or inference reproduction.

From the stage directory, use the absolute pinned interpreter below. `-S` disables site-package loading; no GPU libraries, weights or embedding/index binaries are needed. Choose NEW output directory names if replay outputs already exist:

```bash
cd /root/graph-vs-vector/data/remediation_v2/private_audit_stage
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
/root/graph-vs-vector/data/.venv-graph-answers/bin/python -S scripts/analyze_submission_v2.py \
  --attempts attempts \
  --questions questions/fold_a.labels.jsonl --questions questions/fold_b.labels.jsonl \
  --labels labels/answer.jsonl --labels labels/context.jsonl \
  --manifest inputs_manifest.json --coverage-exclusions questions/coverage_exclusions.json \
  --summaries summaries --output replay_check --check analysis.json
/root/graph-vs-vector/data/.venv-graph-answers/bin/python -S scripts/export_v2_tables.py \
  --analysis replay_check/analysis.json --output replay_tables
/root/graph-vs-vector/data/.venv-graph-answers/bin/python -S - <<'PY'
from pathlib import Path
for name in ('metrics.csv', 'paired.csv', 'timing.csv', 'tables_manifest.json'):
    assert (Path('tables') / name).read_bytes() == (Path('replay_tables') / name).read_bytes(), name
    print('MATCH', name)
PY
```

The standalone whitelist uses role `config` for EXACT Git-tracked Python replay files: these are **executable reproduction configuration**, not hidden raw data. Their Git commit and individual SHA256 values are recorded in the private replay receipt. Analysis/CSV files use `diagnostics`, table manifests use `hashes`. Computed `replay_check/` and `replay_tables/` are excluded from the input whitelist; existing staged inputs are compared byte-for-byte, never overwritten. Source completeness does not authorize execution of an untrusted bundle: accept only a separately trusted manifest/source hash. Rights to underlying text remain unknown; this stage and any later data archive stay private/local. No ZIP is frozen by this replay step.

Observed local replay: **`MATCH analysis.json` and byte-identical3 CSVs plus table manifest**, with `no_site=1` and no site-packages path. The [private replay receipt](../data/remediation_v2/cpu_replay_receipt.json) records3,574 approved inputs (124,143,020bytes), unchanged prior staged inputs, source commit `b3bcb1ecbbe707c75017c36b1387b66b1939a28a`, per-source hashes and all4 table hashes. A second replay with Python audit guards also matched; guards were configured to reject socket/subprocess/GPU-device/model-library operations and observed **zero such events** in both analysis and CSV export. These are measured local CPU replays, not external-machine inference or human validation.

## Inference (Lead/operator only)

Use `data/.venv-evaluation-v2/bin/python`. Ollama0.18.0 is provisioned at `data/tools/ollama-0.18.0`, on port11435, with `OLLAMA_MODELS=/root/graph-vs-vector/data/remediation_v2/models/ollama`. The Lead provisions pinned assets, records rebuilt-index costs/hashes, starts the dedicated runtime, and enforces the combined21600s initial GPU budget. This document does not start a server, download weights or run GPU work. Each command fails closed on missing/wrong assets/device/model. Do not edit frozen config/source between resumable phase invocations.

```bash
data/.venv-evaluation-v2/bin/python scripts/run_submission_v2.py --config configs/remediation_v2.json --dry-run
# dry-run: zero model/network calls; missing assets disclosed without creating a manifest.
data/.venv-evaluation-v2/bin/python scripts/run_submission_v2.py --config configs/remediation_v2.json --mode smoke --max-seconds 21600
data/.venv-evaluation-v2/bin/python scripts/run_submission_v2.py --config configs/remediation_v2.json --mode main --max-seconds 21600
data/.venv-evaluation-v2/bin/python scripts/run_submission_v2.py --config configs/remediation_v2.json --mode ablations --max-seconds 21600
data/.venv-evaluation-v2/bin/python scripts/run_submission_v2.py --config configs/remediation_v2.json --mode timing --repeats 3 --max-seconds 21600
```

Counts:16 smoke,800 main,360 ablations,480 NEW timing attempts, with separately recorded warmups. No main timing reuse or cached timing skip. Failures/caps persist. A partial receipt is not success, nor are repeated timing answers extra independent quality observations. Actual output root is the config's `output`; paths above show its default.

## Explicit private bundles

[Packager](../scripts/package_submission_v2.py) accepts only an operator-approved exact JSON whitelist `{ "relative/path": "role" }`, not a recursive directory/archive. Source/corpus/index roles must genuinely describe their contents; arbitrary operator misclassification is not a semantic security guarantee. No export authorization implies publication rights.

| Kind | Approved roles |
|---|---|
| `private_execution` | `source`, `config`, `query_manifest`, `queries`, `corpus`, `index`, `hashes`; no labels/maps/references |
| `private_review` | `packet`, `hashes`; anonymous answer OR context packets only |
| `private_review_coordinator` | `packet`, `coordinator_map`, `hashes`; coordinator-only, never reviewer/generator input |
| `private_audit` | `answers`, `contexts`, `references`, `labels`, `config`, `hashes`, `diagnostics`; local-only |
| `private_return` | `attempts`; one exact complete phase schedule |

Create the parent directories first; all archive/receipt/import targets must be NEW. Example uses a Lead-prepared approved whitelist, not automatic inclusion of upstream text:

```bash
data/.venv-graph-answers/bin/python scripts/package_submission_v2.py export \
  --root . --whitelist data/remediation_v2/audit_whitelist.json --kind private_audit \
  --output data/remediation_v2/private_audit.zip --receipt data/remediation_v2/private_audit.receipt.json
data/.venv-graph-answers/bin/python scripts/package_submission_v2.py import \
  --bundle data/remediation_v2/private_audit.zip --receipt data/remediation_v2/private_audit.receipt.json \
  --destination data/remediation_v2/audit_roundtrip
```

The external receipt must come from a trusted local coordinator, NOT be copied out of an untrusted ZIP as its own authority. SHA256 proves byte identity, not authenticity, licensing, factual truth or actual hardware execution. Import rejects traversal/absolute/backslash/noncanonical paths, duplicates/case collisions, symlinks/special files, extra/missing entries, corrupt SHA/CRC, encrypted/unsupported compression, ratio>100, >2GiB/file, >16GiB total and >100,000 payload files. Index JSON is capped at1MiB; structured generator/reviewer JSON at16MiB. Files are streamed and verified in a private staging directory before atomic no-replace publication. Linux `renameat2` is required; unsupported systems fail closed. No existing destination, symlink ancestor or frozen v1 location can be overwritten. Hostile concurrent filesystem writers are outside this local coordinator trust model.

### Returned attempt binding

`import_remote_return(bundle, expected_manifest) -> VerifiedAttempts` never transfers anything. A trusted expected JSON object has exactly four keys:

- `inputs_manifest`: full frozen runner inputs manifest;
- `mode`: `smoke`, `main`, `ablations` or `timing`;
- `run_config`: the exact saved phase runtime/config receipt;
- `bundle_receipt`: external `private_return` export receipt.

All expected paths are `attempts/{purpose}/{cell_id}/repeat_{n}/{question_id}.json`. The importer requires exactly200 distinct main IDs and40 distinct subset IDs, balanced50/10 per type, and the exact full phase schedule; it checks input/config/schedule/row hashes and each ID/cell/repeat/question/type/answer/context binding using the shared runner validator. Persisted failed attempts are valid accounted attempts, not fabricated successes. Partial/mixed/altered returns fail before publication.

```bash
data/.venv-graph-answers/bin/python scripts/package_submission_v2.py verify-return \
  --bundle data/remediation_v2/private_return.zip \
  --expected-manifest data/remediation_v2/expected_return.json \
  --destination data/remediation_v2/verified_return
```

## Task-4 test seams and evidence

| Public seam | Regression scope | Does not establish |
|---|---|---|
| `export_bundle` / `import_bundle` | Exact whitelist, role/query isolation, malformed ZIPs, trusted SHA, new-location atomic roundtrip | Licensing or hostile concurrent filesystem writers |
| `import_remote_return` | Complete expected IDs/cells/config/input/text/row hash binding | Real GPU provenance or honest measured runtime |
| Packager CLI | Local export/import roundtrip, refusal to overwrite | Actual full-data final bundle completeness |

Run `data/.venv-graph-answers/bin/python -m unittest discover -s tests -p test_v2_bundles.py -v` and the full `-m unittest discover -s tests -q`. TDD red receipts observed: export file absent; execution labels accepted; import output absent; returned attempt count0 instead of4; disguised gold-fact query accepted; self-consistent undersized population accepted. Positive return fixture now contains the full200/40 population and smoke16. Each became green at the same public seam. Additional adversarial cases extend those regression locks. Task-4 worker makes no nested agents/commits/worktrees; the Lead separately coordinates fresh independent review. Baseline full-suite failure was a concurrent unfinished runner test, not a v1 regression. Actual GPU/annotation/final audit packaging remains the Lead's responsibility.
