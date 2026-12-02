"""Frozen local v2 execution; inference is explicitly scheduled by the operator.

The dry-run path does not import model libraries or contact any endpoint. Gold
texts are read only to verify query/type binding, never passed to a retriever.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import urllib.request

from baseline_rag.common import (digest, file_digest, freeze as freeze_json,
                                 read_json, read_jsonl, write_json, output_lock)
from baseline_rag.corpus import Corpus, TYPES, TYPE_MAP

ROOT = Path(__file__).resolve().parents[2]


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def validate_output(output, config):
    target = Path(output).resolve()
    allowed = (ROOT / 'data/remediation_v2').resolve()
    protected = [Path(config[key]).resolve() for key in
                 ('bundle', 'index_root', 'graph_index', 'graph_summaries')]
    if target == allowed or allowed not in target.parents or any(
            target == p or p in target.parents or target in p.parents for p in protected):
        raise ValueError('Unsafe output: use a separate descendant of data/remediation_v2')
    return target


def _validate_contract(config):
    reference = read_json(config['frozen_reference'])['experiment']
    for key in ('seed', 'retrieval_k', 'graph_depth', 'context_token_budget'):
        expected = {'seed': 42, 'retrieval_k': 10, 'graph_depth': 1, 'context_token_budget': 2560}[key]
        if type(config.get(key)) is not int or config[key] != expected:
            raise ValueError(f'Frozen {key} changed')
    if config['generation_settings'] != reference['generation_settings']:
        raise ValueError('Generation settings/prompt differ from v1 frozen comparison')
    if config['embedding'] != reference['embedding']:
        raise ValueError('Embedding settings differ from v1 frozen comparison')
    if config.get('timing_policy') != 'fresh_480_no_main_reuse':
        raise ValueError('Timing requires 480 fresh calls')
    if config.get('expected_gpu') != 'NVIDIA GeForce RTX 5080':
        raise ValueError('The frozen device must be RTX 5080')
    return reference


def asset_inventory(config):
    paths = [Path(config['graph_index']),
             Path(config['graph_summaries']) / 'summary_status.json',
             Path(config['graph_summaries']) / 'summary_config.json']
    for name, binary in [('bm25', 'index.sqlite'), ('vector', 'embeddings.npy')]:
        paths += [Path(config['index_root']) / name / 'metadata.json',
                  Path(config['index_root']) / name / binary]
    inventory = {str(p): file_digest(p) if p.is_file() else None for p in paths}
    records = sorted((Path(config['graph_summaries']) / 'records').glob('*.json'))
    inventory[str(Path(config['graph_summaries']) / 'records')] = (
        digest([(p.name, file_digest(p)) for p in records]) if records else None)
    return inventory


def freeze(config, output=None, require_assets=False):
    """Validate immutable 200/40 inputs; output=None is a read-only dry-run."""
    reference = _validate_contract(config)
    target = validate_output(output or config['output'], config)
    main = read_json(config['questions_manifest'])
    old = read_json(config['old_questions_manifest'])
    qids = [qid for fold in ('fold_a', 'fold_b') for qid in main['folds'][fold]]
    old_ids = old['preliminary_question_ids']
    if len(qids) != 200 or len(set(qids)) != 200:
        raise ValueError('Main IDs must be exactly 200 distinct IDs')
    if len(old_ids) != 40 or len(set(old_ids)) != 40 or not set(old_ids) <= set(qids):
        raise ValueError('Old 40 distinct IDs must be a subset of main200')
    if set(qids) & set(main['development_ids']):
        raise ValueError('Evaluation IDs overlap development')
    if sorted(old_ids) != sorted(reference['preliminary_question_ids']):
        raise ValueError('Original old40 IDs changed; balanced reselection is not permitted')
    original_selection_hash = old['selection_sha256']
    if (file_digest(config['questions_manifest']) != original_selection_hash or
            file_digest(Path(config['bundle']) / 'questions/splits.json') != original_selection_hash):
        raise ValueError('Frozen main manifest changed: IDs, folds, development or metadata swapped')
    corpus = Corpus(config['bundle'])
    if corpus.identity != reference['corpus']:
        raise ValueError('Corpus differs from frozen v1 identity')
    sources = [Path(config[k]) for k in ('questions_manifest', 'old_questions_manifest', 'frozen_reference')]
    questions = []
    for fold in ('fold_a', 'fold_b'):
        qpath = Path(config['bundle']) / 'questions' / f'{fold}.queries.jsonl'
        lpath = qpath.with_name(f'{fold}.labels.jsonl')
        sources += [qpath, lpath]
        for path in (qpath, lpath):
            if file_digest(path) != old['input_sha256'][path.name]:
                raise ValueError(f'Frozen question text hash mismatch: {path}')
        queries, labels = read_jsonl(qpath), read_jsonl(lpath)
        if queries != [{'question_id': q['question_id'], 'question': q['question']} for q in labels]:
            raise ValueError('Question text/label binding mismatch')
        ids = [q['question_id'] for q in queries]
        if len(ids) != len(set(ids)) or set(ids) != set(main['folds'][fold]):
            raise ValueError('Question IDs are missing, duplicated, or swapped between folds')
        for q, label in zip(queries, labels):
            if not re.fullmatch(r'[\w-]+', q['question_id']):
                raise ValueError('Unsafe question ID')
            kind = TYPE_MAP[label['question_type']]
            questions.append({**q, 'question_type': kind, 'project_type': kind,
                              'fold': fold, 'question_sha256': text_hash(q['question'])})
    for ids, n in [(qids, 50), (old_ids, 10)]:
        counts = Counter(q['question_type'] for q in questions if q['question_id'] in ids)
        if counts != Counter(dict.fromkeys(TYPES, n)):
            raise ValueError(f'Question strata must contain {n} per type')
    # No human/LLM labels are included in inference inputs.
    inventory = asset_inventory(config)
    if require_assets and any(value is None for value in inventory.values()):
        raise ValueError('Missing index assets: ' + ', '.join(p for p, v in inventory.items() if v is None))
    manifest = {'schema_version': 'evaluation-v2', 'config': config,
                'config_sha256': digest(config), 'main_question_ids': sorted(qids),
                'old_question_ids': sorted(old_ids), 'questions': sorted(questions, key=lambda q: q['question_id']),
                'corpus': corpus.identity, 'source_sha256': {str(p): file_digest(p) for p in sources},
                'assets': inventory, 'assets_ready': all(v is not None for v in inventory.values()),
                'timing_policy': config['timing_policy']}
    manifest['inputs_manifest_sha256'] = digest(manifest)
    if output is not None:
        if not manifest['assets_ready']:
            raise ValueError('Cannot freeze missing assets; use read-only dry-run while indexes build')
        freeze_json(target / 'inputs_manifest.json', manifest)
    return manifest


def runtime_probe(config):
    """Read-only device/server queries; never start/download a model."""
    raw = subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv,noheader'],
                         check=True, capture_output=True, text=True, timeout=30).stdout
    gpus = []
    for line in raw.strip().splitlines():
        name, uuid, driver = [part.strip() for part in line.split(',')]
        gpus.append({'name': name, 'uuid': uuid, 'driver_version': driver})
    endpoint = config['generation_settings']['endpoint'].rstrip('/')
    def get(path):
        with urllib.request.urlopen(endpoint + path, timeout=30) as response:
            return json.load(response)
    models = get('/api/tags')['models']
    model = next((m for m in models if m['name'] == config['generation_settings']['served_model']), None)
    return {'gpus': gpus, 'server_version': get('/api/version')['version'], 'model': model}


def preflight(config, probe=None):
    """Require exact local GPU, Ollama runtime, digest and quantization."""
    _validate_contract(config)
    observed = (probe or runtime_probe)(config)
    gpus = observed.get('gpus', [])
    if len(gpus) != 1 or gpus[0].get('name') != config['expected_gpu']:
        raise ValueError('GPU identity mismatch: exactly one RTX 5080 required; no CPU fallback')
    settings = config['generation_settings']
    model = observed.get('model') or {}
    if observed.get('server_version') != settings['server_version']:
        raise ValueError('Ollama runtime version mismatch')
    if model.get('name') != settings['served_model'] or model.get('digest') != settings['server_model_digest']:
        raise ValueError('Answer model identity/digest mismatch')
    if model.get('details', {}).get('quantization_level') != settings['server_quantization']:
        raise ValueError('Answer model quantization mismatch')
    return {**observed, 'verified': True}


def _source_identity():
    from baseline_rag.common import implementation
    return {**implementation(), 'evaluation_v2/runner.py': file_digest(__file__),
            'scripts/run_submission_v2.py': file_digest(ROOT / 'scripts/run_submission_v2.py')}


def _full_gpu(metrics, settings):
    loaded = metrics.get('gpu_residency') or {}
    if settings['require_gpu'] and (loaded.get('size', 0) <= 0 or
            loaded.get('size_vram', 0) < loaded['size'] or
            loaded.get('digest') != settings['server_model_digest']):
        raise RuntimeError('Answer model must be fully GPU resident with the frozen digest')


def validate_attempt(row, slot, manifest, run_config_sha256):
    """Reject changed/mixed/incorrectly bound persisted attempts before resuming."""
    expected = dict(slot)
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError('Attempt slot/ID binding mismatch')
    if row.get('inputs_manifest_sha256') != manifest['inputs_manifest_sha256']:
        raise ValueError('Attempt input manifest mismatch')
    if row.get('run_config_sha256') != run_config_sha256:
        raise ValueError('Attempt runtime/config mismatch')
    questions = {q['question_id']: q for q in manifest['questions']}
    if any(row.get(k) != v for k, v in questions[slot['question_id']].items()):
        raise ValueError('Attempt question metadata/text binding mismatch')
    if row.get('status') not in ('success', 'failed'):
        raise ValueError('Invalid attempt status')
    answer = row.get('answer')
    if row['status'] == 'success' and (not isinstance(answer, str) or not answer.strip()):
        raise ValueError('Successful attempt must contain an answer')
    if row.get('answer_sha256') != (text_hash(answer) if isinstance(answer, str) else None):
        raise ValueError('Attempt answer hash mismatch')
    if row.get('context') != row.get('context_text') or row.get('context_sha256') != text_hash(row.get('context', '')):
        raise ValueError('Attempt context hash mismatch')
    if row.get('attempt_sha256') != digest({k: v for k, v in row.items() if k != 'attempt_sha256'}):
        raise ValueError('Attempt checksum mismatch')
    return row


def run_attempts(config, manifest, schedule, output, corpus_sources, *, adapter_factory,
                 retriever_factory, max_seconds=14400, max_attempts=None, hardware=None):
    """Execute an already verified schedule through model/retrieval boundaries.

    The CLI uses run_cell, which freezes assets and preflights hardware first.
    This smaller public seam permits an entirely offline fake model boundary.
    """
    from baseline_rag.common import environment
    from baseline_rag.run import validate_evidence
    from graph_rag.retrieve import pack_context
    from datetime import datetime, timezone
    if not math.isfinite(max_seconds) or max_seconds <= 0 or (max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1)):
        raise ValueError('Execution caps must be positive')
    if not schedule or len({s['attempt_id'] for s in schedule}) != len(schedule):
        raise ValueError('Distinct nonempty scheduled attempts required')
    if any(not re.fullmatch(r'[\w-]+/[\w-]+/repeat_[123]/[\w-]+', s['attempt_id']) for s in schedule):
        raise ValueError('Unsafe attempt ID')
    purposes = {s['purpose'] for s in schedule}
    if len(purposes) != 1:
        raise ValueError('One purpose per invocation required')
    purpose = next(iter(purposes))
    output = validate_output(output, config)
    receipt_dir = output / 'receipts' / purpose
    existing = list((output / 'attempts' / purpose).rglob('*.json'))
    expected_paths = {output / 'attempts' / (s['attempt_id'] + '.json') for s in schedule}
    if set(existing) - expected_paths:
        raise ValueError('Unexpected/mixed saved attempt IDs')
    if purpose == 'timing' and existing:
        raise ValueError('Fresh timing cannot skip cached attempts; choose a new output directory')
    adapter = adapter_factory(config['generation_settings'])
    try:
        if adapter.settings != config['generation_settings']:
            raise ValueError('Generator settings differ from frozen shared settings')
        source_identity = _source_identity()
        run_config = {'schema_version': 'evaluation-v2', 'purpose': purpose,
                      'inputs_manifest_sha256': manifest['inputs_manifest_sha256'],
                      'config_sha256': digest(config), 'schedule_sha256': digest(schedule),
                      'implementation': source_identity, 'environment': environment(),
                      'hardware': hardware, 'generator_identity': getattr(adapter, 'identity', {}),
                      'timing_policy': config['timing_policy'],
                      'timing_cache_policy': config['timing_cache_policy']}
        run_hash = digest(run_config)
        freeze_json(receipt_dir / 'run_config.json', run_config)
        saved = []
        for slot in schedule:
            path = output / 'attempts' / (slot['attempt_id'] + '.json')
            if path.exists():
                saved.append(validate_attempt(read_json(path), slot, manifest, run_hash))
        done = {r['attempt_id'] for r in saved}
        started = time.perf_counter()
        fresh_calls = 0
        warmup_calls = 0
        pending = [s for s in schedule if s['attempt_id'] not in done]
        if pending:
            warm = adapter.generate('What is the supplied warm-up statement?',
                                    '[warmup]\nThis is a technical warm-up, not an evaluation question.')
            _full_gpu(warm.get('metrics', {}), config['generation_settings'])
            warmup_calls = 1
            # Warm-up is explicitly separate from quality/timing observations.
            from uuid import uuid4
            write_json(receipt_dir / 'warmups' / (uuid4().hex + '.json'),
                       {'purpose': 'warmup', 'calls': 1,
                        'run_config_sha256': run_hash, 'generation': warm,
                        'timestamp': datetime.now(timezone.utc).isoformat()})
        groups = {}
        for slot in pending:
            groups.setdefault((slot['repeat'], slot['cell_id']), []).append(slot)
        stop_reason = None
        for (_, _), slots in groups.items():
            if time.perf_counter() - started >= max_seconds or (max_attempts is not None and fresh_calls >= max_attempts):
                stop_reason = 'max_seconds' if time.perf_counter() - started >= max_seconds else 'max_attempts'
                break
            if _source_identity() != source_identity:
                raise ValueError('Implementation changed during execution; stop and use a new output')
            settings = {**config, 'graph_depth': slots[0]['depth']}
            retriever, init_error, encoding_seconds = None, None, 0.0
            questions = {q['question_id']: q for q in manifest['questions']}
            try:
                retriever = retriever_factory(slots[0]['system'], settings, manifest['corpus'])
                if hasattr(retriever, 'prepare_queries'):
                    retriever.prepare_queries([questions[s['question_id']]['question'] for s in slots])
                    encoding_seconds = retriever.query_encoding_seconds
            except Exception as exc:
                init_error = f'{type(exc).__name__}: {exc}'
            try:
                for slot in slots:
                    if time.perf_counter() - started >= max_seconds or (max_attempts is not None and fresh_calls >= max_attempts):
                        stop_reason = 'max_seconds' if time.perf_counter() - started >= max_seconds else 'max_attempts'
                        break
                    q = questions[slot['question_id']]
                    row = {**slot, **q, 'retriever': slot['system'], 'status': 'failed',
                           'answer': None, 'context': '', 'context_text': '', 'chunk_ids': [],
                           'source_document_ids': [], 'final_source_document_ids': [],
                           'inputs_manifest_sha256': manifest['inputs_manifest_sha256'],
                           'run_config_sha256': run_hash, 'capped': False,
                           'timestamp': datetime.now(timezone.utc).isoformat()}
                    call_started = time.perf_counter()
                    generated = None
                    try:
                        if init_error:
                            raise RuntimeError(init_error)
                        retrieval_started = time.perf_counter()
                        trace = retriever.retrieve_with_trace(q['question'], k=slot['k'])
                        validate_evidence(trace, corpus_sources)
                        row['retrieval_seconds'] = time.perf_counter() - retrieval_started + encoding_seconds / len(slots)
                        row['query_embedding_amortized_seconds'] = encoding_seconds / len(slots)
                        row['retrieval'] = trace
                        pack_started = time.perf_counter()
                        packed = pack_context(trace['evidence'], adapter.count_tokens, config['context_token_budget'])
                        row.update(packed)
                        row.update(context_text=packed['context'], packed_item_count=len(packed['evidence']),
                                   packing_method='shared_whole_item_token_budget',
                                   final_source_document_ids=packed['source_document_ids'])
                        row['packing_seconds'] = time.perf_counter() - pack_started
                        if not row['context']:
                            raise ValueError('No evidence fits the shared context budget')
                        generation_started = time.perf_counter()
                        try:
                            generated = adapter.generate(q['question'], row['context'])
                        finally:
                            row['generation_seconds'] = time.perf_counter() - generation_started
                        metrics = generated.get('metrics', {})
                        row['generation_metrics'] = metrics
                        _full_gpu(metrics, config['generation_settings'])
                        answer = generated.get('answer')
                        if not isinstance(answer, str) or not answer.strip():
                            raise ValueError('Shared generator returned an empty answer')
                        row.update(answer=answer, generation_metrics=metrics, status='success',
                                   capped=metrics.get('finish_reason') == 'length' or
                                   (metrics.get('completion_tokens') or 0) >= config['generation_settings']['max_new_tokens'])
                    except Exception as exc:
                        row['error'] = f'{type(exc).__name__}: {exc}'
                        if generated is not None:
                            row['partial_generation'] = generated
                    row['elapsed_seconds'] = time.perf_counter() - call_started
                    row['total_query_seconds'] = sum(row.get(k, 0) for k in
                            ('retrieval_seconds', 'packing_seconds', 'generation_seconds'))
                    row['answer_sha256'] = text_hash(row['answer']) if isinstance(row['answer'], str) else None
                    row['context_sha256'] = text_hash(row['context'])
                    row['attempt_sha256'] = digest(row)
                    write_json(output / 'attempts' / (slot['attempt_id'] + '.json'), row)
                    saved.append(row)
                    fresh_calls += 1
                    write_json(receipt_dir / 'progress.json', {'last_attempt_id': slot['attempt_id'],
                               'status': row['status'], 'saved_attempts': len(saved), 'fresh_attempts': fresh_calls})
                    print(f'{slot["attempt_id"]}: {row["status"]}', flush=True)
            finally:
                if retriever is not None and hasattr(retriever, 'close'):
                    retriever.close()
        saved_ids = {r['attempt_id'] for r in saved}
        implementation_unchanged = _source_identity() == source_identity
        receipt = {'schema_version': 'evaluation-v2', 'purpose': purpose, 'expected_attempts': len(schedule),
                   'saved_attempts': len(saved), 'fresh_attempts': fresh_calls,
                   'resumed_attempts': len(saved) - fresh_calls, 'warmup_calls': warmup_calls,
                   'cumulative_warmup_calls': len(list((receipt_dir / 'warmups').glob('*.json'))),
                   'success': sum(r['status'] == 'success' for r in saved),
                   'failed': sum(r['status'] == 'failed' for r in saved),
                   'capped': sum(r['capped'] for r in saved),
                   'pending_attempt_ids': [s['attempt_id'] for s in schedule if s['attempt_id'] not in saved_ids],
                   'complete': len(saved) == len(schedule) and implementation_unchanged,
                   'all_answers_successful': len(saved) == len(schedule) and all(r['status'] == 'success' for r in saved),
                   'stop_reason': stop_reason, 'elapsed_seconds': time.perf_counter() - started,
                   'implementation_unchanged': implementation_unchanged, 'run_config_sha256': run_hash,
                   'inputs_manifest_sha256': manifest['inputs_manifest_sha256']}
        write_json(receipt_dir / 'summary.json', receipt)
        return receipt
    finally:
        if hasattr(adapter, 'close'):
            adapter.close()


def run_cell(config, mode='smoke', repeats=3, max_seconds=21600, max_attempts=None):
    """Freeze/preflight and run one operator-selected local phase (no CPU fallback)."""
    from baseline_rag.generation import make_adapter
    from baseline_rag.retrieval import load_retriever
    output = validate_output(config['output'], config)
    with output_lock(output):
        manifest = freeze(config, output, require_assets=True)
        hardware = preflight(config)
        corpus = Corpus(config['bundle'])
        return run_attempts(config, manifest, plan_schedule(manifest, mode, repeats), output,
                            {c['chunk_id']: c['source_document_id'] for c in corpus.chunks},
                            adapter_factory=make_adapter, retriever_factory=load_retriever,
                            max_seconds=max_seconds, max_attempts=max_attempts, hardware=hardware)


def plan_schedule(manifest, mode, repeats=3):
    """Return every intended call, including fresh timing repetitions."""
    systems = ('bm25', 'vector', 'graph-local', 'graph-global')
    if mode not in ('smoke', 'main', 'ablations', 'timing'):
        raise ValueError('Unknown execution mode')
    if type(repeats) is not int or repeats != 3:
        raise ValueError('Timing protocol requires exactly three fresh repeats')
    ids = manifest['main_question_ids'] if mode == 'main' else manifest['old_question_ids']
    if mode == 'smoke':
        types = {q['question_id']: q['question_type'] for q in manifest['questions']}
        ids = [min(qid for qid in ids if types[qid] == kind) for kind in sorted(set(types.values()))]
    cells = [(system, 10, 1) for system in systems]
    if mode == 'ablations':
        cells = [(system, k, 1) for k in (3, 5) for system in systems] + [('graph-local', 10, 2)]
    rows = []
    for repeat in range(1, (repeats if mode == 'timing' else 1) + 1):
        for system, k, depth in cells:
            cell_id = f'{system}_k{k}_depth{depth}'
            for qid in ids:
                rows.append({'attempt_id': f'{mode}/{cell_id}/repeat_{repeat}/{qid}',
                             'question_id': qid, 'system': system, 'purpose': mode,
                             'cell_id': cell_id, 'k': k, 'depth': depth, 'repeat': repeat})
    return rows
