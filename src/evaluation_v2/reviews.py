"""Blinded, text-bound packets for actual in-session GPT annotation (no auto scorer)."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TYPES = ('single-fact', 'multi-hop', 'corpus-global', 'fuzzy')
TYPE_MAP = {'basic': 'single-fact', 'intra_document_reasoning': 'multi-hop',
            'project_related': 'multi-hop', 'completeness': 'corpus-global',
            'high_level': 'corpus-global', 'conflicting_info': 'corpus-global',
            'semantic': 'fuzzy', 'constrained': 'fuzzy'}
MODEL = {'provider': 'openai-codex', 'model': 'gpt-6.1-sol',
         'runtime': 'DeepSeek Harness in-session Agent Teams',
         'settings': {'decoding': 'runtime-managed; not independently exposed'}}


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_rows(path):
    path = Path(path)
    if path.is_dir():
        return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(path.rglob('*.json'))]
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    value = json.loads(text)
    return value if isinstance(value, list) else [value]


def question_type(q):
    kind = q.get('project_type', q.get('question_type'))
    return TYPE_MAP.get(kind, kind)


def select_audit_ids(questions, old40, seed=42):
    """Selection depends only on type and ID, never output/labels/availability."""
    qmap = {q['question_id']: q for q in questions}
    if len(old40) != 40 or len(set(old40)) != 40 or not set(old40) <= qmap.keys():
        raise ValueError('Audit needs exactly 40 unique known old IDs')
    buckets = {t: [qid for qid in old40 if question_type(qmap[qid]) == t] for t in TYPES}
    if any(len(ids) != 10 for ids in buckets.values()):
        raise ValueError('Audit old40 requires 10 questions per type')
    return [qid for t in TYPES for qid in sorted(buckets[t], key=lambda i: sha256(f'{seed}:{t}:{i}'))[:3]]


def protocol(task, model_identity=None):
    if task not in ('answer', 'context'):
        raise ValueError('task must be answer or context')
    identity = model_identity or MODEL
    if (set(identity) != {'provider', 'model', 'runtime', 'settings'}
            or identity.get('provider') != 'openai-codex' or identity.get('model') != 'gpt-6.1-sol'
            or not isinstance(identity.get('runtime'), str) or not identity['runtime'].strip()):
        raise ValueError('Only actual in-session gpt-6.1-sol annotation is authorized')
    allowed_settings = {'decoding', 'temperature', 'top_p', 'seed', 'max_output_tokens', 'reasoning_effort'}
    if not isinstance(identity['settings'], dict) or set(identity['settings']) - allowed_settings:
        raise ValueError('Settings must contain only public decoding settings, never keys or secrets')
    if any(v is not None and type(v) not in (str, int, float, bool) for v in identity['settings'].values()):
        raise ValueError('Decoding settings must be scalar values')
    return {'task': task, 'version': 'v2.1',
            'prompt_sha256': sha256((ROOT / f'docs/v2_judge_{task}.md').read_text(encoding='utf-8')),
            **identity}


def validate_reviews(packet, response):
    """Validate one COMPLETE batch; partial batches must remain unsubmitted."""
    if not isinstance(response, dict) or response.get('batch_id') != packet['batch_id'] or digest(response.get('protocol')) != digest(packet['protocol']):
        raise ValueError('Response batch/protocol identity changed')
    if set(response) - {'batch_id', 'protocol', 'token_usage', 'items', 'reviewer_id', 'session_id'}:
        raise ValueError('Unknown response metadata fields')
    if packet['batch_id'] != digest({k: v for k, v in packet.items() if k != 'batch_id'}):
        raise ValueError('Packet batch hash changed')
    expected = {i['anonymous_id']: i for i in packet['items']}
    seen, result = set(), []
    if not isinstance(response.get('items'), list):
        raise ValueError('Response items must be a list')
    for item in response['items']:
        if not isinstance(item, dict) or set(item) != {'anonymous_id', 'input_sha256', 'facts'}:
            raise ValueError('Malformed response item fields')
        aid = item.get('anonymous_id')
        if aid not in expected or aid in seen:
            raise ValueError('Unknown/duplicate/swapped anonymous ID')
        seen.add(aid)
        original = expected[aid]
        payload = {k: v for k, v in original.items() if k not in ('anonymous_id', 'input_sha256')}
        if item.get('input_sha256') != original['input_sha256'] or digest(payload) != original['input_sha256']:
            raise ValueError('Input text hash changed')
        facts = {f['fact_id']: f for f in original['facts']}
        fact_seen = set()
        if not isinstance(item.get('facts'), list):
            raise ValueError('Response facts must be a list')
        for fact in item['facts']:
            allowed = {'fact_id', 'label', 'rationale'} | ({'quote', 'start', 'end'} if packet['protocol']['task'] == 'context' else set())
            if not isinstance(fact, dict) or set(fact) != allowed:
                raise ValueError('Malformed fact fields; coordinator metadata is forbidden')
            fid = fact.get('fact_id')
            if fid not in facts or fid in fact_seen:
                raise ValueError('Unknown/duplicate fact ID')
            fact_seen.add(fid)
            label = fact.get('label')
            if not (type(label) is int and label in (0, 1) or type(label) is str and label == 'needs_review'):
                raise ValueError('Labels must be integer 0/1 or needs_review')
            if not isinstance(fact.get('rationale'), str) or not fact['rationale'].strip():
                raise ValueError('Nonempty fact-specific rationale required')
            if packet['protocol']['task'] == 'context':
                if label == 1:
                    quote, start, end = (fact.get(k) for k in ('quote', 'start', 'end'))
                    text = original['supplied_context']
                    if (not isinstance(quote, str) or not quote or type(start) is not int or type(end) is not int
                            or not 0 <= start < end <= len(text) or text[start:end] != quote):
                        raise ValueError('Positive context support requires exact quote and offsets')
                elif any(fact.get(k) is not None for k in ('quote', 'start', 'end')):
                    raise ValueError('Nonpositive context labels must not claim evidence')
            elif any(k in fact for k in ('quote', 'start', 'end')):
                raise ValueError('Answer task must not contain context evidence fields')
            result.append({'anonymous_id': aid, 'input_sha256': original['input_sha256'], **fact})
        if fact_seen != facts.keys():
            raise ValueError('Missing fact rows')
    if seen != expected.keys():
        raise ValueError('Missing response items')
    return result


def import_reviews(bundle, responses, output, reviewer_id=None, session_id=None, registry=None):
    """Accept complete batches, recording all unsubmitted batch slots as missing."""
    bundle, output = Path(bundle), Path(output)
    if output.exists():
        raise FileExistsError('Never overwrite imported labels/receipts')
    if registry is None and (not isinstance(reviewer_id, str) or not reviewer_id.strip() or not isinstance(session_id, str) or not session_id.strip()):
        raise ValueError('Actual GPT reviewer and session identity required')
    manifest = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
    private = json.loads((bundle / 'private_map.json').read_text(encoding='utf-8'))
    mapping = {r['anonymous_id']: r for r in private}
    if len(mapping) != len(private) or digest(private) != manifest['private_map_sha256']:
        raise ValueError('Private map identity changed')
    packets = {}
    for entry in manifest['batches']:
        packet = json.loads((bundle / 'packets' / entry['file']).read_text(encoding='utf-8'))
        if digest(packet) != entry['packet_sha256'] or digest(packet['protocol']) != digest(manifest['protocol']):
            raise ValueError('Packet/protocol hash changed')
        packets[packet['batch_id']] = packet
    supplied = {}
    for response in responses:
        bid = response.get('batch_id')
        if bid not in packets or bid in supplied:
            raise ValueError('Unknown or duplicate batch response')
        identity = {'reviewer_id': reviewer_id, 'session_id': session_id}
        if registry is not None:
            identity = registry.get(bid)
            if not isinstance(identity, dict) or any(not isinstance(identity.get(k), str) or not identity[k].strip()
                                                    or response.get(k) != identity[k] for k in ('reviewer_id', 'session_id')):
                raise ValueError('Reviewer/session identity does not match coordinator registry')
        elif any(response.get(k) not in (None, identity[k]) for k in identity):
            raise ValueError('Response reviewer/session identity changed')
        supplied[bid] = (validate_reviews(packets[bid], response), response, identity)
    timestamp = datetime.now(timezone.utc).isoformat()
    labels, receipts = [], []
    for bid, packet in packets.items():
        rows, response, reviewer = supplied.get(bid, ([], None, {}))
        observed = {(r['anonymous_id'], r['fact_id']): r for r in rows}
        if response is not None:
            receipts.append({'batch_id': bid, 'response_sha256': digest(response), 'response': response,
                             **reviewer, 'timestamp': timestamp})
        for item in packet['items']:
            identity = mapping[item['anonymous_id']]
            if identity['input_sha256'] != item['input_sha256']:
                raise ValueError('Private map input identity changed')
            for fact in item['facts']:
                row = observed.get((item['anonymous_id'], fact['fact_id']))
                labels.append({**identity, **packet['protocol'],
                               **(row or {'fact_id': fact['fact_id'], 'label': 'needs_review',
                                         'rationale': 'No submitted GPT annotation for this batch.'}),
                               'status': 'annotated' if row else 'missing', 'label_source': 'exploratory_llm',
                               'human_gate_passed': False, 'reviewer_id': reviewer.get('reviewer_id') if row else None,
                               'session_id': reviewer.get('session_id') if row else None, 'timestamp': timestamp,
                               'token_usage': response.get('token_usage') if response else None,
                               'response_sha256': digest(response) if response else None})
    counts = Counter(r['status'] for r in labels)
    result = {'expected_slots': len(labels), 'annotated_slots': counts['annotated'], 'missing_slots': counts['missing'],
              'unresolved_slots': sum(r['label'] == 'needs_review' for r in labels),
              'failed_attempts': manifest['failed_attempts'], 'label_source': 'exploratory_llm',
              'human_gate_passed': False, 'protocol': manifest['protocol'], 'timestamp': timestamp}
    result.update({key: manifest.get(key) for key in ('audit_question_ids', 'audit_expected_attempts', 'audit_present_attempts')})
    result['audit_status'] = ('incomplete' if result['missing_slots'] or result['unresolved_slots'] or result['failed_attempts']
                              else 'exploratory_complete') if manifest.get('audit_expected_attempts') is not None else None
    write_json(output / 'summary.json', result)
    (output / 'labels.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in labels), encoding='utf-8')
    write_json(output / 'receipts.json', receipts)
    return result


def export_legacy_reviews(template_path, output, batch_size=16):
    """Convert legacy fact forms without revealing their labels or answer keys."""
    rows = read_rows(template_path)
    groups = {}
    for row in rows:
        groups.setdefault(row['anonymous_answer_id'], []).append(row)
    attempts, questions = [], []
    for aid, group in sorted(groups.items()):
        group.sort(key=lambda r: r['fact_id'])
        if [r['fact_id'] for r in group] != [f'fact_{i:03d}' for i in range(1, len(group) + 1)]:
            raise ValueError('Legacy facts must have unique contiguous IDs')
        first = group[0]
        if any(any(r[k] != first[k] for k in ('question', 'reference_answer', 'candidate_answer')) for r in group):
            raise ValueError('Legacy group text differs')
        questions.append({'question_id': aid, 'question': first['question'], 'gold_answer': first['reference_answer'],
                          'answer_facts': [r['fact'] for r in group]})
        attempts.append({'attempt_id': f'legacy/{aid}', 'question_id': aid, 'status': 'success',
                         'answer': first['candidate_answer']})
    return export_reviews(attempts, questions, 'answer', output, batch_size=batch_size)


def revise_reference(parent_path, labels, output):
    """Record LLM revisions beside v1, never elevate them to human reference."""
    parent_path, output = Path(parent_path), Path(output)
    if output.exists() or output.resolve() == parent_path.resolve():
        raise FileExistsError('Never overwrite v1 or an existing revision')
    parent = read_rows(parent_path)
    old = {(r['anonymous_answer_id'], r['fact_id']): r for r in parent}
    if len(old) != len(parent):
        raise ValueError('Duplicate parent reference fact')
    groups = {}
    for row in parent:
        groups.setdefault(row['anonymous_answer_id'], []).append(row)
    input_hashes = {}
    for aid, group in groups.items():
        first = group[0]
        input_hashes[aid] = digest({'question': first['question'], 'reference_answer': first['reference_answer'],
                                   'candidate_answer': first['candidate_answer'],
                                   'facts': [{'fact_id': r['fact_id'], 'fact': r['fact']}
                                             for r in sorted(group, key=lambda r: r['fact_id'])]})
    seen, changes = set(), []
    for row in labels:
        key = (row['attempt_id'].removeprefix('legacy/'), row['fact_id'])
        if key not in old or key in seen or row.get('label_source') != 'exploratory_llm':
            raise ValueError('Unknown/duplicate/non-exploratory reference label')
        seen.add(key)
        if row.get('input_sha256') != input_hashes[key[0]]:
            raise ValueError('Reference revision input text hash changed')
        label = row.get('label')
        if not (type(label) is int and label in (0, 1) or label == 'needs_review'):
            raise ValueError('Invalid reference label')
        if not row.get('rationale') or not row.get('reviewer_id') or not row.get('session_id'):
            raise ValueError('Reference reason and actual reviewer/session required')
        changes.append({'anonymous_answer_id': key[0], 'fact_id': key[1], 'old_label': old[key]['label'],
                        'new_label': label, 'reason': row['rationale'], 'reviewer_id': row['reviewer_id'],
                        'session_id': row['session_id'], 'parent_row_sha256': digest(old[key])})
    if seen != old.keys():
        raise ValueError('Missing reference fact revisions')
    result = {'reference_version': 2, 'parent_sha256': hashlib.sha256(parent_path.read_bytes()).hexdigest(),
              'parent_rows': parent, 'changes': changes, 'label_source': 'exploratory_llm',
              'human_gate_passed': False, 'timestamp': datetime.now(timezone.utc).isoformat(),
              'note': 'GPT reference agreement is not human calibration or adjudication.'}
    write_json(output, result)
    return result


def export_reviews(attempts, questions, task, output, batch_size=16, old40=None, model_identity=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Never overwrite annotation packets')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    p = protocol(task, model_identity)
    qmap = {q['question_id']: q for q in questions}
    if len(qmap) != len(questions):
        raise ValueError('Duplicate question ID')
    audit_ids = select_audit_ids(questions, old40) if old40 is not None else None
    selected = [a for a in attempts if audit_ids is None or a['question_id'] in audit_ids]
    if audit_ids is not None:
        systems = ('bm25', 'vector', 'graph-local', 'graph-global')
        required = {(qid, system) for qid in audit_ids for system in systems}
        actual = [(a['question_id'], a.get('system', a.get('retriever'))) for a in selected]
        if len(actual) != 48 or len(set(actual)) != 48 or set(actual) != required:
            raise ValueError('Audit requires all 48 unique question/system attempts, including recorded failures')
        if any(a.get('purpose') != 'main' or any(type(a.get(key)) is not int or a[key] != value
                                                for key, value in (('k', 10), ('depth', 1), ('repeat', 1)))
               or ('system' in a and 'retriever' in a and a['system'] != a['retriever']) for a in selected):
            raise ValueError('Audit requires exact main k10 depth1 repeat1 attempts and consistent system aliases')
    items, private, failures, seen = [], [], [], set()
    for a in selected:
        aid, qid = a['attempt_id'], a['question_id']
        if aid in seen or qid not in qmap:
            raise ValueError('Duplicate attempt or unknown question ID')
        seen.add(aid)
        if a.get('status') == 'failed':
            failures.append({'attempt_id': aid, 'question_id': qid, 'status': 'failed', 'error': a.get('error')})
            continue
        if a.get('status') != 'success':
            raise ValueError('Attempt must be success or failed')
        q = qmap[qid]
        if 'question' in a and a['question'] != q['question']:
            raise ValueError('Question text changed')
        facts = q.get('answer_facts', q.get('gold_facts'))
        reference = q.get('gold_answer', q.get('reference_answer'))
        if not isinstance(facts, list) or not facts or any(not isinstance(f, str) or not f.strip() for f in facts):
            raise ValueError('Nonempty gold facts required')
        if not isinstance(reference, str) or not isinstance(q['question'], str):
            raise ValueError('Question and reference text required')
        field = 'candidate_answer' if task == 'answer' else 'supplied_context'
        text = a.get('answer') if task == 'answer' else a.get('context', a.get('context_text'))
        if not isinstance(text, str):
            raise ValueError('Exact answer/context text required')
        expected = a.get('answer_sha256' if task == 'answer' else 'context_sha256')
        if expected is not None and expected != sha256(text):
            raise ValueError('Attempt text hash changed')
        payload = {'question': q['question'], 'reference_answer': reference, field: text,
                   'facts': [{'fact_id': f'fact_{i:03d}', 'fact': f} for i, f in enumerate(facts, 1)]}
        ihash = digest(payload)
        anonymous = task + '_' + digest([p, aid, ihash])[:24]
        item = {'anonymous_id': anonymous, 'input_sha256': ihash, **payload}
        items.append(item)
        private.append({'anonymous_id': anonymous, 'attempt_id': aid, 'question_id': qid,
                        'project_type': question_type(q), 'input_sha256': ihash,
                        'candidate_sha256': sha256(text),
                        ('answer_sha256' if task == 'answer' else 'context_sha256'): sha256(text),
                        'cache_key': digest({'protocol': p, 'input_sha256': ihash})})
    # Hash order hides system order and stays stable as new attempts arrive.
    items.sort(key=lambda i: i['anonymous_id'])
    batches = []
    for start in range(0, len(items), batch_size):
        batch = {'protocol': p, 'items': items[start:start + batch_size]}
        batch['batch_id'] = digest(batch)
        name = f'batch_{len(batches) + 1:04d}.json'
        write_json(output / 'packets' / name, batch)
        response = {'batch_id': batch['batch_id'], 'protocol': p, 'token_usage': None,
                    'items': [{'anonymous_id': item['anonymous_id'], 'input_sha256': item['input_sha256'],
                               'facts': [{'fact_id': f['fact_id'], 'label': None, 'rationale': '',
                                          **({'quote': None, 'start': None, 'end': None} if task == 'context' else {})}
                                         for f in item['facts']]} for item in batch['items']]}
        write_json(output / 'response_templates' / name, response)
        batches.append({'file': name, 'batch_id': batch['batch_id'], 'packet_sha256': digest(batch)})
    status = {'schema_version': 2, 'protocol': p, 'batches': batches, 'audit_question_ids': audit_ids,
              'private_map_sha256': digest(private),
              'exported_attempts': len(items), 'expected_fact_slots': sum(len(i['facts']) for i in items),
              'failed_attempts': failures, 'label_source': 'exploratory_llm', 'human_gate_passed': False,
              'audit_expected_attempts': 48 if audit_ids is not None else None,
              'audit_present_attempts': len(selected) if audit_ids is not None else None}
    write_json(output / 'private_map.json', private)
    write_json(output / 'manifest.json', status)
    return status
