"""CPU-only paired, question-level exploratory evaluation analysis."""
import math
import random
import hashlib
import statistics
import json
from pathlib import Path
from coverage import score_coverage
from collections import defaultdict, Counter
from baseline_rag.corpus import TYPE_MAP, TYPES
from .reviews import digest as review_digest


# Frozen at v1 source commit 31c809909584d87b09b3840dcd30edefa4d95fa5.
COVERAGE_EXCLUSIONS_SHA256 = '0e66857ca774060c6d432f6e24dd1a9ab74680df7b110736cf4c228afc315fa3'


def load_coverage_exclusions(path=None):
    path = Path(path) if path is not None else Path(__file__).resolve().parents[2] / 'manifests/coverage_exclusions.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != COVERAGE_EXCLUSIONS_SHA256:
        raise ValueError('Coverage exclusions differ from immutable frozen source')
    return json.loads(raw)


def describe(values):
    """Observed numeric values only; n/missing stay explicit at each caller."""
    values = sorted(v for v in values if type(v) in (int, float) and math.isfinite(v))
    n = len(values)
    return {'n': n, 'mean': statistics.fmean(values) if n else None,
            'median': statistics.median(values) if n else None,
            'min': values[0] if n else None, 'max': values[-1] if n else None,
            'p95': values[min(n - 1, math.ceil(.95 * n) - 1)] if n else None,
            'stdev': statistics.stdev(values) if n > 1 else None}


def analyze_experiment(attempts, questions, labels, old_ids=(), seed=42, resamples=10000, summary_methods=None,
                       coverage_exclusions=None):
    """Analyze validated, exact-text-bound exploratory labels, never zero-filling gaps.

    Gold questions own strata. Small fixtures/partial populations are supported but
    cannot satisfy the fixed 200/40 design or produce complete=True.
    """
    frozen_exclusions = load_coverage_exclusions()
    if coverage_exclusions is not None and coverage_exclusions != frozen_exclusions:
        raise ValueError('Unbound or changed coverage exclusions')
    coverage_exclusions = frozen_exclusions
    questions, attempts, labels, old_ids = list(questions), list(attempts), list(labels), list(old_ids)
    if len({q['question_id'] for q in questions}) != len(questions):
        raise ValueError('Duplicate question IDs')
    questions = {q['question_id']: q for q in questions}
    question_types = {qid: q.get('project_type', TYPE_MAP.get(q.get('question_type'), q.get('question_type')))
                      for qid, q in questions.items()}
    if any(kind not in TYPES for kind in question_types.values()):
        raise ValueError('Unknown trusted gold question type')
    if len(set(old_ids)) != len(old_ids) or set(old_ids) - set(questions):
        raise ValueError('Old IDs must be unique subset of main question IDs')
    if len({a['attempt_id'] for a in attempts}) != len(attempts):
        raise ValueError('Duplicate attempt IDs')
    slots = set()
    by_id = {a['attempt_id']: a for a in attempts}
    for attempt in attempts:
        qid, purpose, system = attempt['question_id'], attempt['purpose'], attempt['system']
        if qid not in questions or system not in ('bm25', 'vector', 'graph-local', 'graph-global'):
            raise ValueError('Unknown question/system in attempt')
        if attempt['status'] not in ('success', 'failed'):
            raise ValueError('Unknown attempt status')
        for key in ('project_type', 'question_type'):
            if key in attempt and attempt[key] not in (question_types[qid], questions[qid].get('question_type')):
                raise ValueError('Attempt stratum differs from trusted gold')
        k, depth, repeat = attempt['k'], attempt['depth'], attempt['repeat']
        valid = (purpose in ('main', 'smoke') and (k, depth, repeat) == (10, 1, 1) or
                 purpose == 'timing' and (k, depth) == (10, 1) and repeat in (1, 2, 3) and qid in old_ids or
                 purpose == 'ablations' and repeat == 1 and qid in old_ids and
                 ((k in (3, 5) and depth == 1) or (system == 'graph-local' and (k, depth) == (10, 2))))
        slot = (purpose, system, k, depth, repeat, qid)
        if not valid or slot in slots or attempt['cell_id'] != f'{system}_k{k}_depth{depth}':
            raise ValueError('Unexpected or duplicate experiment slot')
        slots.add(slot)
    fact_labels = {}
    for row in labels:
        if row['attempt_id'] not in by_id:
            raise ValueError('Label has unknown attempt ID')
        attempt = by_id[row['attempt_id']]
        qid, task = row['question_id'], row['task']
        if qid != attempt['question_id'] or task not in ('answer', 'context'):
            raise ValueError('Swapped question ID or unknown label task')
        facts = questions[qid].get('answer_facts', questions[qid].get('gold_facts', []))
        if row['fact_id'] not in {f'fact_{i:03}' for i in range(1, len(facts) + 1)}:
            raise ValueError('Unknown gold fact ID')
        value = row['label']
        if not (type(value) is int and value in (0, 1) or value == 'needs_review' and type(value) is str):
            raise ValueError('Label must be integer 0/1 or needs_review, never bool')
        if row.get('label_source') != 'exploratory_llm' or row.get('human_gate_passed', False):
            raise ValueError('This run is exploratory LLM-only, not a passed human gate')
        text = attempt.get('answer') if task == 'answer' else attempt.get('context', attempt.get('context_text'))
        candidate_hash = row.get('candidate_sha256', row.get('answer_sha256' if task == 'answer' else 'context_sha256'))
        if not isinstance(text, str) or candidate_hash != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError('Label candidate hash missing or changed')
        question = questions[qid]
        reference = question.get('gold_answer', question.get('reference_answer'))
        if (not isinstance(question.get('question'), str) or not isinstance(reference, str) or
                not isinstance(facts, list) or not facts or any(not isinstance(fact, str) or not fact.strip() for fact in facts)):
            raise ValueError('Full question/reference/gold facts required to bind imported labels')
        payload = {'question': question['question'], 'reference_answer': reference,
                   ('candidate_answer' if task == 'answer' else 'supplied_context'): text,
                   'facts': [{'fact_id': f'fact_{i:03}', 'fact': fact} for i, fact in enumerate(facts, 1)]}
        if row.get('input_sha256') != review_digest(payload):
            raise ValueError('Full review input hash missing or changed')
        if task == 'context':
            quote, start, end = (row.get(key) for key in ('quote', 'start', 'end'))
            if value == 1:
                if (not isinstance(quote, str) or not quote or type(start) is not int or type(end) is not int or
                        not 0 <= start < end <= len(text) or text[start:end] != quote):
                    raise ValueError('Positive context support requires exact quote and integer Unicode offsets')
            elif any(value is not None for value in (quote, start, end)):
                raise ValueError('Nonpositive context labels must not carry supporting quotation/offsets')
        elif any(key in row for key in ('quote', 'start', 'end')):
            raise ValueError('Answer labels must not carry context quotation/offsets')
        key = (row['attempt_id'], task, row['fact_id'])
        if key in fact_labels:
            raise ValueError('Duplicate label slot')
        fact_labels[key] = value
    per_answer = []
    for attempt in attempts:
        if attempt['purpose'] not in ('main', 'ablations'):
            continue
        qid = attempt['question_id']
        facts = questions[qid].get('answer_facts', questions[qid].get('gold_facts', []))
        def label_counts(task):
            task_values = [fact_labels.get((attempt['attempt_id'], task, f'fact_{i:03}'))
                           for i in range(1, len(facts) + 1)]
            counts = {'expected': len(facts), 'resolved': sum(type(v) is int and v in (0, 1) for v in task_values),
                      'needs_review': task_values.count('needs_review'), 'missing': task_values.count(None)}
            fraction = (sum(task_values) / len(facts) if facts and counts['resolved'] == len(facts)
                        and attempt['status'] == 'success' else None)
            return counts, fraction
        answer_counts, score = label_counts('answer')
        context_counts, support = label_counts('context')
        supplied = set(attempt.get('final_source_document_ids', []))
        coverage = score_coverage(qid, questions[qid].get('expected_doc_ids', []), sorted(supplied), coverage_exclusions)
        if attempt['status'] != 'success':
            coverage.update(coverage=None, full_coverage=None, coverage_na_reason='Failed run; no valid final context')
        document_coverage = coverage['coverage']
        per_answer.append({'attempt_id': attempt['attempt_id'], 'question_id': qid,
                           'system': attempt['system'], 'cell_id': attempt['cell_id'],
                           'purpose': attempt['purpose'], 'question_type': question_types[qid],
                           'answer_correctness': score, 'fully_correct': float(score == 1) if score is not None else None,
                           'supporting_document_coverage': document_coverage,
                           'coverage_na_reason': coverage['coverage_na_reason'],
                           'supporting_document_full_coverage': coverage['full_coverage'],
                           'supporting_fact_coverage': support if attempt['purpose'] == 'main' else None,
                           'supporting_fact_coverage_status': 'scored' if support is not None else 'unresolved' if attempt['purpose'] == 'main' else 'N/A: ablation contexts not task-scored',
                           'answer_labels': answer_counts, 'context_labels': context_counts if attempt['purpose'] == 'main' else None,
                           'status': attempt['status'], 'capped': attempt.get('capped', False),
                           'context_tokens': attempt.get('context_tokens'),
                           'packed_item_count': attempt.get('packed_item_count', len(attempt['evidence']) if 'evidence' in attempt else None),
                           'supplied_source_count': len(supplied),
                           'prompt_tokens': attempt.get('generation_metrics', {}).get('prompt_tokens', attempt.get('generation_metrics', {}).get('prompt_eval_count')),
                           'completion_tokens': attempt.get('generation_metrics', {}).get('completion_tokens', attempt.get('generation_metrics', {}).get('eval_count'))})
    systems = ('bm25', 'vector', 'graph-local', 'graph-global')
    main_cells = [f'{system}_k10_depth1' for system in systems]
    ablation_cells = [f'{system}_k{k}_depth1' for k in (3, 5) for system in systems] + ['graph-local_k10_depth2']
    old_ids = set(old_ids)
    populations = {'all': set(questions), 'old40': old_ids, 'new160': set(questions) - old_ids}
    metrics = ('answer_correctness', 'fully_correct', 'supporting_document_coverage', 'supporting_fact_coverage')
    kinds = ['all'] + sorted(set(question_types.values()))
    summaries, paired, cache = [], [], {}

    def ci(a, b, expected):
        key = (tuple(sorted(a.items())), tuple(sorted(b.items())))
        if key not in cache:
            cache[key] = stratified_paired_ci(a, b, question_types, seed=seed, resamples=resamples)
        result = {**cache[key], 'expected_n': len(expected), 'expected_question_ids': sorted(expected)}
        result['missing_question_ids'] = sorted(expected - set(result['question_ids']))
        result['population_complete'] = not result['missing_question_ids']
        return result

    def metric_ci(a, b, metric, ids):
        excluded = {}
        if metric == 'supporting_document_coverage':
            excluded = {qid: score_coverage(qid, questions[qid].get('expected_doc_ids', []), [], coverage_exclusions)['coverage_na_reason']
                        for qid in ids}
            excluded = {qid: reason for qid, reason in excluded.items() if reason is not None}
        applicable = ids - excluded.keys()
        result = ci({qid: value for qid, value in a.items() if qid in applicable},
                    {qid: value for qid, value in b.items() if qid in applicable}, applicable)
        result.update(excluded_question_ids=sorted(excluded), excluded_reasons=dict(sorted(excluded.items())))
        return result

    def scores(cell, metric, ids):
        return {r['question_id']: r[metric] for r in per_answer if r['cell_id'] == cell and
                r['question_id'] in ids and r[metric] is not None}

    for purpose, cells in [('main', main_cells), ('ablations', ablation_cells)]:
        for cell in cells:
            system = cell.split('_k')[0]
            for split, population in populations.items():
                if purpose == 'ablations' and split == 'new160':
                    continue
                for kind in kinds:
                    ids = {qid for qid in population if kind == 'all' or question_types[qid] == kind}
                    if purpose == 'ablations':
                        ids &= old_ids
                    rows = [r for r in per_answer if r['cell_id'] == cell and r['question_id'] in ids]
                    fact_count = lambda qid: len(questions[qid].get('answer_facts', questions[qid].get('gold_facts', [])))
                    observed_ids = {r['question_id'] for r in rows}
                    summary = {'purpose': purpose, 'cell_id': cell, 'system': system, 'split': split,
                               'question_type': kind, 'expected_answers': len(ids), 'observed_answers': len(rows),
                               'expected_gold_fact_slots': sum(fact_count(qid) for qid in ids),
                               'unobserved_gold_fact_slots': sum(fact_count(qid) for qid in ids - observed_ids),
                               'failed_attempt_fact_slots': sum(fact_count(r['question_id']) for r in rows if r['status'] != 'success'),
                               'failures': sum(r['status'] != 'success' for r in rows),
                               'capped_answers': sum(r['capped'] for r in rows)}
                    for metric in metrics:
                        values = scores(cell, metric, ids)
                        summary[metric] = (None if purpose == 'ablations' and metric == 'supporting_fact_coverage'
                                           else metric_ci(values, dict.fromkeys(values, 0), metric, ids))
                    for task in ('answer', 'context'):
                        summary[task + '_labels'] = ({key: sum(r[task + '_labels'][key] for r in rows)
                            for key in ('expected', 'resolved', 'needs_review', 'missing')}
                            if purpose == 'main' or task == 'answer' else None)
                    summary['context_size'] = {key: describe(r[key] for r in rows if r['status'] == 'success')
                        for key in ('context_tokens', 'packed_item_count', 'supplied_source_count', 'prompt_tokens', 'completion_tokens')}
                    summaries.append(summary)
    comparisons = [(a, b, 'main') for i, a in enumerate(main_cells) for b in main_cells[i + 1:]]
    comparisons += [(cell, f'{cell.split("_k")[0]}_k10_depth1', 'ablation_minus_main_old40') for cell in ablation_cells]
    for a, b, purpose in comparisons:
        for split, population in populations.items():
            if purpose != 'main' and split != 'old40':
                continue
            for kind in kinds:
                ids = {qid for qid in population if kind == 'all' or question_types[qid] == kind}
                row = {'a': a, 'b': b, 'comparison': purpose, 'split': split, 'question_type': kind}
                for metric in metrics:
                    row[metric] = (None if purpose != 'main' and metric == 'supporting_fact_coverage'
                                   else metric_ci(scores(a, metric, ids), scores(b, metric, ids), metric, ids))
                paired.append(row)
    expected_counts = {'main': 4 * len(questions), 'ablations': 9 * len(old_ids), 'timing': 12 * len(old_ids)}
    attempt_counts = {}
    for purpose, expected in expected_counts.items():
        rows = [a for a in attempts if a['purpose'] == purpose]
        attempt_counts[purpose] = {'expected': expected, 'observed': len(rows),
                                  'successful': sum(a['status'] == 'success' for a in rows),
                                  'failed': sum(a['status'] != 'success' for a in rows),
                                  'missing': expected - len(rows)}
    timing = []
    time_keys = ('retrieval_seconds', 'packing_seconds', 'generation_seconds', 'total_query_seconds',
                 'elapsed_seconds', 'query_embedding_amortized_seconds')
    for system in systems:
        rows = [a for a in attempts if a['purpose'] == 'timing' and a['system'] == system]
        if not rows:
            continue
        timing.append({'system': system, 'expected_records': 3 * len(old_ids), 'observed_records': len(rows),
                       'failed_records': sum(a['status'] != 'success' for a in rows),
                       **{key: describe(a.get(key) for a in rows if a['status'] == 'success') for key in time_keys},
                       'repeat_counts': dict(Counter(a['repeat'] for a in rows)),
                       'per_question': [{'question_id': qid, 'observed_repeats': sum(a['question_id'] == qid for a in rows),
                                         **{key: describe(a.get(key) for a in rows if a['question_id'] == qid and
                                             a['status'] == 'success') for key in time_keys}} for qid in sorted(old_ids)],
                       'quality_observations': 0,
                       'policy': 'Three fresh timing repeats; never reused as independent quality observations.',
                       'vector_encoding_note': 'retrieval_seconds includes amortized query encoding; reported separately when recorded. Shared/precomputed embeddings are not fresh per-query model latency.'})
    query_diagnostics = []
    summary_methods = summary_methods or {}
    for purpose in ('smoke', 'main', 'ablations', 'timing'):
        for system in systems:
            rows = [a for a in attempts if a['purpose'] == purpose and a['system'] == system]
            if not rows:
                continue
            item_kinds, methods, source_counts, link_methods = Counter(), Counter(), Counter(), Counter()
            linked_observed, linked_empty, packed_observed = 0, 0, 0
            for attempt in rows:
                if 'evidence' in attempt:
                    packed_observed += 1
                    items = attempt['evidence']
                    for item in items:
                        kind = 'summary_claim' if 'community_id' in item else 'source_chunk'
                        item_kinds[kind] += 1
                        if kind == 'summary_claim':
                            methods[summary_methods.get(item['community_id'], 'unknown')] += 1
                    sources = {doc for item in items for doc in item.get('source_document_ids',
                                [item['source_document_id']] if 'source_document_id' in item else [])}
                    source_counts[len(sources)] += 1
                trace = attempt.get('retrieval', {})
                if 'linked_entities' in trace:
                    linked_observed += 1
                    linked_empty += not trace['linked_entities']
                    link_methods.update(seed.get('method', 'unknown') for seed in trace['linked_entities'])
            query_diagnostics.append({'purpose': purpose, 'system': system, 'attempts': len(rows),
                'packed_records_observed': packed_observed, 'packed_records_missing': len(rows) - packed_observed,
                'packed_item_kinds': dict(item_kinds), 'packed_summary_methods': dict(methods),
                'packed_source_count_distribution': {str(k): v for k, v in sorted(source_counts.items())},
                'linked_entities_observed': linked_observed, 'empty_linked_entities': linked_empty,
                'empty_linked_entity_fraction': linked_empty / linked_observed if linked_observed else None,
                'linked_entity_methods': dict(link_methods),
                'linker_limitations': 'Exact normalized alias/token overlap, bounded seeds/neighborhood; no coreference/semantic linker recall validation.',
                'evidence_scope': 'Only actual packed attempt.evidence; retrieval.evidence is not counted.'})
    main_type_counts = Counter(question_types.values())
    old_type_counts = Counter(question_types[qid] for qid in old_ids)
    frozen_design_satisfied = (main_type_counts == Counter(dict.fromkeys(TYPES, 50)) and
                               old_type_counts == Counter(dict.fromkeys(TYPES, 10)))
    population = {'main_questions': len(questions), 'old_questions': len(old_ids),
                  'new_questions': len(questions) - len(old_ids), 'main_type_counts': dict(main_type_counts),
                  'old_type_counts': dict(old_type_counts), 'frozen_design_satisfied': frozen_design_satisfied}
    complete = (frozen_design_satisfied and all(c['missing'] == 0 and c['failed'] == 0 for c in attempt_counts.values()) and
                all(r['answer_correctness'] is not None and
                    (r['purpose'] != 'main' or r['supporting_fact_coverage'] is not None) for r in per_answer))
    return {'per_answer': per_answer, 'summaries': summaries, 'paired': paired, 'complete': complete,
            'attempt_counts': attempt_counts, 'label_source': 'exploratory_llm', 'human_gate_passed': False,
            'bootstrap': {'seed': seed, 'resamples': resamples, 'unit': 'question', 'stratified': True},
            'population_ids': {k: sorted(v) for k, v in populations.items()}, 'timing': timing,
            'query_diagnostics': query_diagnostics, 'population': population,
            'validation_status': 'LLM-only exploratory; no human/validated automation gates passed',
            'coverage_exclusions': {qid: value for qid, value in coverage_exclusions.items() if qid in questions},
            'coverage_exclusions_sha256': COVERAGE_EXCLUSIONS_SHA256}



def stratified_paired_ci(a, b, question_types, seed=42, resamples=10000):
    """Percentile CI for mean(a-b); each draw shares IDs and preserves strata sizes.

    Missing scores are absent, never zeros. The estimand for partial data is the
    available paired subset, not the missing benchmark population.
    """
    if type(resamples) is not int or resamples < 1:
        raise ValueError('resamples must be a positive integer')
    for values in (a, b):
        for qid, score in values.items():
            if qid not in question_types or type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError('Scores need known question types and finite numeric values')
    ids = sorted(set(a) & set(b))
    groups = defaultdict(list)
    for qid in ids:
        groups[question_types[qid]].append(a[qid] - b[qid])
    strata = {kind: len(values) for kind, values in sorted(groups.items())}
    result = {'estimate': None, 'ci95': None, 'n': len(ids), 'question_ids': ids,
              'n_a': len(a), 'n_b': len(b), 'unpaired_a_ids': sorted(set(a) - set(b)),
              'unpaired_b_ids': sorted(set(b) - set(a)), 'strata': strata,
              'seed': seed, 'resamples': resamples,
              'method': 'paired question-level stratified percentile bootstrap (linear quantiles)'}
    if not ids:
        return result
    rng = random.Random(seed)
    values = [groups[kind] for kind in sorted(groups)]
    draws = sorted(sum(sum(rng.choices(group, k=len(group))) for group in values) / len(ids)
                   for _ in range(resamples))

    def percentile(probability):
        position = (len(draws) - 1) * probability
        low, high = math.floor(position), math.ceil(position)
        return draws[low] + (draws[high] - draws[low]) * (position - low)

    result.update(estimate=sum(a[qid] - b[qid] for qid in ids) / len(ids),
                  ci95=[percentile(.025), percentile(.975)])
    return result
