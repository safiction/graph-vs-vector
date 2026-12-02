"""Question-level v2 inference and missingness regression checks."""
import sys
import hashlib
import copy
import json
import tempfile
import subprocess
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation_v2.analysis import stratified_paired_ci, analyze_experiment
from baseline_rag.corpus import TYPE_MAP
from baseline_rag.common import digest
from evaluation_v2.reviews import digest as review_digest


def bind_fixture_labels(attempts, questions, labels):
    """Build valid receipt fixtures using the separately frozen review-payload contract."""
    for question in questions:
        question.setdefault('question', 'Fixture question?')
        question.setdefault('gold_answer', 'Fixture reference')
    by_question = {q['question_id']: q for q in questions}
    by_attempt = {a['attempt_id']: a for a in attempts}
    result = []
    for row in labels:
        question, attempt = by_question[row['question_id']], by_attempt[row['attempt_id']]
        field = 'candidate_answer' if row['task'] == 'answer' else 'supplied_context'
        payload = {'question': question['question'], 'reference_answer': question['gold_answer'],
                   field: attempt['answer' if row['task'] == 'answer' else 'context'],
                   'facts': [{'fact_id': f'fact_{i:03}', 'fact': fact}
                             for i, fact in enumerate(question['answer_facts'], 1)]}
        result.append({**row, 'input_sha256': review_digest(payload)})
    return result


class AnalysisTests(unittest.TestCase):
    def test_bootstrap_keeps_strata_and_pairs_on_identical_question_ids(self):
        actual = stratified_paired_ci({'a': 1., 'b': 0., 'c': 1.},
                                     {'a': 0., 'b': 1., 'c': 0.},
                                     {'a': 'one', 'b': 'one', 'c': 'two'})
        self.assertEqual((actual.get('estimate'), actual.get('ci95'), actual.get('n'),
                          actual.get('strata'), actual.get('resamples')),
                         (1 / 3, [-1 / 3, 1.], 3, {'one': 2, 'two': 1}, 10000))

    def test_answer_correctness_is_macro_question_mean_not_pooled_fact_accuracy(self):
        questions = [{'question_id': 'q1', 'project_type': 'single-fact', 'answer_facts': ['f1', 'f2'],
                      'expected_doc_ids': ['d1']},
                     {'question_id': 'q2', 'project_type': 'fuzzy', 'answer_facts': ['f1'],
                      'expected_doc_ids': ['d2']}]
        attempts = [{'attempt_id': qid, 'question_id': qid, 'system': 'bm25', 'purpose': 'main',
                     'cell_id': 'bm25_k10_depth1', 'k': 10, 'depth': 1, 'repeat': 1,
                     'status': 'success', 'answer': 'saved', 'context': 'source',
                     'final_source_document_ids': [doc]} for qid, doc in [('q1', 'd1'), ('q2', 'd2')]]
        labels = [{'attempt_id': qid, 'question_id': qid, 'task': 'answer', 'fact_id': fact,
                   'label': label, 'label_source': 'exploratory_llm',
                   'candidate_sha256': hashlib.sha256(b'saved').hexdigest()}
                  for qid, fact, label in [('q1', 'fact_001', 1), ('q1', 'fact_002', 0), ('q2', 'fact_001', 1)]]
        result = analyze_experiment(attempts, questions, bind_fixture_labels(attempts, questions, labels))
        rows = [row for row in result['summaries'] if row['system'] == 'bm25' and
                row['split'] == 'all' and row['question_type'] == 'all']
        observed = rows[0]['answer_correctness']['estimate'] if rows else None
        self.assertEqual(observed, .75)

    def test_missing_answer_labels_never_become_zero_or_document_coverage_fact_support(self):
        questions = [{'question_id': 'q', 'project_type': 'single-fact', 'answer_facts': ['a', 'b'],
                      'expected_doc_ids': ['d']}]
        attempts = [{'attempt_id': 'a', 'question_id': 'q', 'system': 'bm25', 'purpose': 'main',
                     'cell_id': 'bm25_k10_depth1', 'k': 10, 'depth': 1, 'repeat': 1,
                     'status': 'success', 'answer': 'text', 'context': 'unrelated',
                     'final_source_document_ids': ['d'], 'capped': True}]
        labels = [{'attempt_id': 'a', 'question_id': 'q', 'task': 'answer', 'fact_id': f'fact_{i:03}',
                   'label': value, 'label_source': 'exploratory_llm',
                   'candidate_sha256': hashlib.sha256(b'text').hexdigest()}
                  for i, value in enumerate([1, 'needs_review'], 1)]
        result = analyze_experiment(attempts, questions, bind_fixture_labels(attempts, questions, labels), old_ids=['q'])
        row = result['per_answer'][0]
        self.assertEqual((row.get('answer_correctness'), row.get('fully_correct'),
                          row.get('supporting_document_coverage'), row.get('supporting_fact_coverage'),
                          row.get('answer_labels'), row.get('context_labels'), result.get('complete')),
                         (None, None, 1., None,
                          {'expected': 2, 'resolved': 1, 'needs_review': 1, 'missing': 0},
                          {'expected': 2, 'resolved': 0, 'needs_review': 0, 'missing': 2}, False))

    def test_complete_main_alone_is_partial_schedule_with_paired_old_new_denominators(self):
        questions = [{'question_id': 'q', 'project_type': 'single-fact', 'answer_facts': ['a'],
                      'expected_doc_ids': ['d']}]
        attempts = [{'attempt_id': system, 'question_id': 'q', 'system': system, 'purpose': 'main',
                     'cell_id': f'{system}_k10_depth1', 'k': 10, 'depth': 1, 'repeat': 1,
                     'status': 'success', 'answer': 'answer', 'context': 'context',
                     'final_source_document_ids': ['d']}
                    for system in ('bm25', 'vector', 'graph-local', 'graph-global')]
        labels = [{'attempt_id': a['attempt_id'], 'question_id': 'q', 'task': task,
                   'fact_id': 'fact_001', 'label': int(a['system'] == 'bm25'), 'label_source': 'exploratory_llm',
                   'candidate_sha256': hashlib.sha256(task.encode() if task == 'context' else b'answer').hexdigest(),
                   **({'quote': 'context', 'start': 0, 'end': 7} if task == 'context' and a['system'] == 'bm25' else {})}
                  for a in attempts for task in ('answer', 'context')]
        result = analyze_experiment(attempts, questions, bind_fixture_labels(attempts, questions, labels), old_ids=['q'])
        pairs = [row for row in result['paired'] if row['a'] == 'bm25_k10_depth1' and
                 row['b'] == 'vector_k10_depth1' and row['split'] == 'old40' and row['question_type'] == 'all']
        observed_pair = pairs[0]['answer_correctness'] if pairs else {}
        self.assertEqual((result.get('complete'), result.get('attempt_counts'),
                          observed_pair.get('estimate'), observed_pair.get('question_ids'),
                          result.get('label_source'), result.get('human_gate_passed')),
                         (False, {'main': {'expected': 4, 'observed': 4, 'successful': 4, 'failed': 0, 'missing': 0},
                                  'ablations': {'expected': 9, 'observed': 0, 'successful': 0, 'failed': 0, 'missing': 9},
                                  'timing': {'expected': 12, 'observed': 0, 'successful': 0, 'failed': 0, 'missing': 12}},
                          1., ['q'], 'exploratory_llm', False))

    def test_rejects_duplicate_swapped_unbound_and_malformed_scoring_inputs(self):
        question = {'question_id': 'q', 'project_type': 'single-fact', 'answer_facts': ['a'], 'expected_doc_ids': ['d']}
        attempt = {'attempt_id': 'a', 'question_id': 'q', 'system': 'bm25', 'purpose': 'main',
                   'cell_id': 'bm25_k10_depth1', 'k': 10, 'depth': 1, 'repeat': 1,
                   'status': 'success', 'answer': 'answer', 'context': 'context'}
        label = {'attempt_id': 'a', 'question_id': 'q', 'task': 'answer', 'fact_id': 'fact_001',
                 'label': 1, 'label_source': 'exploratory_llm',
                 'candidate_sha256': hashlib.sha256(b'answer').hexdigest()}
        label = bind_fixture_labels([attempt], [question], [label])[0]
        cases = [([question, question], [attempt], [label]),
                 ([question], [attempt, attempt], [label]),
                 ([question], [attempt], [label, label]),
                 ([question], [attempt], [{**label, 'question_id': 'swapped'}]),
                 ([question], [attempt], [{**label, 'candidate_sha256': 'stale'}]),
                 ([question], [attempt], [{k: v for k, v in label.items() if k != 'candidate_sha256'}]),
                 ([question], [attempt], [{**label, 'label': True}]),
                 ([question], [attempt], [{**label, 'fact_id': 'fact_099'}]),
                 ([question], [{**attempt, 'project_type': 'fuzzy'}], [label]),
                 ([question], [{**attempt, 'k': 5}], [label])]
        for index, (questions, attempts, labels) in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                analyze_experiment(copy.deepcopy(attempts), copy.deepcopy(questions), copy.deepcopy(labels))

    def test_context_size_and_fresh_timing_repeat_variability_are_not_extra_quality_answers(self):
        questions = [{'question_id': 'q', 'project_type': 'single-fact', 'answer_facts': ['a'],
                      'expected_doc_ids': ['d']}]
        base = {'question_id': 'q', 'system': 'vector', 'cell_id': 'vector_k10_depth1',
                'k': 10, 'depth': 1, 'status': 'success', 'answer': 'answer', 'context': 'context',
                'final_source_document_ids': ['d', 'x', 'y'], 'context_tokens': 8, 'packed_item_count': 2,
                'generation_metrics': {'prompt_tokens': 10, 'completion_tokens': 2}}
        attempts = [{**base, 'attempt_id': 'main', 'purpose': 'main', 'repeat': 1}]
        attempts += [{**base, 'attempt_id': f't{i}', 'purpose': 'timing', 'repeat': i,
                      'retrieval_seconds': .1, 'packing_seconds': .1, 'generation_seconds': i - .2,
                      'total_query_seconds': float(i), 'query_embedding_cache': 'precomputed'} for i in (1, 2, 3)]
        result = analyze_experiment(attempts, questions, [], old_ids=['q'])
        summaries = [r for r in result['summaries'] if r['cell_id'] == 'vector_k10_depth1' and
                     r['split'] == 'all' and r['question_type'] == 'all']
        timing = next(iter(result.get('timing', [])), {})
        size = summaries[0].get('context_size', {})
        self.assertEqual((len(result['per_answer']), size.get('context_tokens', {}).get('mean'),
                          size.get('packed_item_count', {}).get('mean'),
                          size.get('supplied_source_count', {}).get('mean'),
                          timing.get('total_query_seconds', {}).get('mean'), timing.get('observed_records'),
                          timing.get('per_question', [{}])[0].get('total_query_seconds', {}).get('stdev')),
                         (1, 8., 2., 3., 2., 3, 1.))

    def test_graph_query_diagnostics_count_packed_evidence_not_retrieved_candidates(self):
        questions = [{'question_id': 'q', 'project_type': 'single-fact', 'answer_facts': ['a']}]
        base = {'question_id': 'q', 'purpose': 'main', 'k': 10, 'depth': 1, 'repeat': 1,
                'status': 'success', 'answer': 'a', 'context': 'c'}
        kept = {'id': 'co1::claim::0', 'community_id': 'co1', 'source_document_ids': ['d']}
        attempts = [{**base, 'attempt_id': 'g', 'system': 'graph-global', 'cell_id': 'graph-global_k10_depth1',
                     'evidence': [kept], 'retrieval': {'evidence': [kept, {'id': 'discarded'}]}},
                    {**base, 'attempt_id': 'l', 'system': 'graph-local', 'cell_id': 'graph-local_k10_depth1',
                     'evidence': [], 'retrieval': {'linked_entities': [], 'evidence': []}}]
        result = analyze_experiment(attempts, questions, [])
        diagnostics = {row['system']: row for row in result.get('query_diagnostics', [])}
        self.assertEqual((diagnostics.get('graph-global', {}).get('packed_item_kinds'),
                          diagnostics.get('graph-global', {}).get('packed_source_count_distribution'),
                          diagnostics.get('graph-local', {}).get('empty_linked_entity_fraction')),
                         ({'summary_claim': 1}, {'1': 1}, 1.))

    def test_cpu_cli_replays_partial_frozen_population_and_matches_exact_bytes(self):
        root = Path(__file__).resolve().parents[1]
        question_paths = [root / f'data/packages/graph_results_15000/corpus/questions/{fold}.labels.jsonl'
                          for fold in ('fold_a', 'fold_b')]
        gold = [json.loads(line) for path in question_paths for line in path.read_text().splitlines()]
        old_ids = json.loads((root / 'manifests/baseline_evaluation.json').read_text())['preliminary_question_ids']
        metadata = [{'question_id': q['question_id'], 'question': q['question'],
                     'question_type': TYPE_MAP[q['question_type']], 'project_type': TYPE_MAP[q['question_type']],
                     'question_sha256': hashlib.sha256(q['question'].encode()).hexdigest()} for q in gold]
        manifest = {'main_question_ids': sorted(q['question_id'] for q in gold),
                    'old_question_ids': old_ids, 'questions': metadata}
        manifest['inputs_manifest_sha256'] = digest(manifest)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            manifest_path, attempts_path = work / 'manifest.json', work / 'attempts.json'
            manifest_path.write_text(json.dumps(manifest))
            attempts_path.write_text('[]')
            command = [sys.executable, str(root / 'scripts/analyze_submission_v2.py'),
                       '--attempts', str(attempts_path), '--manifest', str(manifest_path)]
            for path in question_paths:
                command += ['--questions', str(path)]
            first = subprocess.run(command + ['--output', str(work / 'one')], text=True, capture_output=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            result = json.loads((work / 'one/analysis.json').read_text())
            replay = subprocess.run(command + ['--output', str(work / 'two'), '--check', str(work / 'one/analysis.json')],
                                    text=True, capture_output=True)
            self.assertEqual((result.get('population', {}).get('frozen_design_satisfied'),
                              result['complete'], result['attempt_counts']['main']['missing'],
                              replay.returncode, 'MATCH analysis.json' in replay.stdout),
                             (True, False, 800, 0, True))
            changed_gold = [json.loads(line) for line in question_paths[0].read_text().splitlines()]
            changed_gold[0]['answer_facts'][0] = 'Changed fact with unchanged question text'
            changed_path = work / 'fold_a.labels.jsonl'
            changed_path.write_text(''.join(json.dumps(q) + '\n' for q in changed_gold))
            changed_command = [str(changed_path) if value == str(question_paths[0]) else value for value in command]
            changed = subprocess.run(changed_command + ['--output', str(work / 'changed')], text=True, capture_output=True)
            self.assertNotEqual(changed.returncode, 0, 'Changed fact text must not reuse existing labels')
            bm25 = next(row for row in result['summaries'] if row['cell_id'] == 'bm25_k10_depth1' and
                        row['split'] == 'all' and row['question_type'] == 'all')
            self.assertEqual((bm25['answer_correctness']['expected_n'],
                              bm25['supporting_document_coverage']['expected_n'],
                              bm25['supporting_document_coverage']['excluded_question_ids'],
                              result['inputs']['coverage_exclusions_sha256']),
                             (200, 189, ['qst_0413'] + [f'qst_{i:04}' for i in range(471, 481)],
                              '0e66857ca774060c6d432f6e24dd1a9ab74680df7b110736cf4c228afc315fa3'))
            changed_exclusions = work / 'coverage_exclusions.json'
            changed_exclusions.write_text('{}')
            excluded_run = subprocess.run(command + ['--coverage-exclusions', str(changed_exclusions),
                                          '--output', str(work / 'changed-exclusions')], text=True, capture_output=True)
            self.assertNotEqual(excluded_run.returncode, 0, 'Coverage exclusions must remain hash-bound')

    def test_every_label_binds_full_canonical_review_payload_not_only_candidate(self):
        question = {'question_id': 'q', 'project_type': 'single-fact', 'question': 'Which?',
                    'gold_answer': 'A and B', 'answer_facts': ['A', 'B']}
        attempt = {'attempt_id': 'a', 'question_id': 'q', 'system': 'bm25', 'purpose': 'main',
                   'cell_id': 'bm25_k10_depth1', 'k': 10, 'depth': 1, 'repeat': 1,
                   'status': 'success', 'answer': 'A and B', 'context': 'A and B'}
        payload = {'question': 'Which?', 'reference_answer': 'A and B', 'candidate_answer': 'A and B',
                   'facts': [{'fact_id': 'fact_001', 'fact': 'A'}, {'fact_id': 'fact_002', 'fact': 'B'}]}
        labels = [{'attempt_id': 'a', 'question_id': 'q', 'task': 'answer', 'fact_id': f'fact_{i:03}',
                   'label': 1, 'label_source': 'exploratory_llm', 'candidate_sha256': hashlib.sha256(b'A and B').hexdigest(),
                   'input_sha256': review_digest(payload)} for i in (1, 2)]
        self.assertEqual(analyze_experiment([attempt], [question], labels)['per_answer'][0]['answer_correctness'], 1.)
        cases = [([{**question, 'question': 'Changed?'}], labels),
                 ([{**question, 'gold_answer': 'Changed reference'}], labels),
                 ([{**question, 'answer_facts': ['Changed A', 'B']}], labels),
                 ([{**question, 'answer_facts': ['A', 'Changed B']}], labels),
                 ([question], [{**labels[0], 'input_sha256': 'stale'}, labels[1]]),
                 ([question], [labels[0], {k: v for k, v in labels[1].items() if k != 'input_sha256'}])]
        for number, (questions, rows) in enumerate(cases):
            with self.subTest(case=number), self.assertRaises(ValueError):
                analyze_experiment([attempt], questions, rows)

    def test_positive_context_replay_requires_exact_unicode_quote_offsets_and_no_bool_offsets(self):
        question = {'question_id': 'q', 'project_type': 'single-fact', 'question': 'Which?',
                    'gold_answer': 'A', 'answer_facts': ['A']}
        attempt = {'attempt_id': 'a', 'question_id': 'q', 'system': 'bm25', 'purpose': 'main',
                   'cell_id': 'bm25_k10_depth1', 'k': 10, 'depth': 1, 'repeat': 1,
                   'status': 'success', 'answer': 'A', 'context': '😀 A and B'}
        payload = {'question': 'Which?', 'reference_answer': 'A', 'supplied_context': '😀 A and B',
                   'facts': [{'fact_id': 'fact_001', 'fact': 'A'}]}
        label = {'attempt_id': 'a', 'question_id': 'q', 'task': 'context', 'fact_id': 'fact_001',
                 'label': 1, 'label_source': 'exploratory_llm',
                 'candidate_sha256': hashlib.sha256('😀 A and B'.encode()).hexdigest(),
                 'input_sha256': review_digest(payload), 'quote': 'A', 'start': 2, 'end': 3}
        self.assertEqual(analyze_experiment([attempt], [question], [label])['per_answer'][0]['supporting_fact_coverage'], 1.)
        cases = [{k: v for k, v in label.items() if k not in ('quote', 'start', 'end')},
                 {**label, 'start': True}, {**label, 'end': True}, {**label, 'quote': 'B'},
                 {**label, 'start': -1}, {**label, 'end': 99}, {**label, 'end': 2},
                 {**label, 'quote': ''}, {**label, 'label': 0}, {**label, 'label': 'needs_review'}]
        for number, row in enumerate(cases):
            with self.subTest(case=number), self.assertRaises(ValueError):
                analyze_experiment([attempt], [question], [row])

    def test_ambiguous_gold_document_id_is_coverage_na_but_retains_correctness_and_denominators(self):
        questions = [{'question_id': qid, 'project_type': 'single-fact', 'answer_facts': ['A'],
                      'expected_doc_ids': ['d', 'd'] if qid == 'qst_0413' else ['d']}
                     for qid in ('qst_0413', 'normal')]
        attempts = [{'attempt_id': q['question_id'], 'question_id': q['question_id'], 'system': 'bm25', 'purpose': 'main',
                     'cell_id': 'bm25_k10_depth1', 'k': 10, 'depth': 1, 'repeat': 1, 'status': 'success',
                     'answer': 'A', 'context': 'A', 'final_source_document_ids': ['d']} for q in questions]
        labels = [{'attempt_id': q['question_id'], 'question_id': q['question_id'], 'task': 'answer',
                   'fact_id': 'fact_001', 'label': 1, 'label_source': 'exploratory_llm',
                   'candidate_sha256': hashlib.sha256(b'A').hexdigest()} for q in questions]
        result = analyze_experiment(attempts, questions, bind_fixture_labels(attempts, questions, labels))
        row = next(row for row in result['per_answer'] if row['question_id'] == 'qst_0413')
        summary = next(row for row in result['summaries'] if row['cell_id'] == 'bm25_k10_depth1' and
                       row['split'] == 'all' and row['question_type'] == 'all')
        coverage = summary['supporting_document_coverage']
        self.assertEqual((row['supporting_document_coverage'], row['answer_correctness'],
                          'Two different source documents' in (row.get('coverage_na_reason') or ''),
                          summary['answer_correctness']['n'], coverage['n'], coverage['expected_n'],
                          coverage.get('excluded_question_ids')),
                         (None, 1., True, 2, 1, 1, ['qst_0413']))


if __name__ == '__main__':
    unittest.main()
