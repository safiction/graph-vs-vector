import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation_v2 import reviews


class ReviewsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.questions = [{'question_id': 'q1', 'question': 'What?', 'project_type': 'fuzzy',
                           'gold_answer': 'Red.', 'answer_facts': ['It is red.', 'Do not claim blue.']}]
        self.attempts = [{'attempt_id': 'main/bm25/q1', 'question_id': 'q1', 'status': 'success',
                          'answer': 'Red.', 'context': 'Color: red.', 'retriever': 'bm25',
                          'old_label': 0}]

    def tearDown(self):
        self.temp.cleanup()

    def export(self, task='answer', name='bundle', **kwargs):
        return reviews.export_reviews(self.attempts, self.questions, task, self.root / name, **kwargs)

    def test_exports_blinded_batches_with_all_facts_and_distinct_tasks(self):
        self.export()
        self.assertTrue((self.root / 'bundle/packets/batch_0001.json').is_file(), 'export must create a blinded batch')
        packet = json.loads((self.root / 'bundle/packets/batch_0001.json').read_text())
        self.export('context', 'contexts')
        context = json.loads((self.root / 'contexts/packets/batch_0001.json').read_text())
        item = packet['items'][0]
        self.assertEqual((item['candidate_answer'], [f['fact_id'] for f in item['facts']],
                          'context' in item, 'retriever' in item, 'question_id' in item,
                          item['anonymous_id'] != context['items'][0]['anonymous_id'],
                          'candidate_answer' in context['items'][0]),
                         ('Red.', ['fact_001', 'fact_002'], False, False, False, True, False))

    def test_rejects_missing_duplicate_swapped_changed_and_malformed_responses(self):
        self.export()
        packet = json.loads((self.root / 'bundle/packets/batch_0001.json').read_text())
        template = json.loads((self.root / 'bundle/response_templates/batch_0001.json').read_text())
        for fact in template['items'][0]['facts']:
            fact.update(label=1, rationale='The answer explicitly supports the fact.')
        variants = []
        for value in (True, 1.0, '1', None, 2):
            bad = copy.deepcopy(template)
            bad['items'][0]['facts'][0]['label'] = value
            variants.append(bad)
        for field, value in [('anonymous_id', 'swapped'), ('input_sha256', 'changed')]:
            bad = copy.deepcopy(template)
            bad['items'][0][field] = value
            variants.append(bad)
        bad = copy.deepcopy(template)
        bad['items'][0]['facts'].pop()
        variants.append(bad)
        bad = copy.deepcopy(template)
        bad['items'].append(copy.deepcopy(bad['items'][0]))
        variants.append(bad)
        bad = copy.deepcopy(template)
        bad['protocol']['task'] = 'context'
        variants.append(bad)
        for bad in variants:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reviews.validate_reviews(packet, bad)

    def test_import_accounts_missing_slots_and_records_exploratory_provenance(self):
        self.export()
        result = reviews.import_reviews(self.root / 'bundle', [], self.root / 'imported', 'grader-1', 'session-1')
        self.assertEqual((result.get('missing_slots'), result.get('human_gate_passed'), result.get('label_source')),
                         (2, False, 'exploratory_llm'))

    def test_reference_v2_retains_parent_and_exploratory_changes_without_overwriting(self):
        parent = self.root / 'v1.jsonl'
        parent.write_text(json.dumps({'anonymous_answer_id': 'a', 'fact_id': 'fact_001', 'label': 0,
                                      'question': 'Q?', 'reference_answer': 'R', 'candidate_answer': 'A', 'fact': 'F'}) + '\n')
        original = parent.read_bytes()
        input_hash = reviews.digest({'question': 'Q?', 'reference_answer': 'R', 'candidate_answer': 'A',
                                     'facts': [{'fact_id': 'fact_001', 'fact': 'F'}]})
        result = reviews.revise_reference(parent, [{'attempt_id': 'legacy/a', 'fact_id': 'fact_001',
                    'label': 1, 'rationale': 'The prohibition is not asserted.', 'label_source': 'exploratory_llm',
                    'input_sha256': input_hash, 'reviewer_id': 'grader-1', 'session_id': 'session-1'}], self.root / 'v2.json')
        self.assertEqual((parent.read_bytes(), result.get('changes', [{}])[0].get('old_label'),
                          result.get('human_gate_passed')), (original, 0, False))

    def test_context_positive_requires_verbatim_offsets_and_answer_absence_is_separate(self):
        self.export('context')
        packet = json.loads((self.root / 'bundle/packets/batch_0001.json').read_text())
        response = json.loads((self.root / 'bundle/response_templates/batch_0001.json').read_text())
        for f in response['items'][0]['facts']:
            f.update(label=0, rationale='No statement supporting this fact.')
        positive = response['items'][0]['facts'][0]
        positive.update(label=1, rationale='It says red.', quote='red', start=7, end=10)
        self.assertEqual([r['label'] for r in reviews.validate_reviews(packet, response)], [1, 0])
        for change in ({'quote': 'blue'}, {'start': True}, {'quote': None, 'start': None, 'end': None}):
            bad = copy.deepcopy(response)
            bad['items'][0]['facts'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                reviews.validate_reviews(packet, bad)
        self.assertIn('mere absence', (reviews.ROOT / 'docs/v2_judge_context.md').read_text())
        self.assertIn('absence of X can satisfy', (reviews.ROOT / 'docs/v2_judge_answer.md').read_text())

    def test_protocol_settings_and_changed_text_produce_distinct_cache_keys(self):
        self.export()
        identity = copy.deepcopy(reviews.MODEL)
        identity['settings'] = {'decoding': 'another frozen runtime'}
        self.export(name='settings', model_identity=identity)
        self.attempts[0]['answer'] = 'Changed.'
        self.export(name='changed')
        keys = [json.loads((self.root / name / 'private_map.json').read_text())[0]['cache_key']
                for name in ('bundle', 'settings', 'changed')]
        self.assertEqual(len(set(keys)), 3)

    def test_deterministic_audit_selection_uses_old40_only_three_per_type(self):
        questions = [{'question_id': f'{kind}-{i}', 'project_type': kind}
                     for kind in reviews.TYPES for i in range(10)]
        old = [q['question_id'] for q in questions]
        selected = reviews.select_audit_ids(questions, old)
        self.assertEqual(selected, reviews.select_audit_ids(list(reversed(questions)), list(reversed(old))))
        self.assertEqual([sum(q.startswith(kind) for q in selected) for kind in reviews.TYPES], [3, 3, 3, 3])

    def test_import_valid_annotation_and_rejects_changed_private_map(self):
        self.export()
        response = json.loads((self.root / 'bundle/response_templates/batch_0001.json').read_text())
        for f in response['items'][0]['facts']:
            f.update(label=1, rationale='Absence satisfies this prohibition per rubric.')
        result = reviews.import_reviews(self.root / 'bundle', [response], self.root / 'labels', 'grader-1', 'session-1')
        labels = reviews.read_rows(self.root / 'labels/labels.jsonl')
        self.assertEqual((result['annotated_slots'], result['missing_slots'], labels[0]['answer_sha256'],
                          labels[0]['reviewer_id']), (2, 0, reviews.sha256('Red.'), 'grader-1'))
        mapping = json.loads((self.root / 'bundle/private_map.json').read_text())
        mapping[0]['attempt_id'] = 'swapped'
        (self.root / 'bundle/private_map.json').write_text(json.dumps(mapping))
        with self.assertRaises(ValueError):
            reviews.import_reviews(self.root / 'bundle', [response], self.root / 'corrupt', 'grader-1', 'session-1')

    def test_coordinator_registry_rejects_spoofed_reviewer_identity(self):
        self.export()
        response = json.loads((self.root / 'bundle/response_templates/batch_0001.json').read_text())
        for f in response['items'][0]['facts']:
            f.update(label=1, rationale='The fact is satisfied.')
        response.update(reviewer_id='impostor', session_id='session-1')
        registry = {response['batch_id']: {'reviewer_id': 'grader-1', 'session_id': 'session-1'}}
        with self.assertRaises(ValueError):
            reviews.import_reviews(self.root / 'bundle', [response], self.root / 'labels',
                                   'coordinator', 'coordinator-session', registry=registry)

    def test_fact_cannot_override_coordinator_identity_or_protocol(self):
        self.export()
        packet = json.loads((self.root / 'bundle/packets/batch_0001.json').read_text())
        response = json.loads((self.root / 'bundle/response_templates/batch_0001.json').read_text())
        for f in response['items'][0]['facts']:
            f.update(label=1, rationale='The fact is satisfied.')
        for field in ('attempt_id', 'task', 'model', 'input_sha256', 'label_source'):
            bad = copy.deepcopy(response)
            bad['items'][0]['facts'][0][field] = 'spoofed'
            with self.subTest(field=field), self.assertRaises(ValueError):
                reviews.validate_reviews(packet, bad)

    def test_reference_rejects_transferring_changed_text_labels(self):
        parent = self.root / 'parent.jsonl'
        parent.write_text(json.dumps({'anonymous_answer_id': 'a', 'fact_id': 'fact_001', 'label': 0,
                                      'question': 'Q?', 'reference_answer': 'R', 'candidate_answer': 'A', 'fact': 'F'}) + '\n')
        with self.assertRaises(ValueError):
            reviews.revise_reference(parent, [{'attempt_id': 'legacy/a', 'fact_id': 'fact_001', 'label': 1,
                'rationale': 'Satisfied.', 'label_source': 'exploratory_llm', 'input_sha256': 'changed',
                'reviewer_id': 'grader-1', 'session_id': 'session-1'}], self.root / 'v2.json')

    def test_packet_identity_refuses_secrets_in_settings(self):
        identity = copy.deepcopy(reviews.MODEL)
        identity['settings']['api_key'] = 'do-not-export-me'
        with self.assertRaises(ValueError):
            self.export(model_identity=identity)
        self.assertFalse((self.root / 'bundle').exists())

    def test_audit_export_rejects_missing_or_duplicate_system_question_slots(self):
        questions = [{'question_id': f'{kind}-{i}', 'project_type': kind, 'question': 'Q?',
                      'gold_answer': 'R', 'answer_facts': ['F']}
                     for kind in reviews.TYPES for i in range(10)]
        old40 = [q['question_id'] for q in questions]
        ids = reviews.select_audit_ids(questions, old40)
        attempts = [{'attempt_id': f'{s}/{qid}', 'question_id': qid, 'system': s, 'status': 'success',
                     'answer': 'A', 'purpose': 'main', 'k': 10, 'depth': 1, 'repeat': 1}
                    for qid in ids for s in ('bm25', 'vector', 'graph-local', 'graph-global')]
        variants = [[], attempts[:-1], [{**a, 'system': 'bm25'} for a in attempts]]
        for key, value in (('purpose', 'ablations'), ('k', 3), ('depth', 2), ('repeat', 2), ('k', True), ('retriever', 'vector')):
            bad = copy.deepcopy(attempts)
            bad[0][key] = value
            variants.append(bad)
        for i, variant in enumerate(variants):
            with self.subTest(variant=i), self.assertRaises(ValueError):
                reviews.export_reviews(variant, questions, 'answer', self.root / f'audit{i}', old40=old40)

    def test_audit_import_preserves_48_attempt_inventory_and_failed_attempts(self):
        questions = [{'question_id': f'{kind}-{i}', 'project_type': kind, 'question': 'Q?',
                      'gold_answer': 'R', 'answer_facts': ['F']}
                     for kind in reviews.TYPES for i in range(10)]
        old40 = [q['question_id'] for q in questions]
        ids = reviews.select_audit_ids(questions, old40)
        attempts = [{'attempt_id': f'{s}/{qid}', 'question_id': qid, 'system': s, 'status': 'success',
                     'answer': 'A', 'purpose': 'main', 'k': 10, 'depth': 1, 'repeat': 1}
                    for qid in ids for s in ('bm25', 'vector', 'graph-local', 'graph-global')]
        attempts[0].update(status='failed', answer=None, error='runtime failure')
        reviews.export_reviews(attempts, questions, 'answer', self.root / 'audit', old40=old40)
        result = reviews.import_reviews(self.root / 'audit', [], self.root / 'labels', 'grader-1', 'session-1')
        self.assertEqual((result.get('audit_expected_attempts'), result.get('audit_present_attempts'),
                          result.get('missing_slots'), len(result['failed_attempts']), result.get('audit_status')),
                         (48, 48, 47, 1, 'incomplete'))

    def test_protocol_identity_rejects_boolean_numeric_equivalence(self):
        identity = copy.deepcopy(reviews.MODEL)
        identity['settings']['temperature'] = 1
        self.export(model_identity=identity)
        packet = json.loads((self.root / 'bundle/packets/batch_0001.json').read_text())
        response = json.loads((self.root / 'bundle/response_templates/batch_0001.json').read_text())
        for f in response['items'][0]['facts']:
            f.update(label=1, rationale='The fact is satisfied.')
        response['protocol']['settings']['temperature'] = True
        with self.subTest(surface='response'), self.assertRaises(ValueError):
            reviews.validate_reviews(packet, response)
        manifest = json.loads((self.root / 'bundle/manifest.json').read_text())
        manifest['protocol']['settings']['temperature'] = True
        (self.root / 'bundle/manifest.json').write_text(json.dumps(manifest))
        with self.subTest(surface='manifest'), self.assertRaises(ValueError):
            reviews.import_reviews(self.root / 'bundle', [], self.root / 'labels', 'grader-1', 'session-1')


if __name__ == '__main__':
    unittest.main()
