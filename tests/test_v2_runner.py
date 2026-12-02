"""Public seams (autonomous TDD agreement sent to lead).

Seam             Catches                         Does not establish
plan_schedule    frozen cells/IDs/counts          actual GPU generation
freeze           input binding/output isolation  semantic validity of gold
preflight        fail-closed runtime identities  inference quality
run_cell         receipts/fresh calls/resumption hardware through fake boundary
CLI --dry-run    runnable CPU-only schedule      actual inference
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation_v2 import runner


class RunnerTests(unittest.TestCase):
    def test_schedule_keeps_all_main_ablations_and_fresh_timing(self):
        manifest = {'main_question_ids': ['q%03d' % i for i in range(200)],
                    'old_question_ids': ['q%03d' % i for i in range(40)],
                    'questions': [{'question_id': 'q%03d' % i, 'question_type': 'type%d' % (i % 4)} for i in range(200)]}
        self.assertEqual([len(runner.plan_schedule(manifest, m)) for m in
                          ['smoke', 'main', 'ablations', 'timing']], [16, 800, 360, 480])

    def test_preflight_rejects_wrong_gpu_without_cpu_fallback(self):
        config = json.loads((ROOT / 'configs/remediation_v2.json').read_text())
        settings = config['generation_settings']
        observed = {'gpus': [{'name': 'NVIDIA GeForce RTX 4090', 'uuid': 'wrong'}],
                    'server_version': '0.18.0', 'model': {'name': 'qwen2.5:3b',
                    'digest': settings['server_model_digest'],
                    'details': {'quantization_level': 'Q4_K_M'}}}
        with self.assertRaisesRegex(ValueError, 'GPU'):
            runner.preflight(config, probe=lambda _: observed)

    def execution_fixture(self):
        config = json.loads((ROOT / 'configs/remediation_v2.json').read_text())
        manifest = {'inputs_manifest_sha256': 'frozen', 'corpus': {},
                    'questions': [{'question_id': 'q1', 'question': 'Question?',
                    'question_type': 'single-fact', 'project_type': 'single-fact', 'fold': 'fold_a'}]}
        schedule = [{'attempt_id': 'main/bm25_k10_depth1/repeat_1/q1', 'question_id': 'q1',
                     'system': 'bm25', 'purpose': 'main', 'cell_id': 'bm25_k10_depth1',
                     'k': 10, 'depth': 1, 'repeat': 1}]
        class Generator:
            settings = config['generation_settings']
            identity = {'backend': 'test-boundary'}
            def count_tokens(self, text):
                return len(text.split())
            def generate(self, question, context):
                return {'answer': 'Answer [c1]', 'metrics': {'completion_tokens': 384,
                        'finish_reason': 'length', 'gpu_residency': {'size': 10, 'size_vram': 10,
                        'digest': config['generation_settings']['server_model_digest']}}}
        class Retriever:
            def retrieve_with_trace(self, question, k):
                return {'latency_seconds': 0.1, 'evidence': [{'text': 'Exact evidence',
                        'source_links': [{'chunk_id': 'c1', 'source_document_id': 'd1'}]}]}
        return config, manifest, schedule, Generator, Retriever

    def test_execution_saves_exact_context_and_output_cap(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        base = ROOT / 'data/remediation_v2'
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            receipt = runner.run_attempts(config, manifest, schedule, Path(tmp), {'c1': 'd1'},
                        adapter_factory=lambda _: Generator(), retriever_factory=lambda *args: Retriever())
            paths = list((Path(tmp) / 'attempts').rglob('*.json'))
            rows = [json.loads(p.read_text()) for p in paths]
            self.assertEqual((receipt['complete'], receipt['saved_attempts'],
                              [(r['context'], r['capped'], r['final_source_document_ids']) for r in rows]),
                             (True, 1, [('[c1]\nExact evidence', True, ['d1'])]))

    def test_nonfinite_execution_cap_is_rejected(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        base = ROOT / 'data/remediation_v2'
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            with self.assertRaisesRegex(ValueError, 'caps'):
                runner.run_attempts(config, manifest, schedule, Path(tmp), {'c1': 'd1'},
                        adapter_factory=lambda _: Generator(), retriever_factory=lambda *args: Retriever(),
                        max_seconds=float('nan'))

    def test_wrong_runtime_model_and_quantization_fail_closed(self):
        config = json.loads((ROOT / 'configs/remediation_v2.json').read_text())
        observed = {'gpus': [{'name': config['expected_gpu'], 'uuid': 'gpu'}],
                    'server_version': '0.18.0', 'model': {'name': 'qwen2.5:3b',
                    'digest': config['generation_settings']['server_model_digest'],
                    'details': {'quantization_level': 'Q4_K_M'}}}
        self.assertTrue(runner.preflight(config, probe=lambda _: observed)['verified'])
        for key, value in [('server_version', '0.17.0'), ('model', None), ('gpus', [])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.preflight(config, probe=lambda _: {**observed, key: value})
        changed = copy.deepcopy(observed)
        changed['model']['details']['quantization_level'] = 'Q8_0'
        with self.assertRaisesRegex(ValueError, 'quantization'):
            runner.preflight(config, probe=lambda _: changed)
        changed['model']['digest'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'digest'):
            runner.preflight(config, probe=lambda _: changed)

    def test_output_never_overlaps_original_or_index_assets(self):
        config = json.loads((ROOT / 'configs/remediation_v2.json').read_text())
        for output in ['data/packages/graph_results_15000/results', 'reports/final',
                       'data/remediation_v2', 'data/remediation_v2/indexes/bm25',
                       'data/remediation_v2/execution/../../packages/graph_results_15000']:
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, 'Unsafe output'):
                runner.validate_output(output, config)

    def test_partial_run_explicitly_resumes_without_rewriting_saved_attempt(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        manifest['questions'].append({**manifest['questions'][0], 'question_id': 'q2'})
        schedule.append({**schedule[0], 'question_id': 'q2',
                         'attempt_id': 'main/bm25_k10_depth1/repeat_1/q2'})
        with tempfile.TemporaryDirectory(dir=ROOT / 'data/remediation_v2') as tmp:
            arguments = dict(adapter_factory=lambda _: Generator(),
                             retriever_factory=lambda *args: Retriever())
            first = runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'},
                                        max_attempts=1, **arguments)
            saved_path = Path(tmp) / 'attempts/main/bm25_k10_depth1/repeat_1/q1.json'
            original = saved_path.read_bytes()
            second = runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'}, **arguments)
            self.assertEqual((first['complete'], first['stop_reason'], len(first['pending_attempt_ids']),
                              second['complete'], second['fresh_attempts'], second['resumed_attempts'],
                              original == saved_path.read_bytes()), (False, 'max_attempts', 1, True, 1, 1, True))

    def test_changed_saved_answer_is_rejected_before_resume(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        with tempfile.TemporaryDirectory(dir=ROOT / 'data/remediation_v2') as tmp:
            arguments = dict(adapter_factory=lambda _: Generator(),
                             retriever_factory=lambda *args: Retriever())
            runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'}, **arguments)
            path = next((Path(tmp) / 'attempts').rglob('*.json'))
            changed = json.loads(path.read_text())
            changed['answer'] = 'Different answer'
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'answer hash'):
                runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'}, **arguments)

    def test_timing_refuses_cached_skip_even_in_matching_output(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        schedule[0]['purpose'] = 'timing'
        schedule[0]['attempt_id'] = 'timing/bm25_k10_depth1/repeat_1/q1'
        with tempfile.TemporaryDirectory(dir=ROOT / 'data/remediation_v2') as tmp:
            arguments = dict(adapter_factory=lambda _: Generator(),
                             retriever_factory=lambda *args: Retriever())
            runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'}, **arguments)
            with self.assertRaisesRegex(ValueError, 'Fresh timing'):
                runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'}, **arguments)

    def test_generation_failure_is_saved_not_fabricated_as_answer(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        class FailingGenerator(Generator):
            def generate(self, question, context):
                if question == 'Question?':
                    raise TimeoutError('model timeout')
                return super().generate(question, context)
        with tempfile.TemporaryDirectory(dir=ROOT / 'data/remediation_v2') as tmp:
            result = runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'},
                    adapter_factory=lambda _: FailingGenerator(), retriever_factory=lambda *args: Retriever())
            row = json.loads(next((Path(tmp) / 'attempts').rglob('*.json')).read_text())
            self.assertEqual((result['complete'], result['all_answers_successful'], result['failed'],
                              row['status'], row['answer'], row['error']),
                             (True, False, 1, 'failed', None, 'TimeoutError: model timeout'))

    def test_dry_run_is_read_only_and_never_calls_models_or_network(self):
        import contextlib
        import importlib.util
        import io
        from unittest.mock import patch
        spec = importlib.util.spec_from_file_location('run_submission_v2_cli', ROOT / 'scripts/run_submission_v2.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        stream = io.StringIO()
        with patch('urllib.request.urlopen', side_effect=AssertionError('network forbidden')), \
             patch('subprocess.run', side_effect=AssertionError('runtime forbidden')), \
             patch.dict(sys.modules, {'torch': None, 'transformers': None}), contextlib.redirect_stdout(stream):
            exit_code = cli.main(['--config', str(ROOT / 'configs/remediation_v2.json'), '--dry-run'])
        report = json.loads(stream.getvalue())
        self.assertEqual((exit_code, report['model_calls'], report['network_calls'], report['planned_attempts']),
                         (0, 0, 0, {'smoke': 16, 'main': 800, 'ablations': 360, 'timing': 480}))

    def test_duplicate_missing_or_swapped_frozen_ids_are_rejected(self):
        config = json.loads((ROOT / 'configs/remediation_v2.json').read_text())
        main = json.loads((ROOT / config['questions_manifest']).read_text())
        old = json.loads((ROOT / config['old_questions_manifest']).read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'selection.json'
            changed = copy.deepcopy(main)
            changed['folds']['fold_a'][0] = changed['folds']['fold_a'][1]
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, '200 distinct'):
                runner.freeze({**config, 'questions_manifest': str(path)})
            changed = copy.deepcopy(old)
            changed['preliminary_question_ids'][0] = 'not_main'
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'subset'):
                runner.freeze({**config, 'old_questions_manifest': str(path)})
            changed = copy.deepcopy(main)
            a, b = changed['folds']['fold_a'], changed['folds']['fold_b']
            a[0], b[0] = b[0], a[0]
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'swapped'):
                runner.freeze({**config, 'questions_manifest': str(path)})

    def test_changed_main_manifest_development_contract_is_rejected(self):
        config = json.loads((ROOT / 'configs/remediation_v2.json').read_text())
        main = json.loads((ROOT / config['questions_manifest']).read_text())
        main['development_ids'][0] = 'different_development'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'selection.json'
            path.write_text(json.dumps(main))
            with self.assertRaisesRegex(ValueError, 'Frozen main'):
                runner.freeze({**config, 'questions_manifest': str(path)})

    def test_balanced_reselected_old40_is_rejected(self):
        config = json.loads((ROOT / 'configs/remediation_v2.json').read_text())
        old = json.loads((ROOT / config['old_questions_manifest']).read_text())
        labels = []
        for fold in ['fold_a', 'fold_b']:
            path = ROOT / config['bundle'] / 'questions' / (fold + '.labels.jsonl')
            labels += [json.loads(line) for line in path.read_text().splitlines()]
        old_set = set(old['preliminary_question_ids'])
        first = old['preliminary_question_ids'][0]
        kind = next(q['question_type'] for q in labels if q['question_id'] == first)
        replacement = next(q['question_id'] for q in labels if q['question_type'] == kind and q['question_id'] not in old_set)
        old['preliminary_question_ids'][0] = replacement
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'selection.json'
            path.write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError, 'Original old40'):
                runner.freeze({**config, 'old_questions_manifest': str(path)})

    def test_rehashed_question_metadata_cannot_change_stratum_on_resume(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        with tempfile.TemporaryDirectory(dir=ROOT / 'data/remediation_v2') as tmp:
            result = runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'},
                    adapter_factory=lambda _: Generator(), retriever_factory=lambda *args: Retriever())
            row = json.loads(next((Path(tmp) / 'attempts').rglob('*.json')).read_text())
            row['question_type'] = 'corpus-global'
            row['attempt_sha256'] = runner.digest({k: v for k, v in row.items() if k != 'attempt_sha256'})
            with self.assertRaisesRegex(ValueError, 'metadata'):
                runner.validate_attempt(row, schedule[0], manifest, result['run_config_sha256'])

    def test_resumed_invocations_preserve_each_actual_warmup(self):
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        manifest['questions'].append({**manifest['questions'][0], 'question_id': 'q2'})
        schedule.append({**schedule[0], 'question_id': 'q2', 'attempt_id': 'main/bm25_k10_depth1/repeat_1/q2'})
        with tempfile.TemporaryDirectory(dir=ROOT / 'data/remediation_v2') as tmp:
            arguments = dict(adapter_factory=lambda _: Generator(), retriever_factory=lambda *args: Retriever())
            runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'}, max_attempts=1, **arguments)
            runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'}, **arguments)
            warmups = list((Path(tmp) / 'receipts/main/warmups').glob('*.json'))
            self.assertEqual(len(warmups), 2)

    def test_all_failed_smoke_returns_nonzero_exit_status(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('run_submission_v2_exit', ROOT / 'scripts/run_submission_v2.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        receipt = {'complete': True, 'all_answers_successful': False}
        self.assertNotEqual(cli.exit_status(receipt, 'smoke'), 0)

    def test_failed_generation_keeps_wall_time_in_query_cost(self):
        import itertools
        from unittest.mock import patch
        config, manifest, schedule, Generator, Retriever = self.execution_fixture()
        class FailingGenerator(Generator):
            def generate(self, question, context):
                if question == 'Question?':
                    raise TimeoutError('model timeout')
                return super().generate(question, context)
        with tempfile.TemporaryDirectory(dir=ROOT / 'data/remediation_v2') as tmp:
            with patch('time.perf_counter', side_effect=itertools.count(0.0, 1.0)):
                runner.run_attempts(config, manifest, schedule, tmp, {'c1': 'd1'},
                        adapter_factory=lambda _: FailingGenerator(), retriever_factory=lambda *args: Retriever())
            row = json.loads(next((Path(tmp) / 'attempts').rglob('*.json')).read_text())
            self.assertEqual(row.get('generation_seconds'), 1.0)


if __name__ == '__main__':
    unittest.main()
