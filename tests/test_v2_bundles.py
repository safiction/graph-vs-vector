"""Private bundle public trust-boundary regression tests; no GPU/network."""
import copy
import subprocess
import stat
import zipfile
import warnings
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation_v2 import bundles
from evaluation_v2.runner import plan_schedule, text_hash
from baseline_rag.common import digest


class BundleTests(unittest.TestCase):
    def test_exports_only_explicit_whitelist_with_exact_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'answers.json').write_bytes(b'[]')
            (root / 'secret.txt').write_bytes(b'private')
            out = root / 'bundle.zip'
            receipt = bundles.export_bundle(root, {'answers.json': 'answers'}, out)
            self.assertTrue(out.is_file(), 'Export must create the private archive')
            self.assertEqual(receipt['files'], {'answers.json': {
                'role': 'answers', 'size': 2,
                'sha256': '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'}})

    def test_execution_rejects_label_and_coordinator_map_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'labels.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'role|private'):
                bundles.export_bundle(root, {'labels.json': 'labels'}, root / 'bad.zip',
                                      kind='private_execution')
            self.assertFalse((root / 'bad.zip').exists())

    def test_import_roundtrip_publishes_exact_new_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'answers.json').write_bytes(b'[]')
            receipt = bundles.export_bundle(root, {'answers.json': 'answers'}, root / 'bundle.zip')
            destination = root / 'new'
            bundles.import_bundle(root / 'bundle.zip', destination, receipt)
            self.assertTrue((destination / 'answers.json').is_file(), 'Verified files must be imported')
            self.assertEqual((destination / 'answers.json').read_bytes(), b'[]')

    def test_unsafe_archives_leave_no_partial_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'answers.json').write_bytes(b'[]')
            receipt = bundles.export_bundle(root, {'answers.json': 'answers'}, root / 'good.zip')
            cases = ('traversal', 'absolute', 'backslash', 'duplicate', 'symlink', 'special',
                     'corruption', 'changed_receipt', 'unexpected', 'missing', 'zipbomb', 'oversize')
            for case in cases:
                with self.subTest(case=case):
                    path, target = root / (case + '.zip'), root / (case + '-output')
                    info = zipfile.ZipInfo('answers.json')
                    payload, index = b'[]', copy.deepcopy(receipt)
                    extra, kwargs = None, {}
                    if case == 'traversal': info.filename = '../escape'
                    if case == 'absolute': info.filename = '/tmp/escape'
                    if case == 'backslash': info.filename = '..\\escape'
                    if case == 'symlink': info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    if case == 'special': info.external_attr = (stat.S_IFIFO | 0o600) << 16
                    if case == 'corruption': payload = b'{}'
                    if case == 'changed_receipt': index['files']['answers.json']['sha256'] = '0' * 64
                    if case == 'unexpected': extra = 'secrets.txt'
                    if case == 'zipbomb':
                        payload = b'x' * 100000
                        info.compress_type = zipfile.ZIP_DEFLATED
                    if case == 'oversize': kwargs['max_file_bytes'] = 1
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        with zipfile.ZipFile(path, 'w') as archive:
                            archive.writestr(bundles.INDEX, json.dumps(index))
                            if case != 'missing': archive.writestr(info, payload)
                            if case == 'duplicate': archive.writestr('answers.json', payload)
                            if extra: archive.writestr(extra, 'secret')
                    with self.assertRaises(ValueError):
                        bundles.import_bundle(path, target, receipt, **kwargs)
                    self.assertFalse(target.exists())
                    self.assertEqual(list(root.glob('.bundle-import-*')), [])

    def test_export_refuses_unsafe_source_paths_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'file').write_text('secret')
            (root / 'link').symlink_to(root / 'file')
            for name in ('../file', '/absolute', 'a/../file', 'a//file', 'a\\file', 'link'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    bundles.export_bundle(root, {name: 'answers'}, root / 'bad.zip')
            self.assertFalse((root / 'bad.zip').exists())

    def test_import_never_overwrites_existing_or_symlink_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'answers.json').write_bytes(b'[]')
            receipt = bundles.export_bundle(root, {'answers.json': 'answers'}, root / 'good.zip')
            existing = root / 'existing'
            existing.mkdir()
            (existing / 'sentinel').write_text('keep')
            (root / 'link').symlink_to(existing, target_is_directory=True)
            for target in (existing, root / 'link' / 'new'):
                with self.assertRaises(ValueError):
                    bundles.import_bundle(root / 'good.zip', target, receipt)
            self.assertEqual((existing / 'sentinel').read_text(), 'keep')
            self.assertFalse((existing / 'new').exists())

    def test_coordinator_maps_only_enter_coordinator_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'map.json').write_text('{}')
            for kind in ('private_execution', 'private_review', 'private_audit'):
                with self.assertRaisesRegex(ValueError, 'role'):
                    bundles.export_bundle(root, {'map.json': 'coordinator_map'}, root / 'bad.zip', kind)
            result = bundles.export_bundle(root, {'map.json': 'coordinator_map'}, root / 'map.zip',
                                           'private_review_coordinator')
            self.assertTrue(result['local_only'])

    def return_fixture(self, root, change=None, undersized=False):
        types = ('single-fact', 'multi-hop', 'corpus-global', 'fuzzy')
        questions = [{'question_id': f'q{kind}_{number:02}', 'question': f'Q{kind}_{number}?',
                      'question_type': kind, 'question_sha256': text_hash(f'Q{kind}_{number}?')}
                     for kind in types for number in range(50)]
        if undersized: questions = questions[:1]
        old = [q['question_id'] for q in questions if int(q['question_id'].rsplit('_', 1)[1]) < 10]
        manifest = {'config': {}, 'config_sha256': digest({}),
                    'main_question_ids': sorted(q['question_id'] for q in questions),
                    'old_question_ids': sorted(old), 'questions': questions}
        manifest['inputs_manifest_sha256'] = digest(manifest)
        mode = 'main' if undersized else 'smoke'
        schedule = plan_schedule(manifest, mode)
        run_config = {'purpose': mode, 'inputs_manifest_sha256': manifest['inputs_manifest_sha256'],
                      'config_sha256': manifest['config_sha256'], 'schedule_sha256': digest(schedule)}
        whitelist, rows = {}, []
        for slot in schedule:
            question = next(q for q in questions if q['question_id'] == slot['question_id'])
            row = {**slot, **question, 'status': 'success', 'answer': 'A',
                   'context': 'Evidence', 'context_text': 'Evidence', 'answer_sha256': text_hash('A'),
                   'context_sha256': text_hash('Evidence'),
                   'inputs_manifest_sha256': manifest['inputs_manifest_sha256'],
                   'run_config_sha256': digest(run_config)}
            row['attempt_sha256'] = digest(row)
            rows.append(row)
        if change: change(rows)
        for number, row in enumerate(rows):
            # Duplicate IDs remain separate files to exercise exact path rejection.
            name = 'attempts/' + row['attempt_id'] + '.json'
            if name in whitelist: name = f'attempts/duplicate_{number}.json'
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(row))
            whitelist[name] = 'attempts'
        receipt = bundles.export_bundle(root, whitelist, root / 'return.zip', 'private_return')
        expected = {'inputs_manifest': manifest, 'mode': mode, 'run_config': run_config,
                    'bundle_receipt': receipt}
        return root / 'return.zip', expected

    def test_return_requires_complete_exact_bound_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, expected = self.return_fixture(Path(tmp))
            verified = bundles.import_remote_return(archive, expected)
            self.assertEqual(len(verified.attempts), 16, 'All smoke16 expected slots must be returned')
            self.assertEqual(verified.purpose, 'smoke')

    def test_disguised_labels_cannot_enter_query_generator_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'queries.jsonl').write_text(json.dumps({'question_id': 'q1', 'question': 'Q?',
                                                         'gold_facts': ['secret']}) + '\n')
            with self.assertRaisesRegex(ValueError, 'query|scoring'):
                bundles.export_bundle(root, {'queries.jsonl': 'queries'}, root / 'bad.zip',
                                      'private_execution')
            self.assertFalse((root / 'bad.zip').exists())

    def test_altered_missing_duplicate_and_mixed_returns_are_rejected(self):
        changes = {
            'missing': lambda rows: rows.pop(),
            'duplicate': lambda rows: rows.append(copy.deepcopy(rows[0])),
            'question': lambda rows: rows[0].update(question_id='other'),
            'cell': lambda rows: rows[0].update(cell_id='vector_k3_depth1'),
            'runtime': lambda rows: rows[0].update(run_config_sha256='0' * 64),
            'inputs': lambda rows: rows[0].update(inputs_manifest_sha256='0' * 64),
            'answer': lambda rows: rows[0].update(answer='changed'),
            'context': lambda rows: rows[0].update(context='changed', context_text='changed'),
            'rowhash': lambda rows: rows[0].update(capped=True),
            'type': lambda rows: rows[0].update(question_type='other'),
            'boolean': lambda rows: rows[0].update(repeat=True),
        }
        for case, change in changes.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                archive, expected = self.return_fixture(Path(tmp), change)
                with self.assertRaises(ValueError):
                    bundles.import_remote_return(archive, expected)

    def test_cli_local_export_and_import_roundtrip(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/package_submission_v2.py'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'answers.json').write_text('[]')
            (root / 'whitelist.json').write_text('{"answers.json": "answers"}')
            commands = [
                ['export', '--root', str(root), '--whitelist', str(root / 'whitelist.json'),
                 '--kind', 'private_audit', '--output', str(root / 'bundle.zip'),
                 '--receipt', str(root / 'receipt.json')],
                ['import', '--bundle', str(root / 'bundle.zip'), '--receipt', str(root / 'receipt.json'),
                 '--destination', str(root / 'new')],
            ]
            for command in commands:
                result = subprocess.run([sys.executable, str(script), *command], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(json.loads(result.stdout)['local_only'])
            self.assertEqual((root / 'new/answers.json').read_text(), '[]')
            repeated = subprocess.run([sys.executable, str(script), *commands[1]], capture_output=True, text=True)
            self.assertEqual(repeated.returncode, 2)

    def test_return_rejects_self_consistent_undersized_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, expected = self.return_fixture(Path(tmp), undersized=True)
            with self.assertRaisesRegex(ValueError, '200|40|strat'):
                bundles.import_remote_return(archive, expected)

    def test_return_rejects_invalid_200_40_strata_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, expected = self.return_fixture(Path(tmp))
            mutations = {
                'duplicate_main': lambda m: m['main_question_ids'].__setitem__(0, m['main_question_ids'][1]),
                'duplicate_old': lambda m: m['old_question_ids'].__setitem__(0, m['old_question_ids'][1]),
                'outside_old': lambda m: m['old_question_ids'].__setitem__(0, 'not-main'),
                'wrong_old_count': lambda m: m['old_question_ids'].pop(),
                'wrong_main_strata': lambda m: m['questions'][0].update(question_type='fuzzy'),
                'wrong_old_strata': lambda m: m.update(old_question_ids=m['main_question_ids'][:40]),
            }
            for case, mutation in mutations.items():
                with self.subTest(case=case):
                    changed = copy.deepcopy(expected)
                    mutation(changed['inputs_manifest'])
                    with self.assertRaisesRegex(ValueError, '200|40|strat'):
                        bundles.import_remote_return(archive, changed)


if __name__ == '__main__':
    unittest.main()
