"""Filesystem CLI tests; synthetic fixtures are not evaluation results."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/export_v2_tables.py'


class TableTests(unittest.TestCase):
    def test_exports_reproducible_aggregate_tables_without_zero_filling_na(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metric = {'estimate': .5, 'ci95': [.25, .75], 'n': 1, 'expected_n': 2,
                      'population_complete': False, 'excluded_question_ids': ['private-id']}
            summary = {'purpose': 'main', 'cell_id': 'bm25_k10_depth1', 'system': 'bm25',
                       'split': 'all', 'question_type': 'all', 'expected_answers': 3, 'observed_answers': 3,
                       'answer_correctness': metric, 'fully_correct': {**metric, 'estimate': 0.0, 'ci95': [0.0, 0.0]},
                       'supporting_document_coverage': metric, 'supporting_fact_coverage': None}
            pair = {'a': 'a', 'b': 'b', 'comparison': 'main', 'split': 'all', 'question_type': 'all',
                    'answer_correctness': {**metric, 'estimate': -.125}}
            timing = {'system': 'bm25', 'expected_records': 120, 'observed_records': 120, 'failed_records': 0,
                      'total_query_seconds': {'n': 120, 'mean': 1.25, 'median': 1.0, 'min': .5, 'max': 2.0, 'p95': 1.9, 'stdev': .2}}
            payload = {'complete': False, 'label_source': 'exploratory_llm', 'human_gate_passed': False,
                       'summaries': [summary], 'paired': [pair], 'timing': [timing]}
            source = root / 'analysis.json'; source.write_text(json.dumps(payload))
            snapshots = []
            for name in ('first', 'second'):
                target = root / name
                result = subprocess.run([sys.executable, str(SCRIPT), '--analysis', str(source), '--output', str(target)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                with (target / 'metrics.csv').open() as handle:
                    rows = list(csv.DictReader(handle))
                actual = next(r for r in rows if r['metric'] == 'answer_correctness')
                self.assertEqual((actual['estimate'], actual['n'], actual['expected_n'], actual['excluded_n']), ('0.5', '1', '2', '1'))
                absent = next(r for r in rows if r['metric'] == 'supporting_fact_coverage')
                self.assertEqual((absent['estimate'], absent['n']), ('NA', 'NA'))
                self.assertEqual(next(r for r in rows if r['metric'] == 'fully_correct')['estimate'], '0.0')
                with (target / 'paired.csv').open() as handle:
                    self.assertEqual(next(csv.DictReader(handle))['estimate'], '-0.125')
                with (target / 'timing.csv').open() as handle:
                    self.assertEqual(next(csv.DictReader(handle))['mean'], '1.25')
                self.assertNotIn('private-id', (target / 'metrics.csv').read_text())
                self.assertEqual(actual['analysis_complete'], 'False')
                snapshots.append({p.name: p.read_bytes() for p in target.iterdir()})
            self.assertEqual(*snapshots)
            before = (root / 'first/metrics.csv').read_bytes()
            rerun = subprocess.run([sys.executable, str(SCRIPT), '--analysis', str(source), '--output', str(root / 'first')], capture_output=True, text=True)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertEqual((root / 'first/metrics.csv').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
