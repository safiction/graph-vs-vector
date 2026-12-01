"""Format already verified v2 analysis into NEW aggregate CSVs; no scoring or inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation_v2.bundles import _new_output, _publish_directory

METRICS = ('answer_correctness', 'fully_correct', 'supporting_document_coverage', 'supporting_fact_coverage')
CI_KEYS = ('estimate', 'ci95_low', 'ci95_high', 'n', 'expected_n', 'population_complete', 'excluded_n')


def export_tables(source, output):
    """Preserve N/A, denominators and LLM-only status; atomically publish no raw texts/IDs."""
    raw = Path(source).read_bytes()
    data = json.loads(raw)
    if data['label_source'] != 'exploratory_llm' or data['human_gate_passed'] is not False:
        raise ValueError('Only explicitly exploratory LLM v2 analysis is supported')
    output = _new_output(output)
    if any(output.is_relative_to(ROOT / p) for p in ('reports/final', 'data/packages', 'data/archive')):
        raise ValueError('Protected v1 output path')
    meta = {'analysis_complete': data['complete'], 'label_source': data['label_source'], 'human_gate_passed': False}

    def expand(rows, base):
        result = []
        for row in rows:
            for metric in METRICS:
                value = row.get(metric)
                ci = value.get('ci95') if value else None
                fields = {key: value.get(key) if value else None for key in ('estimate', 'n', 'expected_n', 'population_complete')}
                fields.update(ci95_low=ci[0] if ci else None, ci95_high=ci[1] if ci else None,
                              excluded_n=len(value.get('excluded_question_ids', [])) if value else None)
                result.append({**{key: row[key] for key in base}, 'metric': metric, **fields, **meta})
        return result

    summary_keys = ('purpose', 'cell_id', 'system', 'split', 'question_type', 'expected_answers', 'observed_answers')
    paired_keys = ('a', 'b', 'comparison', 'split', 'question_type')
    timing_keys = ('system', 'expected_records', 'observed_records', 'failed_records')
    descriptions = ('n', 'mean', 'median', 'min', 'max', 'p95', 'stdev')
    timing = [{**{k: row[k] for k in timing_keys}, 'metric': key, **{k: value.get(k) for k in descriptions}, **meta}
              for row in data['timing'] for key, value in row.items()
              if key in ('retrieval_seconds', 'packing_seconds', 'generation_seconds', 'total_query_seconds', 'elapsed_seconds', 'query_embedding_amortized_seconds')]
    tables = [('metrics.csv', (*summary_keys, 'metric', *CI_KEYS, *meta), expand(data['summaries'], summary_keys)),
              ('paired.csv', (*paired_keys, 'metric', *CI_KEYS, *meta), expand(data['paired'], paired_keys)),
              ('timing.csv', (*timing_keys, 'metric', *descriptions, *meta), timing)]
    stage = Path(tempfile.mkdtemp(prefix='.v2-tables-', dir=output.parent))
    try:
        for name, columns, rows in tables:
            with (stage / name).open('x', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, lineterminator='\n')
                writer.writeheader()
                writer.writerows({k: 'NA' if row.get(k) is None else row[k] for k in columns} for row in rows)
        receipt = {'analysis_sha256': hashlib.sha256(raw).hexdigest(), **meta,
                   'files': {name: hashlib.sha256((stage / name).read_bytes()).hexdigest() for name, _, _ in tables}}
        (stage / 'tables_manifest.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
        _publish_directory(stage, output)
        return receipt
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(export_tables(args.analysis, args.output), sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
