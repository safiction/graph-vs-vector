"""Reproduce CPU-only v2 diagnostics and paired exploratory statistics."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation_v2.diagnostics import graph_diagnostics, sample_graph_audit
from evaluation_v2.analysis import analyze_experiment, load_coverage_exclusions
from evaluation_v2.reviews import read_rows
from evaluation_v2.runner import validate_attempt, plan_schedule
from baseline_rag.common import digest
from baseline_rag.corpus import TYPE_MAP, TYPES
from collections import Counter


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def records(directory, digest=None):
    for path in sorted(Path(directory).glob('*.json')):
        raw = path.read_bytes()
        if digest is not None:
            digest.update(path.name.encode() + b'\0' + hashlib.sha256(raw).digest())
        yield json.loads(raw)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', action='store_true')
    parser.add_argument('--index', type=Path, default=ROOT / 'data/packages/graph_results_15000/results/index.json')
    parser.add_argument('--summaries', type=Path, default=ROOT / 'data/packages/graph_results_15000/results/summaries')
    parser.add_argument('--extraction', type=Path, default=ROOT / 'data/packages/graph_results_15000/results')
    parser.add_argument('--attempts', type=Path)
    parser.add_argument('--questions', type=Path, action='append', default=[])
    parser.add_argument('--labels', type=Path, action='append', default=[])
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--coverage-exclusions', type=Path,
                        default=ROOT / 'data/packages/graph_results_15000/corpus/questions/coverage_exclusions.json')
    parser.add_argument('--check', type=Path, help='Compare reproduced analysis.json byte-for-byte to this frozen analysis')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = (args.output or ROOT / ('data/remediation_v2/diagnostics' if args.diagnostics else 'build/v2')).resolve()
    if (output == ROOT or output in ROOT.parents or
            output.is_relative_to(ROOT / 'data/packages') or output.is_relative_to(ROOT / 'reports/final')):
        parser.error('Choose an output separate from immutable v1 assets')
    if not args.diagnostics:
        if not args.attempts or not args.questions or not args.manifest:
            parser.error('Quality analysis requires --attempts, --questions and --manifest; missing --labels stays unresolved')
        if args.check and args.check.resolve() == output / 'analysis.json':
            parser.error('--check must not point to the new output file')
        manifest = json.loads(args.manifest.read_text())
        if manifest.get('inputs_manifest_sha256') != digest({k: v for k, v in manifest.items() if k != 'inputs_manifest_sha256'}):
            raise ValueError('Input manifest checksum mismatch')
        questions = [row for path in args.questions for row in read_rows(path)]
        ids = [q['question_id'] for q in questions]
        main_ids, old_ids = manifest['main_question_ids'], manifest['old_question_ids']
        if len(set(ids)) != len(ids) or sorted(ids) != sorted(main_ids):
            raise ValueError('Gold questions differ from frozen main IDs')
        canonical = {q['question_id']: TYPE_MAP.get(q.get('question_type'), q.get('project_type', q.get('question_type'))) for q in questions}
        if Counter(canonical.values()) != Counter(dict.fromkeys(TYPES, 50)) or len(set(old_ids)) != 40 or not set(old_ids) <= set(ids):
            raise ValueError('Frozen main200/old40 population or strata mismatch')
        if Counter(canonical[qid] for qid in old_ids) != Counter(dict.fromkeys(TYPES, 10)):
            raise ValueError('Old40 strata must contain ten per type')
        original_selection = json.loads((ROOT / 'manifests/baseline_evaluation.json').read_text())
        original_old_ids = original_selection['preliminary_question_ids']
        expected_gold_hashes = sorted(original_selection['input_sha256'][f'{fold}.labels.jsonl'] for fold in ('fold_a', 'fold_b'))
        if sorted(file_hash(path) for path in args.questions) != expected_gold_hashes:
            raise ValueError('Gold facts/reference bytes differ from immutable frozen label files')
        if sorted(old_ids) != sorted(original_old_ids):
            raise ValueError('Old40 differs from original frozen ablation IDs')
        metadata = {q['question_id']: q for q in manifest['questions']}
        if set(metadata) != set(ids) or len(metadata) != len(manifest['questions']):
            raise ValueError('Frozen question metadata is missing or duplicated')
        for question in questions:
            row = metadata[question['question_id']]
            if (row['question'] != question['question'] or row['question_type'] != canonical[question['question_id']] or
                    row['question_sha256'] != hashlib.sha256(question['question'].encode()).hexdigest()):
                raise ValueError('Gold question text/type differs from frozen metadata')
        attempts = read_rows(args.attempts)
        slots = {s['attempt_id']: s for mode in ('smoke', 'main', 'ablations', 'timing') for s in plan_schedule(manifest, mode)}
        hashes_by_purpose = {}
        for row in attempts:
            if row['attempt_id'] not in slots:
                raise ValueError('Unexpected attempt ID outside frozen schedule')
            hashes_by_purpose.setdefault(row['purpose'], set()).add(row['run_config_sha256'])
            validate_attempt(row, slots[row['attempt_id']], manifest, row['run_config_sha256'])
        if any(len(values) != 1 for values in hashes_by_purpose.values()):
            raise ValueError('Mixed runtime/config identities within an experiment purpose')
        for purpose, values in hashes_by_purpose.items():
            receipt = args.attempts.parent / 'receipts' / purpose / 'run_config.json'
            if receipt.exists() and digest(json.loads(receipt.read_text())) not in values:
                raise ValueError('Attempt identity differs from retained runtime receipt')
        labels = [row for path in args.labels for row in read_rows(path)]
        community_ids = {item['community_id'] for row in attempts for item in row.get('evidence', []) if 'community_id' in item}
        summary_methods = {}
        for cid in sorted(community_ids):
            if not cid.startswith('com_') or not cid.replace('_', '').isalnum():
                raise ValueError('Unsafe community ID')
            path = args.summaries / 'records' / (cid + '.json')
            if path.exists():
                summary_methods[cid] = json.loads(path.read_text()).get('method', 'unknown')
        exclusions = load_coverage_exclusions(args.coverage_exclusions)
        result = analyze_experiment(attempts, questions, labels, old_ids, summary_methods=summary_methods,
                                    coverage_exclusions=exclusions)
        result['inputs'] = {'manifest_sha256': file_hash(args.manifest),
                            'question_files_sha256': sorted(file_hash(p) for p in args.questions),
                            'label_files_sha256': sorted(file_hash(p) for p in args.labels),
                            'attempts_sha256': digest(sorted(attempts, key=lambda r: r['attempt_id'])),
                            'summary_methods_sha256': digest(summary_methods),
                            'coverage_exclusions_sha256': file_hash(args.coverage_exclusions),
                            'analysis_code_sha256': file_hash(ROOT / 'src/evaluation_v2/analysis.py')}
        save(output / 'analysis.json', result)
        if args.check:
            if args.check.read_bytes() != (output / 'analysis.json').read_bytes():
                raise ValueError('Reproduced analysis differs from frozen comparison')
            print('MATCH analysis.json')
        print(json.dumps({'attempt_counts': result['attempt_counts'], 'complete': result['complete'],
                          'label_source': result['label_source'], 'human_gate_passed': False}, sort_keys=True))
        return
    if args.attempts or args.questions or args.labels or args.manifest or args.check:
        parser.error('--diagnostics is separate from quality replay flags')
    index_hash = file_hash(args.index)
    index = json.loads(args.index.read_text())
    summary_hash, extraction_hash = hashlib.sha256(), hashlib.sha256()
    result = graph_diagnostics(index, records(args.summaries / 'records', summary_hash),
                               records(args.extraction / 'records', extraction_hash))
    result['inputs'] = {'index_sha256': index_hash,
                        'summary_records_sha256': summary_hash.hexdigest(),
                        'extraction_records_sha256': extraction_hash.hexdigest(),
                        'schema_version': 2, 'seed': 42}
    for name, directory in [('summary_status', args.summaries), ('extraction_status', args.extraction)]:
        path = directory / (name + '.json')
        if path.exists():
            result[name] = {'sha256': file_hash(path), 'receipt': json.loads(path.read_text())}
    sample = sample_graph_audit(index, records(args.summaries / 'records'))
    sample['inputs'] = result['inputs']
    save(output / 'graph_diagnostics.json', result)
    save(output / 'graph_audit_sample.json', sample)
    print(json.dumps({'nodes': result['nodes'], 'relations': result['relations'],
                      'components': result['components'], 'communities': result['communities'],
                      'singleton_communities': result['singleton_communities'],
                      'summary_methods': result['summary_methods'], 'extraction': result['extraction'],
                      'sample_relations': len(sample['relations']),
                      'sample_summary_claims': len(sample['summary_claims']),
                      'human_gate_passed': False}, sort_keys=True))


if __name__ == '__main__':
    main()
