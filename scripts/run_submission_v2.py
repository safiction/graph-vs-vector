#!/usr/bin/env python3
"""Local execution entry point; --dry-run never calls a model or network."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from baseline_rag.common import read_json
from evaluation_v2.runner import freeze, plan_schedule


def exit_status(receipt, mode):
    """Translate a phase receipt into an operator-visible process result."""
    passed = receipt['complete'] and (mode != 'smoke' or receipt['all_answers_successful'])
    return 0 if passed else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/remediation_v2.json')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--mode', choices=['smoke', 'main', 'ablations', 'timing'], default='smoke')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--max-seconds', type=float, default=21600)
    parser.add_argument('--max-attempts', type=int)
    args = parser.parse_args(argv)
    config = read_json(args.config)
    if args.dry_run:
        manifest = freeze(config)
        print(json.dumps({'dry_run': True, 'model_calls': 0, 'network_calls': 0,
                          'inputs_manifest_sha256': manifest['inputs_manifest_sha256'],
                          'assets_ready': manifest['assets_ready'],
                          'missing_assets': [p for p, v in manifest['assets'].items() if v is None],
                          'planned_attempts': {m: len(plan_schedule(manifest, m, args.repeats))
                                               for m in ['smoke', 'main', 'ablations', 'timing']}}, indent=2))
        return 0
    from evaluation_v2.runner import run_cell
    receipt = run_cell(config, mode=args.mode, repeats=args.repeats,
                       max_seconds=args.max_seconds, max_attempts=args.max_attempts)
    print(json.dumps(receipt, indent=2))
    return exit_status(receipt, args.mode)


if __name__ == '__main__':
    raise SystemExit(main())
