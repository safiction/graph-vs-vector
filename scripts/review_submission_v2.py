#!/usr/bin/env python3
"""Export blinded batches; import actual GPT annotations. Never generates labels."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation_v2.reviews import export_reviews, export_legacy_reviews, import_reviews, read_rows, revise_reference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('--attempts', type=Path, required=True)
    export.add_argument('--questions', type=Path, action='append', required=True)
    export.add_argument('--task', choices=('answer', 'context'), required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--batch-size', type=int, default=16)
    export.add_argument('--audit-old40', type=Path)
    legacy = commands.add_parser('legacy')
    legacy.add_argument('--template', type=Path, required=True)
    legacy.add_argument('--output', type=Path, required=True)
    legacy.add_argument('--batch-size', type=int, default=16)
    imported = commands.add_parser('import')
    imported.add_argument('--bundle', type=Path, required=True)
    imported.add_argument('--responses', type=Path, action='append', default=[])
    imported.add_argument('--output', type=Path, required=True)
    imported.add_argument('--reviewer-id')
    imported.add_argument('--session-id')
    imported.add_argument('--registry', type=Path, help='Coordinator JSON: batch_id -> reviewer_id/session_id')
    revision = commands.add_parser('reference')
    revision.add_argument('--parent', type=Path, required=True)
    revision.add_argument('--labels', type=Path, required=True)
    revision.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'export':
        old40 = None
        if args.audit_old40:
            old40 = json.loads(args.audit_old40.read_text(encoding='utf-8'))['preliminary_question_ids']
        result = export_reviews(read_rows(args.attempts), [q for path in args.questions for q in read_rows(path)],
                                args.task, args.output, batch_size=args.batch_size, old40=old40)
    elif args.command == 'legacy':
        result = export_legacy_reviews(args.template, args.output, args.batch_size)
    elif args.command == 'import':
        result = import_reviews(args.bundle, [r for path in args.responses for r in read_rows(path)],
                                args.output, args.reviewer_id, args.session_id,
                                registry=json.loads(args.registry.read_text(encoding='utf-8')) if args.registry else None)
    else:
        result = revise_reference(args.parent, read_rows(args.labels), args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
