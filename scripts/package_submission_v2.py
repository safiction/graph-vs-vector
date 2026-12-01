#!/usr/bin/env python3
"""Local-only private bundle export/import. Never publishes or transfers files."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation_v2.bundles import (ROLES, export_bundle, import_bundle, import_remote_return,
                                   _load_json, _new_output)


def read(path):
    return _load_json(Path(path).read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('--root', type=Path, required=True)
    export.add_argument('--whitelist', type=Path, required=True,
                        help='JSON object: exact relative file path -> approved role')
    export.add_argument('--kind', choices=sorted(ROLES), required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--receipt', type=Path, required=True)
    imported = commands.add_parser('import')
    imported.add_argument('--bundle', type=Path, required=True)
    imported.add_argument('--receipt', type=Path, required=True,
                          help='Trusted external receipt, NOT one taken from the untrusted ZIP')
    imported.add_argument('--destination', type=Path, required=True)
    returned = commands.add_parser('verify-return')
    returned.add_argument('--bundle', type=Path, required=True)
    returned.add_argument('--expected-manifest', type=Path, required=True)
    returned.add_argument('--destination', type=Path,
                          help='Optional NEW import location, published only after attempt verification')
    args = parser.parse_args(argv)
    try:
        if args.command == 'export':
            _new_output(args.receipt)
            if args.receipt.resolve() == args.output.resolve():
                raise ValueError('Receipt must be a separate NEW file')
            receipt = export_bundle(args.root, read(args.whitelist), args.output, args.kind)
            with args.receipt.open('x', encoding='utf-8') as handle:
                handle.write(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
            result = {'local_only': True, 'files': len(receipt['files']), 'receipt': str(args.receipt)}
        elif args.command == 'import':
            destination = import_bundle(args.bundle, args.destination, read(args.receipt))
            result = {'local_only': True, 'destination': str(destination)}
        else:
            expected = read(args.expected_manifest)
            verified = import_remote_return(args.bundle, expected)
            if args.destination:
                import_bundle(args.bundle, args.destination, expected['bundle_receipt'])
            result = {'local_only': True, 'verified_attempts': len(verified.attempts),
                      'purpose': verified.purpose, 'inputs_manifest_sha256': verified.inputs_manifest_sha256,
                      'run_config_sha256': verified.run_config_sha256}
        print(json.dumps(result, sort_keys=True))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
