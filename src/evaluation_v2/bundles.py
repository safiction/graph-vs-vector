"""Private local-only archives. A receipt must be trusted OUTSIDE the ZIP.

Hashes detect corruption/binding mistakes, not a malicious authorized producer.
No extraction uses ZipFile.extract; caller-selected destinations must be new.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile

from baseline_rag.common import digest

INDEX = 'bundle_manifest.json'
ROLES = {
    'private_execution': {'source', 'config', 'query_manifest', 'queries', 'corpus', 'index', 'hashes'},
    'private_review': {'packet', 'hashes'},
    'private_review_coordinator': {'packet', 'coordinator_map', 'hashes'},
    'private_audit': {'answers', 'contexts', 'references', 'labels', 'config', 'hashes', 'diagnostics'},
    'private_return': {'attempts'},
}


def _json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()


def _name(name):
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name
            or any(ord(c) < 32 or ord(c) > 126 for c in name)
            or name.startswith('/') or name.endswith('/')
            or any(p in ('', '.', '..') for p in name.split('/'))):
        raise ValueError(f'Unsafe archive path: {name!r}')
    return name


def _roles(kind, files):
    if kind not in ROLES or not files:
        raise ValueError('Unknown private bundle kind or empty whitelist')
    seen = {INDEX.casefold()}
    for name, info in files.items():
        _name(name)
        if name.casefold() in seen:
            raise ValueError('Duplicate/reserved archive path')
        seen.add(name.casefold())
        if info['role'] not in ROLES[kind]:
            raise ValueError(f'Forbidden role {info["role"]!r} in {kind}')
        if kind == 'private_execution' and any(
                word in name.lower() for word in ('label', 'coordinator', 'reference', 'review', 'gold')):
            raise ValueError('Forbidden private scoring file in execution bundle')
        if kind == 'private_review' and any(word in name.lower() for word in ('map', 'coordinator')):
            raise ValueError('Coordinator map is forbidden in reviewer bundle')
    names = set(files)
    if any('/'.join(name.split('/')[:i]) in names
           for name in names for i in range(1, len(name.split('/')))):
        raise ValueError('File/directory archive path collision')


def _no_symlinks(path):
    path = Path(os.path.abspath(path))
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError('Symlink paths are forbidden')
    return path


def _new_output(path):
    path = _no_symlinks(path)
    if path.exists():
        raise ValueError('Output must be a NEW location; no overwrite')
    root = Path(__file__).resolve().parents[2]
    for protected in ('data/packages', 'data/archive', 'reports/final'):
        base = root / protected
        if path == base or base in path.parents:
            raise ValueError('Protected v1 location')
    if not path.parent.is_dir():
        raise ValueError('Output parent must already exist')
    return path


def export_bundle(root, whitelist, output, kind='private_audit'):
    """Explicit {relative_file: role} whitelist, never recursive inclusion.

    Returns an external trust receipt. Coordinator maps require their own kind.
    """
    root, output = _no_symlinks(root), _new_output(output)
    files = {name: {'role': role} for name, role in whitelist.items()}
    _roles(kind, files)
    for name in files:
        source = _no_symlinks(root / name)
        if not source.is_file():
            raise ValueError('Whitelist entries must be regular files')
    # Stream source bytes once so the recorded SHA binds exactly the ZIP payload.
    fd, temp = tempfile.mkstemp(prefix='.bundle-', dir=output.parent)
    try:
        os.close(fd)
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_STORED) as archive:
            for name, info in files.items():
                h, size, payload = hashlib.sha256(), 0, bytearray()
                checked = kind == 'private_execution' and info['role'] in {'queries', 'query_manifest', 'config'} or kind == 'private_review' and info['role'] == 'packet'
                with (root / name).open('rb') as source, archive.open(name, 'w', force_zip64=True) as dest:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        size += len(block)
                        h.update(block)
                        dest.write(block)
                        if checked:
                            if size > 16 * 1024**2:
                                raise ValueError('Oversize structured query/config/packet')
                            payload.extend(block)
                if checked:
                    _validate_payload(kind, info['role'], bytes(payload))
                info.update(size=size, sha256=h.hexdigest())
            receipt = {'schema_version': 'private-bundle-v2', 'kind': kind, 'local_only': True, 'files': files}
            archive.writestr(INDEX, _json(receipt))
        os.link(temp, output)  # exclusive publication; never replace an existing path
    finally:
        Path(temp).unlink(missing_ok=True)
    return receipt


def import_bundle(bundle, destination, expected_receipt, *, max_file_bytes=2 * 1024**3,
                  max_total_bytes=16 * 1024**3, max_files=100000, max_ratio=100):
    """Verify trusted external receipt and atomically import to NEW destination."""
    destination = _new_output(destination)
    _check_receipt(expected_receipt)
    stage = None
    try:
        with zipfile.ZipFile(_no_symlinks(bundle)) as archive:
            members = archive.infolist()
            names = [m.filename for m in members]
            if len(members) > max_files + 1 or len({n.casefold() for n in names}) != len(names):
                raise ValueError('Duplicate member or excessive archive member count')
            if set(names) != set(expected_receipt['files']) | {INDEX}:
                raise ValueError('Archive members differ from explicit trusted whitelist')
            total = 0
            for member in members:
                _name(member.filename)
                mode = stat.S_IFMT(member.external_attr >> 16)
                if mode not in (0, stat.S_IFREG) or member.is_dir():
                    raise ValueError('Symlink/special/directory archive member forbidden')
                if member.flag_bits & 1 or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError('Encrypted/unsupported archive compression')
                limit = min(max_file_bytes, 1024**2) if member.filename == INDEX else max_file_bytes
                total += member.file_size
                if (member.file_size > limit or total > max_total_bytes
                        or member.file_size > max_ratio * max(1, member.compress_size)):
                    raise ValueError('Oversize/zipbomb archive rejected')
            actual = _load_json(archive.read(INDEX))
            _check_receipt(actual)
            if actual != expected_receipt:
                raise ValueError('Archive receipt differs from trusted expected receipt')
            stage = Path(tempfile.mkdtemp(prefix='.bundle-import-', dir=destination.parent))
            for name, info in expected_receipt['files'].items():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                h, size = hashlib.sha256(), 0
                with archive.open(name) as source, target.open('xb') as dest:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        size += len(block)
                        if size > info['size'] or size > max_file_bytes:
                            raise ValueError('Oversize archive payload')
                        h.update(block)
                        dest.write(block)
                if size != info['size'] or h.hexdigest() != info['sha256']:
                    raise ValueError('SHA256/size mismatch')
                if (expected_receipt['kind'] == 'private_execution' and info['role'] in {'queries', 'query_manifest', 'config'}
                        or expected_receipt['kind'] == 'private_review' and info['role'] == 'packet'):
                    if size > 16 * 1024**2:
                        raise ValueError('Oversize structured query/config/packet')
                    _validate_payload(expected_receipt['kind'], info['role'], target.read_bytes())
                os.chmod(target, 0o600)
            (stage / INDEX).write_bytes(_json(actual))
        _publish_directory(stage, destination)
        stage = None
        return destination
    except (zipfile.BadZipFile, RuntimeError, UnicodeError, KeyError, TypeError) as exc:
        raise ValueError(f'Invalid private archive: {exc}') from exc
    finally:
        if stage is not None:
            shutil.rmtree(stage)


def _validate_payload(kind, role, payload):
    if role == 'queries':
        rows = [_load_json(line) for line in payload.splitlines() if line.strip()]
        if not rows or any(not isinstance(row, dict) or set(row) != {'question_id', 'question'}
                           or not all(isinstance(v, str) and v for v in row.values()) for row in rows):
            raise ValueError('Invalid query-only generator input; scoring fields forbidden')
        if len({row['question_id'] for row in rows}) != len(rows):
            raise ValueError('Duplicate query IDs')
        return
    forbidden = {'gold_facts', 'gold_answer', 'reference_answer', 'supporting_facts', 'correctness',
                 'label', 'labels', 'facts', 'coordinator_map', 'mapping'}
    if kind == 'private_review':
        forbidden = {'system', 'retriever', 'question_id', 'cell_id', 'attempt_id',
                     'coordinator_map', 'mapping', 'label', 'labels', 'correctness'}
    def check(value):
        if isinstance(value, dict):
            if set(value) & forbidden:
                raise ValueError('Private scoring/coordinator metadata forbidden in generator/reviewer inputs')
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
    check(_load_json(payload))


def _load_json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite JSON')))


def _check_receipt(receipt):
    if (set(receipt) != {'schema_version', 'kind', 'local_only', 'files'}
            or receipt['schema_version'] != 'private-bundle-v2' or receipt['local_only'] is not True):
        raise ValueError('Invalid private bundle receipt')
    _roles(receipt['kind'], receipt['files'])
    for info in receipt['files'].values():
        if (set(info) != {'role', 'size', 'sha256'} or type(info['size']) is not int or info['size'] < 0
                or not isinstance(info['sha256'], str) or len(info['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in info['sha256'])):
            raise ValueError('Invalid SHA256/size receipt')


def _validate_population(manifest):
    from baseline_rag.corpus import TYPES
    main, old, questions = (manifest['main_question_ids'], manifest['old_question_ids'], manifest['questions'])
    if (len(main) != 200 or len(set(main)) != 200 or len(old) != 40 or len(set(old)) != 40
            or not set(old) <= set(main) or len(questions) != 200
            or {q['question_id'] for q in questions} != set(main)):
        raise ValueError('Expected exactly 200 distinct main and 40 distinct subset IDs')
    types = {q['question_id']: q['question_type'] for q in questions}
    if (Counter(types.values()) != Counter(dict.fromkeys(TYPES, 50))
            or Counter(types[qid] for qid in old) != Counter(dict.fromkeys(TYPES, 10))):
        raise ValueError('Expected frozen question strata 50 main/10 old per type')
    for question in questions:
        if (not isinstance(question.get('question'), str)
                or question.get('question_sha256') != hashlib.sha256(question['question'].encode()).hexdigest()
                or question.get('project_type', question['question_type']) != question['question_type']):
            raise ValueError('Expected question text/hash/type binding invalid')


@dataclass(frozen=True)
class VerifiedAttempts:
    attempts: tuple
    purpose: str
    inputs_manifest_sha256: str
    run_config_sha256: str


def import_remote_return(bundle, expected_manifest):
    """Verify a locally returned archive; this function never transfers data."""
    from .runner import plan_schedule, validate_attempt
    if set(expected_manifest) != {'inputs_manifest', 'mode', 'run_config', 'bundle_receipt'}:
        raise ValueError('Expected manifest must bind inputs, mode, run config and external bundle receipt')
    manifest = expected_manifest['inputs_manifest']
    _validate_population(manifest)
    manifest_hash = manifest['inputs_manifest_sha256']
    if manifest_hash != digest({k: v for k, v in manifest.items() if k != 'inputs_manifest_sha256'}):
        raise ValueError('Expected inputs manifest checksum mismatch')
    if manifest['config_sha256'] != digest(manifest['config']):
        raise ValueError('Expected config checksum mismatch')
    mode, config = expected_manifest['mode'], expected_manifest['run_config']
    schedule = plan_schedule(manifest, mode)
    if (config['purpose'] != mode or config['inputs_manifest_sha256'] != manifest_hash
            or config['config_sha256'] != manifest['config_sha256']
            or config['schedule_sha256'] != digest(schedule)):
        raise ValueError('Expected run config/schedule binding mismatch')
    run_hash = digest(config)
    receipt = expected_manifest['bundle_receipt']
    if receipt['kind'] != 'private_return' or any(v['role'] != 'attempts' for v in receipt['files'].values()):
        raise ValueError('Returned bundle must contain only attempts')
    slots = {'attempts/' + slot['attempt_id'] + '.json': slot for slot in schedule}
    if set(receipt['files']) != set(slots):
        raise ValueError('Returned attempts missing, duplicate or mixed: exact expected ID paths required')
    questions = {q['question_id']: q for q in manifest['questions']}
    if len(questions) != len(manifest['questions']) or set(questions) != set(manifest['main_question_ids']):
        raise ValueError('Expected questions missing or duplicated')
    rows = []
    # Validation has no published destination; malformed returns leave no visible output.
    with tempfile.TemporaryDirectory(prefix='v2-return-') as temporary:
        root = import_bundle(bundle, Path(temporary) / 'verified', receipt)
        for name, slot in slots.items():
            row = _load_json((root / name).read_bytes())
            question = questions[slot['question_id']]
            if (_json({key: row.get(key) for key in slot}) != _json(slot)
                    or _json({key: row.get(key) for key in question}) != _json(question)):
                raise ValueError('Attempt slot/question metadata binding mismatch')
            try:
                validate_attempt(row, slot, manifest, run_hash)
            except (TypeError, AttributeError) as exc:
                raise ValueError('Invalid attempt text/types') from exc
            rows.append(row)
    return VerifiedAttempts(tuple(rows), mode, manifest_hash, run_hash)


def _publish_directory(source, destination):
    # Linux renameat2 is atomic AND refuses an existing empty directory, unlike rename.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, 'renameat2', None)
    if rename is None:
        raise ValueError('Atomic no-replace import requires Linux renameat2')
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))
