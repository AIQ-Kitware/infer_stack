"""Self-contained, offline benchmark archives; never unpack supplied ZIPs.

The JSONL ledger remains authoritative. A bundle has an integrity manifest,
not a signature or trust assertion. It is data, not executable configuration.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

from . import ledger, report

SCHEMA = 'infer-stack-benchmark-bundle/1'
MAX_BYTES = 512 * 1024 * 1024
FILES = {'observations.jsonl', 'plan.json', 'coverage.json', 'summary.csv',
         'configurations.json', 'report.html', 'report.md', 'vision-comparison.csv'}


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b'\n'


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _dedup(records):
    seen = {}
    for row in records:
        if not isinstance(row, dict) or row.get('schema') != ledger.SCHEMA or not isinstance(row.get('id'), str):
            raise ValueError('invalid benchmark observation schema or ID')
        if row['id'] in seen and row != seen[row['id']]:
            raise ValueError(f'conflicting observation ID {row["id"]}')
        seen[row['id']] = row
    return list(seen.values())


def write_archive(path, records, *, plan=None, state=None, run_id=None):
    """Regenerate only known report files, not an arbitrary directory tree.

    The caller supplies ledger rows and a public (already projected) plan.
    No environment dumps, raw catalog, image bytes or log files are read here.
    """
    from .campaign import coverage
    path = Path(path).expanduser()
    if path.suffix.lower() != '.zip':
        raise ValueError('benchmark archive must end in .zip')
    records = _dedup(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        temp = Path(temp)
        report.write_report(records, temp, state=state, run_id=run_id)
        files = {name: (temp / name).read_bytes() for name in FILES if (temp / name).is_file()}
        files['observations.jsonl'] = b''.join(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b'\n' for row in records)
        files['coverage.json'] = _json(coverage(records))
        if plan is None:
            # Offline recovery after a hard kill: reconstruct intended work
            # from planned case events without requiring the original file.
            planned = [r for r in records if r.get('kind') == 'case' and r.get('status') == 'planned']
            if planned:
                plan = {'schema': 'infer-stack-benchmark-recovered-plan/1', 'planned_cases': planned}
        if plan is not None:
            files['plan.json'] = _json(plan)
        manifest = {'schema': SCHEMA, 'run_id': run_id, 'state': state,
                    'observations': len(records), 'runs': sorted({row['run_id'] for row in records}),
                    'files': {name: {'sha256': _hash(data), 'bytes': len(data)} for name, data in files.items()}}
        if sum(map(len, files.values())) + len(_json(manifest)) > MAX_BYTES:
            raise ValueError('bundle exceeds size limit; export a smaller run selection')
        archive = temp / 'bundle.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('manifest.json', _json(manifest))
            for name, data in sorted(files.items()):
                z.writestr(name, data)
        # A previously exported file is replaced atomically, not appended.
        os.replace(archive, path)
    return path


def read_archive(path):
    """Validate member names, sizes, checksums, schema and observation counts."""
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            names = {i.filename for i in infos}
            if len(names) != len(infos) or not names <= (FILES | {'manifest.json'}) or not {'manifest.json', 'observations.jsonl'} <= names:
                raise ValueError('invalid or duplicate bundle members')
            if sum(i.file_size for i in infos) > MAX_BYTES:
                raise ValueError('bundle exceeds size limit')
            manifest = json.loads(z.read('manifest.json'))
            if manifest['schema'] != SCHEMA or set(manifest['files']) != names - {'manifest.json'}:
                raise ValueError('invalid benchmark bundle manifest')
            observations = None
            for name, expected in manifest['files'].items():
                data = z.read(name)
                if len(data) != expected['bytes'] or _hash(data) != expected['sha256']:
                    raise ValueError(f'bundle checksum mismatch: {name}')
                if name == 'observations.jsonl':
                    observations = data
            rows = _dedup(json.loads(line) for line in io.BytesIO(observations) if line.strip())
            if len(rows) != manifest['observations'] or sorted({r['run_id'] for r in rows}) != manifest['runs']:
                raise ValueError('bundle observation count or run IDs do not match manifest')
            return rows
    except (zipfile.BadZipFile, KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(f'invalid benchmark bundle: {type(exc).__name__}') from exc


def read_records(paths):
    """Accept existing JSONL ledgers and ZIP bundles in the same aggregation."""
    rows = []
    for path in paths:
        path = Path(path).expanduser()
        rows.extend(read_archive(path) if path.suffix.lower() == '.zip' else ledger.read([path]))
    return _dedup(rows)
