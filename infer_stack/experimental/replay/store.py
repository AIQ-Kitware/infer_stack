"""Private replay artifacts and a bounded, single-writer payload store.

The budget counts request.json and response.sse bytes, including retained
partial traces. Small manifests, reports and filesystem overhead are extra.
There is no automatic deletion of retained evidence. Nothing here consults
production configuration, catalog, deployment state or benchmark ledgers.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import stat
import tempfile
import threading
from pathlib import Path

EXPERIMENT_DIR_ENV = 'INFER_STACK_EXPERIMENT_DIR'
DEFAULT_MAX_STORAGE_MIB = 2048
SCHEMA = 'infer-stack-agent-replay/1'


def default_root() -> Path:
    override = os.environ.get(EXPERIMENT_DIR_ENV)
    if override:
        return Path(override).expanduser() / 'replay'
    data = os.environ.get('XDG_DATA_HOME') or str(Path.home() / '.local/share')
    return Path(data).expanduser() / 'infer_stack_experiments' / 'replay'


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def private_write(path, data):
    # Exclusive creation, with a private mode even under a permissive umask.
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as file:
        file.write(data)


def _payload_size(root):
    size = 0
    for directory, _, files in os.walk(root, followlinks=False):
        for name in ('request.json', 'response.sse'):
            if name in files:
                info = (Path(directory) / name).lstat()
                if stat.S_ISREG(info.st_mode):
                    size += info.st_size
    return size


class StorageLimit(OSError):
    """The private store cannot accept more payload bytes."""


class TraceStore:
    """One writable root; lock across processes and budget across threads.

    Acquire only in an explicitly launched experimental process. The caller
    owns the store lifetime, and must stop/drain writers before closing it.
    Read-only inspection does not need a lock or create any directories.
    """

    def __init__(self, root, *, max_bytes=DEFAULT_MAX_STORAGE_MIB * 2**20):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('storage budget must be a positive integer')
        self.root = Path(root).expanduser().absolute()
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._lock_fd = None
        self._used = 0

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = self.root.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077):
            raise ValueError('trace root must be an owned private directory (0700)')
        fd = os.open(self.root / '.writer.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._used = _payload_size(self.root)
        except BaseException:
            os.close(fd)
            raise
        self._lock_fd = fd
        return self

    def __exit__(self, *exc):
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    @property
    def used_bytes(self):
        with self._lock:
            return self._used

    def reserve(self, count):
        with self._lock:
            if self._lock_fd is None:
                raise RuntimeError('trace store is not open')
            if self._used + count > self.max_bytes:
                raise StorageLimit('private payload budget reached')
            self._used += count

    def _release(self, count):
        with self._lock:
            self._used -= count

    def new_directory(self, prefix, *, parent=None):
        if self._lock_fd is None:
            raise RuntimeError('trace store is not open')
        directory = self.root if parent is None else Path(parent).absolute()
        if not directory.is_relative_to(self.root):
            raise ValueError('artifact directory must be within trace root')
        return Path(tempfile.mkdtemp(prefix=prefix, dir=directory))

    def begin(self, body, *, parent=None, prefix='case-', route=None):
        # Do not leave an empty directory for each rejected request at quota.
        self.reserve(len(body))
        case = None
        try:
            case = self.new_directory(prefix, parent=parent)
            # Persist noncredential protocol metadata before publishing the
            # request, so interrupted captures remain inspectable/replayable.
            if route is not None:
                private_write(case / 'request_protocol.json', json_bytes(route.metadata()))
            private_write(case / 'request.json', body)
        except BaseException:
            if case is not None:
                shutil.rmtree(case)
            self._release(len(body))
            raise
        return TraceWriter(self, case)

    def discard(self, case):
        # Only called for a just-completed, owned case, not arbitrary paths.
        size = _payload_size(case)
        shutil.rmtree(case)
        self._release(size)


class TraceWriter:
    """Write the exact request and append SSE chunks to one private trace."""

    def __init__(self, store, path):
        self.store = store
        self.path = path
        self._file = None

    def append(self, chunk):
        self.store.reserve(len(chunk))
        # A partial filesystem failure keeps a conservative reservation until
        # process restart, when actual retained payload sizes are rescanned.
        if self._file is None:
            self._file = os.fdopen(os.open(self.path / 'response.sse', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb')
        self._file.write(chunk)
        self._file.flush()

    def close(self):
        if self._file is not None:
            file, self._file = self._file, None
            file.close()

    def finish(self, manifest):
        self.close()
        pending = self.path / 'manifest.tmp'
        private_write(pending, json_bytes(manifest))
        pending.rename(self.path / 'manifest.json')


def read_route(case):
    """Read an existing capture's protocol, including unfinished captures."""
    from .protocol import RequestRoute
    for name in ('manifest.json', 'request_protocol.json'):
        path = Path(case) / name
        if path.is_file():
            return RequestRoute.from_manifest(json.loads(path.read_text()))
    return None


def inspect_traces(root):
    """Read content-free observations; no production state or writes."""
    from .stream import analyze, payload_from_bytes

    root = Path(root).expanduser()
    cases = [root] if (root / 'request.json').is_file() else [
        p.parent for p in sorted(root.glob('*/request.json'))
    ]
    rows = []
    for case in cases:
        manifest = case / 'manifest.json'
        if not manifest.is_file():
            row = {'case': case.name, 'status': 'unfinalized'}
            if (case / 'response.sse').is_file():
                payload = payload_from_bytes((case / 'request.json').read_bytes())
                from .protocol import RequestRoute
                row['metrics'] = analyze(payload, case / 'response.sse',
                                         route=read_route(case) or RequestRoute())
            rows.append(row)
            continue
        record = json.loads(manifest.read_text())
        if record.get('schema') != SCHEMA:
            continue
        rows.append({'case': case.name, 'status': record['status'],
                     'capture_status': record.get('capture_status', 'recorded'),
                     'variant': record.get('variant'), 'request_route': record.get('request_route', '/chat/completions'),
                     'metrics': record.get('metrics') or {},
                     'elapsed_seconds': record['elapsed_seconds']})
    return rows
