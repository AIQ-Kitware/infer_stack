"""Cooperatively stop one running Linux workload benchmark, by report directory.

For an older harness without a budget, signal the native benchmark child only:
its wrapper must stay alive to restore the original standing workload.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import signal


def matches_benchmark(argv, root):
    if not any(Path(arg).name == 'infer-stack' for arg in argv[:2]):
        return False
    if not any(argv[i:i + 2] == ['benchmark', 'run'] for i in range(len(argv) - 1)):
        return False
    for flag, name in (('--results', 'benchmark-observations.jsonl'), ('--archive', 'benchmark.zip')):
        try:
            value = argv[argv.index(flag) + 1]
        except (ValueError, IndexError):
            return False
        if Path(value).resolve() != root / name:
            return False
    return True


def argv_of(proc):
    return [os.fsdecode(arg) for arg in (proc / 'cmdline').read_bytes().split(b'\0') if arg]


def matches_parent(argv):
    return any(argv[i:i + 2] == ['-m', 'dev.e2e_tests.workload_gpu'] for i in range(len(argv) - 1))


def parent_pid(proc):
    return int(next(line.split()[1] for line in (proc / 'status').read_text().splitlines()
                    if line.startswith('PPid:')))


def find_child(root):
    matches = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid() or not matches_benchmark(argv_of(proc), root):
                continue
            parent = Path('/proc') / str(parent_pid(proc))
            if matches_parent(argv_of(parent)):
                matches.append((proc, parent))
        except (OSError, StopIteration, ValueError):
            continue
    if len(matches) != 1:
        raise RuntimeError(f'expected one matching workload benchmark; found {len(matches)}; no signal sent')
    return matches[0]


def main():
    from infer_stack._terminal import print_artifact_path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_dir', type=Path)
    root = parser.parse_args().report_dir.expanduser().resolve()
    archive = root / 'workload-results.zip'
    if not archive.is_file():
        child, parent = find_child(root)
        # pidfds prevent signalling a recycled PID. Recheck arguments after
        # opening the descriptors; fail closed if either process has changed.
        with _pidfd(parent) as parent_fd, _pidfd(child) as child_fd:
            if (not matches_benchmark(argv_of(child), root) or not matches_parent(argv_of(parent))
                    or parent_pid(child) != int(parent.name)):
                raise RuntimeError('benchmark changed; no signal sent')
            print('Requesting native benchmark cancellation; waiting for workload restoration...', flush=True)
            try:
                signal.pidfd_send_signal(child_fd, signal.SIGINT)
            except ProcessLookupError:
                pass
            poll = select.poll()
            poll.register(parent_fd, select.POLLIN)
            poll.poll()
    if not archive.is_file():
        raise RuntimeError('workload wrapper exited without producing its result archive')
    print_artifact_path('Workload results folder', root, suffix=f' (contains {archive.name})')
    result = json.loads((root / 'result.json').read_text())
    print('Restoration:', result.get('restoration', 'unknown'))
    return 0 if result.get('restoration') == 'passed' else 1


@contextmanager
def _pidfd(proc):
    fd = os.pidfd_open(int(proc.name))
    try:
        yield fd
    finally:
        os.close(fd)


if __name__ == '__main__':
    raise SystemExit(main())
