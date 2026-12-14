"""Live, opt-in workload validation on a real local Compose serving host.

The test owns only the explicitly selected standing-workload slot. It refuses
other active leases, restores the original endpoint set, samples both GPUs
through startup and inference, and delegates performance to the native runner.
No catalog changes, image builds beyond ordinary acquire, or global teardown.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlopen
import zipfile


GPU_FIELDS = ('index', 'uuid', 'memory.total', 'memory.used', 'memory.free',
              'display_active', 'utilization.gpu', 'pcie.link.gen.current',
              'pcie.link.width.current')


class TestFailure(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise TestFailure(message)


def query_smi(kind, fields):
    text = subprocess.check_output(
        ['nvidia-smi', f'--query-{kind}=' + ','.join(fields),
         '--format=csv,noheader,nounits'], text=True, timeout=10)
    return [dict(zip(fields, map(str.strip, row)))
            for row in csv.reader(text.splitlines()) if len(row) == len(fields)]


class Monitor:
    """Continuous host GPU samples, including cold start, not just requests."""
    def __init__(self, path, interval):
        self.path = path
        self.interval = interval
        self.stage = 'initial'
        self.stop = threading.Event()
        self.errors = 0
        self.count = 0
        self.min_free = {}

    def sample(self, file):
        stage = self.stage
        try:
            gpus = query_smi('gpu', GPU_FIELDS)
            require(gpus, 'nvidia-smi returned no GPU data')
            record = {'time': time.time(), 'stage': stage, 'gpus': gpus}
            for gpu in gpus:
                try:
                    free = int(gpu['memory.free'])
                except ValueError:
                    continue
                key = (stage, gpu['index'])
                self.min_free[key] = min(free, self.min_free.get(key, free))
            self.count += 1
        except (OSError, subprocess.SubprocessError, TestFailure):
            self.errors += 1
            record = {'time': time.time(), 'stage': stage, 'error': 'GPU sampling failed'}
        file.write(json.dumps(record) + '\n')
        file.flush()

    def loop(self):
        with self.path.open('a') as file:
            while not self.stop.is_set():
                self.sample(file)
                self.stop.wait(self.interval)

    def __enter__(self):
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def summary(self):
        return {'samples': self.count, 'errors': self.errors,
                'minimum_free_mib': [dict(stage=s, gpu=g, mib=m)
                                     for (s, g), m in sorted(self.min_free.items())]}


def active_for(status, owner):
    active = [row for row in status['leases'] if row['state'] == 'active']
    foreign = [row['id'] for row in active if row['owner'] != owner]
    require(not foreign, 'other active leases exist; no test mutation allowed: ' + ', '.join(foreign))
    require(all(len(row['endpoints']) == 1 for row in active), 'slot contains a non-standing lease')
    result = {row['endpoints'][0]: row['id'] for row in active}
    require(len(result) == len(active), 'slot contains duplicate endpoint leases')
    return result


def physical_rows(instances, names, expected):
    """Check actual Docker device reservations, not the requested placement."""
    result = {}
    unexpected = {name for row in instances if row['state'] == 'running'
                  for name in row['serves'] if name in expected and name not in names}
    require(not unexpected, 'unexpected running test endpoints: ' + ', '.join(sorted(unexpected)))
    for name in names:
        found = [row for row in instances if name in row['serves'] and row['state'] == 'running']
        require(len(found) == 1, f'{name}: expected exactly one running container')
        row = found[0]
        require(row['runtime'] == 'docker' and not row['all_gpus'], f'{name}: ambiguous GPU reservation')
        require(sorted(row['gpus']) == sorted(expected[name]),
                f"{name}: actual GPUs {row['gpus']} != expected {expected[name]}")
        result[name] = row
    return result


def check_retained(before, after, old_leases, new_leases):
    for name in before.keys() & after.keys():
        require(old_leases[name] == new_leases[name], f'{name}: lease replaced')
        for field in ('id', 'started', 'restarts'):
            require(before[name][field] == after[name][field], f'{name}: container changed ({field})')


def gpu_process_evidence(rows, inventory, docker_env):
    """Associate NVML-reported CUDA process memory with container host PIDs.

    Reservations alone do not prove both GPUs are used by the model. Never
    collect process command lines, container environment variables or secrets.
    """
    by_uuid = {gpu['uuid']: int(gpu['index']) for gpu in inventory}
    apps = query_smi('compute-apps', ('gpu_uuid', 'pid', 'used_gpu_memory'))
    evidence = {}
    for name, row in rows.items():
        text = subprocess.check_output(['docker', 'top', row['id'], '-eo', 'pid'],
                                       text=True, timeout=10, env=docker_env)
        pids = {line.strip() for line in text.splitlines() if line.strip().isdigit()}
        require(pids, f'{name}: could not identify container host PIDs')
        memory = {}
        for app in apps:
            if app['pid'] in pids and app['gpu_uuid'] in by_uuid:
                try:
                    used = int(app['used_gpu_memory'])
                except ValueError:
                    continue
                gpu = by_uuid[app['gpu_uuid']]
                memory[gpu] = memory.get(gpu, 0) + used
        evidence[name] = memory
    return evidence


def llama_model_buffers(row, docker_env):
    """Capture only numeric model-buffer diagnostics, not raw server logs.

    CUDA ordinals here are container-local. The per-process evidence separately
    maps memory to physical GPU indices. Missing lines mean unknown, not zero.
    """
    result = subprocess.run(['docker', 'logs', '--tail', '2000', row['id']],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=15, env=docker_env, check=True)
    return [{'device': match.group(1), 'mib': float(match.group(2))}
            for match in re.finditer(r'\b(CUDA\d+)\s+model buffer size\s*=\s*([0-9.]+)\s*MiB', result.stdout)]


def run_benchmark_child(command, *, budget_seconds=None, logger):
    """Cancel cooperatively and reap before restoring the standing workload.

    The native campaign catches SIGINT, releases its own lease and exports
    partial observations. A separate session avoids terminal Ctrl-C racing
    the parent's cancellation; never kill the child while it is cleaning up.
    The budget limits measurement time, not cleanup or model restoration.
    """
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True) as proc:
        previous = {}

        def stop_and_wait():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, signal.SIG_IGN)
            try:
                try:
                    proc.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
                return proc.wait()
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)

        try:
            return proc.wait(timeout=budget_seconds), False
        except subprocess.TimeoutExpired:
            logger.info('Screening measurement budget reached; finalizing partial results and releasing benchmark lease')
            return stop_and_wait(), True
        except BaseException:
            logger.info('Stopping benchmark; allowing lease cleanup and partial report export')
            stop_and_wait()
            raise


class Harness:
    def __init__(self, args, root, expected, speech_url, logger):
        self.args, self.root, self.expected = args, root, expected
        self.speech_url, self.logger = speech_url, logger
        self.owner = 'infer-stack:workload:' + args.slot
        self.report = {'checks': [], 'initial_workload': None, 'restoration': 'not needed'}
        self.monitor = Monitor(root / 'gpu-samples.jsonl', args.sample_interval)
        self.changed = False

    def cli(self, *args, capture=False):
        cmd = ['infer-stack', *map(str, args)]
        self.logger.info('Running {}', ' '.join(cmd))
        # No interactive release prompts or coordinated terminal commands.
        # stderr stays local; arbitrary operational errors may contain secrets.
        completed = subprocess.run(cmd, stdin=subprocess.DEVNULL, text=True,
                                   stdout=subprocess.PIPE if capture else None)
        require(completed.returncode == 0, f'{cmd[1]} failed (exit {completed.returncode})')
        return completed.stdout if capture else None

    def leases(self):
        return active_for(json.loads(self.cli('leases', '--json', capture=True)), self.owner)

    def ps(self):
        return json.loads(self.cli('ps', '--json', capture=True))

    def switch(self, names):
        self.leases()  # fail closed if another owner arrived since preflight
        self.changed = True  # even a failed switch can partially mutate
        verb = ['switch', *names] if names else ['clear']
        self.cli('workload', *verb, '--slot', self.args.slot, '--yes', '--timeout', self.args.timeout)
        actual = self.leases()
        require(set(actual) == set(names), 'standing lease set differs from requested endpoints')
        return actual

    def step(self, label, names, previous=None):
        from infer_stack.leasing.compose import docker_environment
        self.monitor.stage = label
        check = {'stage': label, 'endpoints': names, 'status': 'running'}
        self.report['checks'].append(check)
        start = time.monotonic()
        try:
            leases = self.switch(names)
            rows = physical_rows(self.ps(), names, self.expected)
            check.update(leases=leases, containers=rows)
            if previous:
                check_retained(previous['containers'], rows, previous['leases'], leases)
            speech_names = [n for n in names if n in self.args.breeze]
            if speech_names:
                with urlopen(self.speech_url + '/health', timeout=30) as response:
                    workers = json.load(response)['workers']
                check['speech_workers'] = workers
                wanted = sorted(g for n in speech_names for g in self.expected[n])
                require(sorted(int(w['gpu']) for w in workers if w['ready']) == wanted
                        and len(workers) == len(wanted), 'speech gateway membership does not match workload')
            check['inference'] = []
            for name in names:
                result = json.loads(self.cli('test', name, '--timeout', self.args.timeout, '--json', capture=True))
                require(result['ok'], f'{name}: synthesis/generation failed')
                check['inference'].append(result)
            # Take a fresh view after inference, in case an engine restarted.
            check_retained(rows, physical_rows(self.ps(), names, self.expected), leases, self.leases())
            inventory = query_smi('gpu', GPU_FIELDS)
            check['gpu_process_memory_mib'] = gpu_process_evidence(rows, inventory, docker_environment())
            for name in names:
                evidence = check['gpu_process_memory_mib'][name]
                require(all(evidence.get(gpu, 0) > 0 for gpu in self.expected[name]),
                        f'{name}: no attributable CUDA memory on every requested GPU')
            # Model buffer lines, when emitted, distinguish layer placement
            # from merely opening a CUDA context on the second GPU.
            for name in names:
                if name in self.args.qwen:
                    try:
                        check.setdefault('llama_model_buffers', {})[name] = llama_model_buffers(rows[name], docker_environment())
                    except (OSError, subprocess.SubprocessError):
                        check.setdefault('llama_model_buffers', {})[name] = None
            check['status'] = 'passed'
        except BaseException as exc:
            check['status'] = 'failed'
            check['error'] = str(exc) if isinstance(exc, TestFailure) else type(exc).__name__
            raise
        finally:
            check['seconds'] = round(time.monotonic() - start, 3)
            self.save()
        return check

    def save(self):
        path = self.root / 'result.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.report, indent=2) + '\n')
        temp.replace(path)

    def benchmark(self):
        suite_path = None
        screening = getattr(self.args, 'performance_screen', False)
        if screening or getattr(self.args, 'performance_sweep', False):
            import yaml
            from .qwen_performance import performance_suite
            # Construct/validate before releasing the standing workload.
            catalog = Path(self.cli('catalog', 'path', capture=True).strip())
            suite = performance_suite(self.args, self.expected, yaml.safe_load(catalog.read_text())['endpoints'],
                                      screening=screening, screen_stage=getattr(self.args, 'screen_stage', 'initial'))
            suite_path = self.root / 'performance-suite.yaml'
            suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))
            plan = json.loads(self.cli('benchmark', 'run', '--suite', suite_path, '--plan-only', capture=True))
            require(len(plan['cases']) == len(suite['endpoints']), 'performance suite lost cases during planning')
            for case, entry in zip(plan['cases'], suite['endpoints']):
                require(case['profile'] == entry['profile'], 'performance plan changed profile order')
                options = case['resolved_options']
                for key, value in entry['set'].items():
                    if key != 'runtime.command':
                        require(options.get(key) == value, f'performance plan did not resolve {key}')
                preview = case['placement_preview']
                if preview['compatible']:
                    require(sorted(preview['assigned_gpu_indices'] or []) == sorted(self.expected[case['profile']]),
                            'performance plan changed requested placement')
            self.report['performance_plan'] = plan
            self.save()
        self.monitor.stage = 'benchmark'
        self.switch([])
        self.report['benchmark'] = 'running'
        self.save()
        selection = (['--suite', suite_path] if suite_path is not None else [
            *self.args.qwen, '--contexts', self.args.contexts,
            '--generation-tokens', self.args.generation_tokens, '--repeats', self.args.repeats,
            '--timeout', self.args.timeout, '--request-timeout', self.args.timeout])
        command = ['infer-stack', 'benchmark', 'run', *map(str, selection),
                   '--results', str(self.root / 'benchmark-observations.jsonl'),
                   '--output', str(self.root / 'benchmark-report'),
                   '--archive', str(self.root / 'benchmark.zip')]
        self.logger.info('Running {}', ' '.join(command))
        exit_code, budget_reached = run_benchmark_child(
            command, budget_seconds=self.args.screen_budget if screening else None, logger=self.logger)
        self.report.update(benchmark_exit_code=exit_code, measurement_budget_reached=budget_reached)
        require(not self.leases(), 'benchmark left an active lease')
        ledger = self.root / 'benchmark-observations.jsonl'
        rows = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
        names = {entry['profile'] for entry in suite['endpoints']} if suite_path is not None else set(self.args.qwen)
        successful = set()
        successful_cases = set()
        for r in rows:
            if r.get('kind') != 'trial' or r.get('status') != 'ok':
                continue
            name = r.get('profile')
            require(name in names, f'unexpected benchmark profile: {name}')
            require(sorted(r.get('assigned_gpu_indices') or []) == sorted(self.expected[name]),
                    f'{name}: benchmark placement mismatch')
            successful.add(name)
            if r.get('case_id'):
                successful_cases.add(r['case_id'])
        require(successful, 'benchmark has no successful trials')
        require((self.root / 'benchmark.zip').is_file(), 'native benchmark archive missing')
        self.report['benchmark_profiles_measured'] = sorted(successful)
        if screening:
            planned_cases = {case['case_id'] for case in plan['cases']}
            completed_cases = {row['case_id'] for row in rows if row.get('kind') == 'case'
                               and row.get('status') == 'ok' and row.get('case_id') in successful_cases}
            self.report['benchmark_cases_planned'] = len(planned_cases)
            self.report['benchmark_cases_completed'] = len(planned_cases & completed_cases)
            # A timed screen or unsupported experimental variant can still be
            # valuable. Report partial coverage explicitly, never call it a pass.
            self.report['benchmark'] = 'partial' if (budget_reached or exit_code or successful != names
                         or not planned_cases <= completed_cases) else 'passed'
        else:
            require(exit_code == 0, f'benchmark failed (exit {exit_code})')
            require(successful == names, 'benchmark has profiles without successful trials')
            self.report['benchmark'] = 'passed'

    def run(self):
        initial = self.leases()
        self.report['initial_workload'] = list(initial)
        require(set(initial) <= set(self.expected),
                'initial slot contains endpoints outside this test; refusing to replace it')
        self.report['initial_containers'] = self.ps()
        self.report['gpu_inventory'] = query_smi('gpu', GPU_FIELDS)
        self.report['topology'] = subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True, timeout=10)
        require(set(g for ids in self.expected.values() for g in ids) <=
                {int(row['index']) for row in self.report['gpu_inventory']}, 'requested GPU absent')
        self.save()
        with self.monitor:
            failure = None
            try:
                b0, b1 = self.args.breeze
                q0, q1, dual = self.args.qwen
                if getattr(self.args, 'performance_sweep', False) or getattr(self.args, 'performance_screen', False):
                    # Already validated these base profiles in the placement run.
                    # Do not unload/reload them for redundant smoke tests.
                    self.benchmark()
                else:
                    self.smoke_and_benchmark(initial, b0, b1, q0, q1, dual)
                self.report['status'] = 'partial' if self.report.get('benchmark') == 'partial' else 'passed'
            except BaseException as exc:
                failure = exc
                if self.report.get('benchmark') == 'running':
                    self.report['benchmark'] = 'failed'
                raise
            finally:
                if self.changed:
                    self.monitor.stage = 'restore'
                    self.report['restoration'] = 'failed'
                    try:
                        self.switch(list(initial))
                        self.report['final_containers'] = self.ps()
                        physical_rows(self.report['final_containers'], list(initial), self.expected)
                        self.report['restoration'] = 'passed'
                    except (Exception, KeyboardInterrupt) as exc:
                        self.report['restoration_error'] = str(exc) if isinstance(exc, TestFailure) else type(exc).__name__
                        self.logger.error('Could not restore original workload: {}', exc)
                        if failure is None:
                            raise
                self.save()
        self.report['monitor'] = self.monitor.summary()
        require(self.monitor.count > 0 and self.monitor.errors == 0, 'GPU sampling incomplete')

    def smoke_and_benchmark(self, initial, b0, b1, q0, q1, dual):
        if self.args.repeat_breeze:
            prev = self.step('breeze-single-first', [b0])
            prev = self.step('breeze-dual', [b0, b1], prev)
            self.step('breeze-single-second', [b1], prev)
        # Mixed may already be running; this also checks no-op retention.
        previous = None
        if set(initial) == {b0, q1} and not self.args.repeat_breeze:
            previous = {'leases': initial, 'containers': physical_rows(self.report['initial_containers'], [b0, q1], self.expected)}
        self.step('mixed-first', [b0, q1], previous)
        self.step('qwen-dual', [dual])
        if self.args.benchmark:
            self.benchmark()


def endpoint_layout(catalog, breeze, qwen):
    from infer_stack.runtime_images.breeze_settings import base_url
    names = [*breeze, *qwen]
    require(len(set(names)) == len(names), 'endpoint aliases must be distinct')
    endpoints = catalog['endpoints']
    require(all(name in endpoints for name in names), 'missing test endpoint in local catalog')
    expected = {name: endpoints[name].get('placement', {}).get('gpu_indices') for name in names}
    require(all(isinstance(ids, list) and all(type(i) is int for i in ids) for ids in expected.values()),
            'test endpoints require explicit GPU pins')
    b0, b1 = (expected[n] for n in breeze)
    q0, q1, dual = (expected[n] for n in qwen)
    require(len(b0) == len(b1) == 1 and b0 != b1 and q0 == b0 and q1 == b1
            and sorted(dual) == sorted(b0 + b1), 'expected paired single GPU endpoints and a two-GPU Qwen endpoint')
    require(all(endpoints[n]['engine'] == 'breeze' for n in breeze)
            and all(endpoints[n]['engine'] == 'llama.cpp' for n in qwen), 'wrong engine for test')
    urls = {base_url(endpoints[n]['runtime']).removesuffix('/v1') for n in breeze}
    require(len(urls) == 1, 'Breeze workers must use one gateway')
    return expected, urls.pop()


def main():
    from infer_stack._log import configure_logging
    from infer_stack._terminal import print_artifact_path
    from infer_stack.paths import data_root
    import yaml
    from .qwen_performance import (LONG_SESSION_CONTEXTS, REFINE_CONTEXTS,
                                  SCREEN_BUDGET_SECONDS, SCREEN_CONTEXTS,
                                  SPEED_CONTEXTS, SPEED_GENERATION_TOKENS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slot', required=True, help='Standing slot the test may temporarily replace and restore')
    parser.add_argument('--breeze', nargs=2, required=True, metavar=('FIRST', 'SECOND'))
    parser.add_argument('--qwen', nargs=3, required=True, metavar=('FIRST', 'SECOND', 'DUAL'))
    parser.add_argument('--apply', action='store_true', help='Authorize unloading/replacing the selected slot')
    parser.add_argument('--repeat-breeze', action='store_true', help='Also exercise single/dual/single speech transitions')
    parser.add_argument('--benchmark', action='store_true', help='Run native Qwen comparison after smoke tests')
    performance = parser.add_mutually_exclusive_group()
    performance.add_argument('--performance-sweep', action='store_true',
                             help='Skip smoke tests; compare the full context/cache/split matrix')
    performance.add_argument('--performance-screen', action='store_true',
                             help='Sample priority variants within a measurement time budget')
    parser.add_argument('--screen-stage', choices=('initial', 'refine', 'long-session'), default='initial',
                        help='Initial screen, matched refinement or near-full-context study')
    parser.add_argument('--screen-budget', type=float, default=SCREEN_BUDGET_SECONDS,
                        help='Screening measurement seconds, excluding cleanup/restoration (default: 900)')
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--sample-interval', type=float, default=1)
    parser.add_argument('--contexts', default=None)
    parser.add_argument('--generation-tokens', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=None)
    args = parser.parse_args()
    performance_mode = args.performance_sweep or args.performance_screen
    if args.screen_stage != 'initial' and not args.performance_screen:
        parser.error('--screen-stage requires --performance-screen')
    if args.contexts is None:
        if args.performance_screen:
            args.contexts = {'initial': SCREEN_CONTEXTS, 'refine': REFINE_CONTEXTS,
                             'long-session': LONG_SESSION_CONTEXTS}[args.screen_stage]
        else:
            args.contexts = SPEED_CONTEXTS if args.performance_sweep else '2048,16384'
    if args.generation_tokens is None:
        args.generation_tokens = SPEED_GENERATION_TOKENS if performance_mode else 128
    if args.repeats is None:
        args.repeats = 1 if performance_mode else 2
    if performance_mode and (args.repeat_breeze or args.benchmark):
        parser.error('performance modes skip smoke tests; omit --repeat-breeze and --benchmark')
    if not args.apply:
        parser.error('--apply required: this temporarily stops models in the selected slot')
    if not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.sample_interval,
                                                     args.generation_tokens, args.repeats, args.screen_budget)):
        parser.error('timeouts, sample interval and benchmark counts must be positive')
    logger = configure_logging()
    parent = data_root()
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='e2e-report-workload-', dir=parent))
    harness = None
    code = 0
    preflight_error = None
    try:
        catalog = Path(subprocess.check_output(['infer-stack', 'catalog', 'path'], text=True).strip())
        expected, speech_url = endpoint_layout(yaml.safe_load(catalog.read_text()), args.breeze, args.qwen)
        harness = Harness(args, root, expected, speech_url, logger)
        harness.run()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error('Live workload test failed: {}', exc or type(exc).__name__)
        if harness is not None:
            harness.report.update(status='failed', error=str(exc) if isinstance(exc, TestFailure) else type(exc).__name__)
        code = 1
        preflight_error = str(exc) if isinstance(exc, TestFailure) else type(exc).__name__
    finally:
        if harness is not None:
            harness.report['monitor'] = harness.monitor.summary()
            harness.save()
        else:
            (root / 'result.json').write_text(json.dumps({'status': 'failed', 'stage': 'preflight',
                                                        'error': preflight_error}))
        # Allowlisted diagnostic files only, not config, env, or arbitrary logs.
        archive = root / 'workload-results.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name in ('result.json', 'gpu-samples.jsonl', 'benchmark-observations.jsonl', 'benchmark.zip'):
                path = root / name
                if path.is_file():
                    z.write(path, name)
        print_artifact_path('Workload results folder', archive.parent, suffix=f' (contains {archive.name})')
    return code


def _interrupt(*_):
    raise KeyboardInterrupt


if __name__ == '__main__':
    # Let SIGTERM enter the same best-effort restoration path as Ctrl-C.
    signal.signal(signal.SIGTERM, _interrupt)
    sys.exit(main())
