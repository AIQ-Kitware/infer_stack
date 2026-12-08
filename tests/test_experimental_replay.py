"""Private agent replay: exercise actual SSE transport with no model/GPU."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
import stat
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from infer_stack.experimental.replay import metrics, runner
from infer_stack.experimental.replay.recorder import make_recorder
from infer_stack.experimental.replay.store import (
    TraceStore, StorageLimit, default_root, inspect_traces, json_bytes,
)
from infer_stack.experimental.replay.stream import Observation, SSEDecoder
from infer_stack.experimental.replay.transport import ChatEndpoint, interesting, stream_exchange, validate_url


PAYLOAD = {
    'model': 'mock-model', 'stream': True, 'max_tokens': 32768,
    'messages': [{'role': 'user', 'content': 'Read the proof.'}],
    'tools': [{'type': 'function', 'function': {'name': 'ctx_read', 'parameters': {'type': 'object'}}}],
    'chat_template_kwargs': {'preserve_thinking': True, 'tool_call_format': 'xml'},
}

LOOP = ('Actually, I should emit the tool call. Emitting. OK, emitting now. '
        'Let me read the key lemmas. Emitting. OK, emitting the tool call. ') * 30


def event(delta, finish=None):
    return b'data: ' + json.dumps({'choices': [{'index': 0, 'delta': delta,
                                               'finish_reason': finish}]}).encode() + b'\r\n\r\n'


def stream(reason=LOOP, finish='tool_calls', include_tool=True):
    result = event({'reasoning_content': reason})
    if include_tool:
        result += event({'tool_calls': [{'index': 0, 'function': {'name': 'ctx_read', 'arguments': '{"path":'}}]})
        result += event({'tool_calls': [{'index': 0, 'function': {'arguments': '"proof.lean"}'}}]})
    result += event({}, finish)
    result += b'data: {"choices": [], "usage": {"prompt_tokens": 90000, "completion_tokens": 1200, "completion_tokens_details": {"reasoning_tokens": 1180}}}\n\n'
    return result + b'data: [DONE]\n\n'


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1'
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.fixture
def upstream():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            assert self.path == '/v1/models'
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            calls.append((body, self.headers.get('Authorization')))
            payload = json.loads(body)
            assert self.path == '/v1/chat/completions'
            if payload.get('model') == 'http-error':
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error":"private upstream diagnostic"}')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            data = stream('The proof requires a finite reindexing.' if payload.get('temperature') == 1.2 else LOOP)
            if payload.get('model') == 'incomplete':
                data = event({'reasoning': LOOP})
            # Split the stream at non-event boundaries.
            for i in range(0, len(data), 79):
                self.wfile.write(data[i:i + 79])
                self.wfile.flush()

    with running(ThreadingHTTPServer(('127.0.0.1', 0), Handler)) as url:
        yield url, calls


def test_observation_handles_arbitrary_boundaries():
    obs = Observation(PAYLOAD)
    data = stream()
    for b in data:
        obs.feed(bytes([b]), elapsed=0.25)
    m = obs.metrics('ctx_read')
    assert m['reasoning_repetition']['repetition_flag']
    assert m['finish_reason'] == 'tool_calls' and m['done_seen']
    assert m['well_formed_offered_tool_calls'] == 1
    assert m['expected_tool_name_matched'] is True
    assert m['reasoning_chars_before_tool'] == len(LOOP)
    assert m['reasoning_tokens'] == 1180 and m['prompt_tokens'] == 90000
    assert m['first_tool_delta_seconds'] == 0.25
    assert not m['partial_event']


def test_bad_tool_not_counted_and_missing_usage_is_unknown():
    obs = Observation(PAYLOAD)
    obs.feed(event({'tool_calls': [{'function': {'name': 'unoffered', 'arguments': '{}'}}]}))
    obs.feed(event({'tool_calls': [{'index': 1, 'function': {'name': 'ctx_read', 'arguments': '{'}}]}, 'length'))
    m = obs.metrics('ctx_read')
    assert m['tool_calls_observed'] == 2
    assert m['well_formed_offered_tool_calls'] == 0
    assert m['expected_tool_name_matched'] is False
    assert m['reasoning_tokens'] is None


def test_trial_matrix_preserves_context_and_budget():
    variants = runner.load_variants({'variants': {'baseline': {}, 'temperature': {'temperature': 1.2},
                                                   'history': {'chat_template_kwargs': {'preserve_thinking': False}}}})
    trials = list(runner.trial_payloads(PAYLOAD, variants, seeds=[17, 19]))
    assert len(trials) == 6
    for name, seed, p in trials:
        assert p['messages'] == PAYLOAD['messages'] and p['tools'] == PAYLOAD['tools']
        assert p['max_tokens'] == 32768 and p['seed'] == seed
        assert p['chat_template_kwargs']['tool_call_format'] == 'xml'
        if name == 'history':
            assert p['chat_template_kwargs']['preserve_thinking'] is False
    assert PAYLOAD['chat_template_kwargs']['preserve_thinking'] is True
    assert list(runner.trial_payloads(PAYLOAD, {'baseline': {}}))[0][2] == PAYLOAD
    for key in ('messages', 'tools', 'max_tokens', 'model', 'stream'):
        with pytest.raises(ValueError):
            runner.load_variants({'variants': {'bad': {key: None}}})


def test_replay_http_exact_bytes_and_report(tmp_path, upstream):
    url, calls = upstream
    body = json.dumps(PAYLOAD, indent=1).encode()
    with TraceStore(tmp_path) as store:
        trace = store.begin(body)
        case = trace.path
        meta = stream_exchange(ChatEndpoint(url, 'Bearer not-a-real-key', 5), body, trace, expected_tool='ctx_read')
    assert meta['status'] == 'complete'
    assert calls == [(body, 'Bearer not-a-real-key')]
    assert (case / 'request.json').read_bytes() == body
    assert (case / 'response.sse').read_bytes() == stream()
    assert interesting(meta)
    assert 'not-a-real-key' not in (case / 'manifest.json').read_text()
    assert stat.S_IMODE(case.stat().st_mode) == 0o700
    for path in case.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    row = metrics.summarize([meta])[0]
    assert row['reasoning_flagged'] == 1 and row['valid_tool_trials'] == 1
    assert row['median_reasoning_tokens'] == 1180


def test_recorder_preserves_actual_request_and_retains_flagged(tmp_path, upstream):
    url, calls = upstream
    with TraceStore(tmp_path) as store, running(make_recorder(ChatEndpoint(url, timeout=5), store)) as recorder:
        assert requests.get(recorder + '/models', timeout=5).json() == {'data': []}
        body = json.dumps(PAYLOAD, indent=3).encode()
        r = requests.post(recorder + '/chat/completions', data=body,
                          headers={'Content-Type': 'application/json', 'Authorization': 'Bearer test'}, timeout=5)
        assert r.content == stream()
        assert calls[0] == (body, 'Bearer test')
        # Request returned when the connection closed, after retention decision.
        cases = list(tmp_path.glob('case-*'))
        assert len(cases) == 1
        assert (cases[0] / 'request.json').read_bytes() == body
        assert json.loads((cases[0] / 'manifest.json').read_text())['status'] == 'complete'
        r = requests.post(recorder + '/chat/completions', json={**PAYLOAD, 'temperature': 1.2}, timeout=5)
        assert r.status_code == 200
        assert list(tmp_path.glob('case-*')) == cases
        r = requests.post(recorder + '/chat/completions', json=PAYLOAD,
                          headers={'Origin': 'https://not-local.example'}, timeout=5)
        assert r.status_code == 403
        assert len(calls) == 2


def test_incomplete_and_error_are_not_success(tmp_path, upstream):
    url, _ = upstream
    for model, status in [('http-error', 'http_error'), ('incomplete', 'incomplete')]:
        body = json_bytes({**PAYLOAD, 'model': model})
        with TraceStore(tmp_path) as store:
            trace = store.begin(body)
            case = trace.path
            meta = stream_exchange(ChatEndpoint(url, timeout=5), body, trace)
        assert meta['status'] == status and interesting(meta)
        if model == 'http-error':
            assert not (case / 'response.sse').exists()
            assert 'private upstream diagnostic' not in (case / 'manifest.json').read_text()
    with pytest.raises(ValueError):
        validate_url('https://secret@example.com/v1')


def test_varied_repetitive_intentions_are_flagged():
    # Paraphrased self-instructions with varied intervening text, not just
    # byte-identical repeated blocks. A tool call can still follow the loop.
    variations = [
        'I should emit the command. Let me do it.',
        'Let me read the lemma statement before deciding.',
        'Actually I need to just run the grep.',
        'I have spent too much time deliberating. Let me execute.',
        'I should reconsider whether I have the correct theorem.',
        'The remaining proof requires a different bound.',
    ]
    reasoning = ' '.join(v + ' Emitting. OK, emitting now. Let me emit the tool call.'
                         for v in variations * 6)
    assert metrics.repetition(reasoning)['repetition_flag']
    assert not metrics.repetition('A finite reindexing transforms the sum into the desired equality.')['repetition_flag']


def test_cli_replay_matrix_and_inspect(tmp_path, upstream, monkeypatch, capsys):
    # Run in a normal installed infer-stack environment; the core transport
    # tests also run independently when CLI dependencies are unavailable.
    pytest.importorskip('kwconf')
    pytest.importorskip('ubelt')
    from infer_stack.cli.commands_experiment import ReplayInspectCLI, ReplayRunCLI
    from infer_stack._log import logger
    monkeypatch.setattr('infer_stack._log.configure_logging', lambda: logger)
    url, calls = upstream
    source = tmp_path / 'request.json'
    body = json.dumps(PAYLOAD, indent=3).encode()
    source.write_bytes(body)
    matrix = tmp_path / 'matrix.yaml'
    matrix.write_text('variants:\n  baseline: {}\n  warm:\n    temperature: 1.2\n')
    root = tmp_path / 'runs'
    assert ReplayRunCLI.main(argv=[str(source), '--base-url', url, '--matrix', str(matrix),
                                    '--output', str(root)]) == 0
    assert len(calls) == 2 and calls[0][0] == body
    assert json.loads(calls[1][0])['temperature'] == 1.2
    # The root also owns a persistent lock file, not a run artifact.
    assert (root / '.writer.lock').is_file()
    (run,) = (p for p in root.glob('run-*') if p.is_dir())
    report = json.loads((run / 'report.json').read_text())
    assert [r['reasoning_flagged'] for r in report['summary']] == [1, 0]
    capsys.readouterr()
    assert ReplayInspectCLI.main(argv=[str(run), '--json']) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2 and all(r['status'] == 'complete' for r in rows)


def test_sse_framing_is_independent_of_chat_schema():
    decoder = SSEDecoder()
    assert list(decoder.feed(b': comment\r\ndata: first\r\nda')) == []
    assert decoder.partial
    assert list(decoder.feed(b'ta: second\n\n\n')) == [b'first\nsecond']
    assert not decoder.partial
    assert list(decoder.feed(b'data: incomplete\n')) == []
    assert decoder.partial


def test_private_store_uses_separate_root_and_quota(tmp_path, monkeypatch):
    prod = tmp_path / 'production'
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(prod))
    monkeypatch.setenv('INFER_STACK_CONFIG_DIR', str(prod / 'config'))
    monkeypatch.delenv('INFER_STACK_EXPERIMENT_DIR', raising=False)
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'xdg'))
    assert default_root() == tmp_path / 'xdg/infer_stack_experiments/replay'
    root = tmp_path / 'private'
    monkeypatch.setenv('INFER_STACK_EXPERIMENT_DIR', str(root))
    assert default_root() == root / 'replay'
    with TraceStore(default_root(), max_bytes=20) as store:
        trace = store.begin(b'12345')
        trace.append(b'abcde')
        trace.close()
        assert store.used_bytes == 10
        with pytest.raises(StorageLimit):
            store.begin(b'12345678901')
        assert len(list(store.root.glob('case-*'))) == 1
        with pytest.raises(OSError):
            with TraceStore(store.root):
                pass
        store.discard(trace.path)
        assert store.used_bytes == 0
        retained = store.begin(b'1234567890')
        retained.close()
    with TraceStore(default_root(), max_bytes=20) as store:
        assert store.used_bytes == 10
        with pytest.raises(StorageLimit):
            store.begin(b'x' * 11)
    assert not prod.exists()
    assert inspect_traces(tmp_path / 'nonexistent') == []
    assert not (tmp_path / 'nonexistent').exists()


def test_store_budget_concurrent_writers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    with TraceStore(tmp_path, max_bytes=100) as store:
        def begin(_):
            try:
                return store.begin(b'x' * 25).path
            except StorageLimit:
                return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(pool.map(begin, range(20)))
        assert sum(p is not None for p in paths) == 4
        assert store.used_bytes == 100
        assert len(list(tmp_path.glob('case-*'))) == 4


@pytest.mark.parametrize('midstream', [False, True])
def test_capture_quota_does_not_break_upstream_response(tmp_path, upstream, midstream):
    url, calls = upstream
    body = json_bytes(PAYLOAD)
    budget = len(body) + 32 if midstream else len(body) - 1
    with TraceStore(tmp_path, max_bytes=budget) as store, running(
            make_recorder(ChatEndpoint(url, timeout=5), store, keep='all')) as recorder:
        for _ in range(2):
            r = requests.post(recorder + '/chat/completions', data=body,
                              headers={'Content-Type': 'application/json'}, timeout=5)
            assert r.status_code == 200 and r.content == stream()
        assert len(calls) == 2 and store.used_bytes <= budget
        cases = list(tmp_path.glob('case-*'))
        if midstream:
            assert len(cases) == 1
            meta = json.loads((cases[0] / 'manifest.json').read_text())
            assert meta['capture_status'] == 'quota_exceeded' and meta['status'] == 'not_observed'
            assert inspect_traces(tmp_path)[0]['capture_status'] == 'quota_exceeded'
        else:
            assert not cases


def test_recorder_disk_failure_is_not_inference_failure(tmp_path, upstream, monkeypatch):
    from infer_stack.experimental.replay.store import TraceWriter
    url, calls = upstream
    def broken_append(self, chunk):
        raise OSError('simulated disk failure')
    monkeypatch.setattr(TraceWriter, 'append', broken_append)
    with TraceStore(tmp_path) as store, running(make_recorder(ChatEndpoint(url, timeout=5), store)) as recorder:
        r = requests.post(recorder + '/chat/completions', json=PAYLOAD, timeout=5)
        assert r.status_code == 200 and r.content == stream()
        assert len(calls) == 1
        (row,) = inspect_traces(tmp_path)
        assert row['capture_status'] == 'storage_error'
        assert row['status'] == 'not_observed'


def test_runner_is_reusable_and_stops_on_capture_failure(tmp_path, upstream):
    url, calls = upstream
    body = json.dumps(PAYLOAD, indent=3).encode()
    sources = [(body, PAYLOAD)]
    variants = {'baseline': {}, 'warm': {'temperature': 1.2}}
    trials = list(runner.plan_trials(sources, variants))
    assert trials[0].body == body
    assert json.loads(trials[1].body)['temperature'] == 1.2
    with TraceStore(tmp_path / 'complete') as store:
        run, report = runner.run_trials(ChatEndpoint(url, timeout=5), store, iter(trials), expected_tool='ctx_read')
        assert report['status'] == 'complete'
        assert [r['reasoning_flagged'] for r in report['summary']] == [1, 0]
        assert len(inspect_traces(run)) == 2
    assert len(calls) == 2
    with TraceStore(tmp_path / 'capped', max_bytes=len(body)+32) as store:
        run, report = runner.run_trials(ChatEndpoint(url, timeout=5), store, iter(trials))
        assert report['status'] == 'incomplete' and report['stopped'] == 'quota_exceeded'
        assert len(inspect_traces(run)) == 1
    assert len(calls) == 3  # never send the second trial with a failed store


def test_normal_cli_does_not_import_replay_or_create_state(tmp_path):
    pytest.importorskip('kwconf')
    pytest.importorskip('ubelt')
    env = {**os.environ, 'INFER_STACK_EXPERIMENT_DIR': str(tmp_path / 'experiments'),
           'INFER_STACK_DATA_DIR': str(tmp_path / 'prod-data'),
           'INFER_STACK_CONFIG_DIR': str(tmp_path / 'prod-config')}
    code = '''
import sys
from infer_stack.cli import ManageCLI
from infer_stack.cli.commands_experiment import ExperimentModalCLI
from infer_stack.cli.commands_benchmark import BenchmarkModalCLI
assert ManageCLI.experiment is ExperimentModalCLI
assert not hasattr(BenchmarkModalCLI, 'replay')
assert not any(n.startswith('infer_stack.experimental.replay') for n in sys.modules)
'''
    subprocess.run([sys.executable, '-c', code], env=env, check=True)
    assert not (tmp_path / 'experiments').exists()


def test_research_import_boundary():
    # Static import guard for the new feature only. Existing unrelated legacy
    # experimental utilities are not redesigned here. CLI registration is
    # the sole allowed production-side import of the research implementation.
    import ast
    root = Path(__file__).resolve().parents[1] / 'infer_stack'
    for path in root.rglob('*.py'):
        rel = path.relative_to(root)
        if rel.parts[0] == 'experimental' or rel.as_posix() == 'cli/commands_experiment.py':
            continue
        for node in ast.walk(ast.parse(path.read_text(), filename=str(rel))):
            if isinstance(node, ast.Import):
                assert not any('experimental.replay' in a.name for a in node.names), rel
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                assert 'experimental.replay' not in module, rel
                if module.endswith('experimental'):
                    assert not any(a.name == 'replay' for a in node.names), rel
