"""No Docker or GPU: exercise the opt-in live harness's safety and evidence checks."""
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dev.e2e_tests import workload_gpu as w


def lease(name, lid='lease-1', owner='infer-stack:workload:default'):
    return dict(id=lid, owner=owner, state='active', endpoints=[name])


def instance(name, gpu, **overrides):
    return dict(id='container-' + name, started='initial', restarts=0,
                serves=[name], gpus=gpu, state='running', all_gpus=False,
                runtime='docker', **overrides)


def test_refuses_foreign_and_duplicate_leases():
    status = {'leases': [lease('a')]}
    assert w.active_for(status, 'infer-stack:workload:default') == {'a': 'lease-1'}
    status['leases'].append(lease('b', 'lease-2', 'other-owner'))
    with pytest.raises(w.TestFailure, match='other active leases'):
        w.active_for(status, 'infer-stack:workload:default')
    status['leases'][-1] = lease('a', 'lease-2')
    with pytest.raises(w.TestFailure, match='duplicate'):
        w.active_for(status, 'infer-stack:workload:default')


def test_actual_placement_and_continuity():
    before = {'a': instance('a', [0])}
    after = w.physical_rows([before['a'], instance('b', [1])], ['a', 'b'], {'a': [0], 'b': [1]})
    w.check_retained(before, after, {'a': '1'}, {'a': '1', 'b': '2'})
    with pytest.raises(w.TestFailure, match='actual GPUs'):
        w.physical_rows([instance('a', [0])], ['a'], {'a': [1]})
    with pytest.raises(w.TestFailure, match='lease replaced'):
        w.check_retained(before, after, {'a': '1'}, {'a': '3'})
    with pytest.raises(w.TestFailure, match='container changed'):
        w.check_retained(before, {'a': {**after['a'], 'started': 'new'}}, {'a': '1'}, {'a': '1'})


def test_compute_memory_attributed_to_container(monkeypatch):
    monkeypatch.setattr(w, 'query_smi', lambda *_: [
        {'gpu_uuid': 'a', 'pid': '321', 'used_gpu_memory': '1024'},
        {'gpu_uuid': 'b', 'pid': '321', 'used_gpu_memory': '2048'},
        {'gpu_uuid': 'b', 'pid': '654', 'used_gpu_memory': '4096'},
    ])
    monkeypatch.setattr(w.subprocess, 'check_output', lambda *_a, **_kw: 'PID\n321\n')
    evidence = w.gpu_process_evidence({'q': instance('q', [0, 1])}, [
        {'uuid': 'a', 'index': '0'}, {'uuid': 'b', 'index': '1'}], {})
    assert evidence == {'q': {0: 1024, 1: 2048}}


def test_gpu_monitor_tracks_headroom_and_failure(tmp_path, monkeypatch):
    monitor = w.Monitor(tmp_path / 'gpu.jsonl', 1)
    monitor.stage = 'dual'
    data = [{'index': '0', 'memory.free': '3000'}]
    monkeypatch.setattr(w, 'query_smi', lambda *_: data)
    file = io.StringIO()
    monitor.sample(file)
    data[0]['memory.free'] = '400'
    monitor.sample(file)
    data.clear()
    monitor.sample(file)
    assert monitor.summary() == {'samples': 2, 'errors': 1,
                                 'minimum_free_mib': [{'stage': 'dual', 'gpu': '0', 'mib': 400}]}
    assert json.loads(file.getvalue().splitlines()[-1])['error']


@pytest.mark.parametrize('failure', [False, True])
def test_restores_workload_after_test(tmp_path, monkeypatch, failure):
    args = SimpleNamespace(slot='default', breeze=['b0', 'b1'], qwen=['q0', 'q1', 'qd'],
                           sample_interval=1, repeat_breeze=False, benchmark=False)
    expected = {'b0': [0], 'b1': [1], 'q0': [0], 'q1': [1], 'qd': [0, 1]}
    h = w.Harness(args, tmp_path, expected, 'http://127.0.0.1:12345', Mock())
    initial = {'b0': '1', 'q1': '2'}
    h.leases = lambda: initial
    h.ps = lambda: [instance('b0', [0]), instance('q1', [1])]
    monkeypatch.setattr(w, 'query_smi', lambda *_: [{'index': '0'}, {'index': '1'}])
    monkeypatch.setattr(w.subprocess, 'check_output', lambda *_a, **_kw: 'topology')
    h.monitor = Mock()
    h.monitor.count = 10
    h.monitor.errors = 0
    h.monitor.__enter__ = Mock(return_value=h.monitor)
    h.monitor.__exit__ = Mock(return_value=False)
    h.monitor.summary.return_value = {}
    h.switch = Mock(return_value=initial)

    def step(label, names, previous=None):
        h.changed = True
        if label == 'qwen-dual' and failure:
            raise w.TestFailure('dual failed')

    h.step = step
    if failure:
        with pytest.raises(w.TestFailure, match='dual failed'):
            h.run()
    else:
        h.run()
    h.switch.assert_called_once_with(['b0', 'q1'])
    assert h.report['restoration'] == 'passed'


def test_model_buffer_log_projection(monkeypatch):
    text = ('load: CUDA0 model buffer size = 1234.50 MiB\n'
            'load: CUDA1 model buffer size = 987.25 MiB\n'
            'irrelevant text that must not be exported\n')
    monkeypatch.setattr(w.subprocess, 'run', lambda *_a, **_kw: SimpleNamespace(stdout=text))
    assert w.llama_model_buffers(instance('q', [0, 1]), {}) == [
        {'device': 'CUDA0', 'mib': 1234.50}, {'device': 'CUDA1', 'mib': 987.25}]


def test_performance_suite_has_matched_tensor_and_layer_cases():
    from dev.e2e_tests.qwen_performance import performance_suite
    from infer_stack.benchmark.campaign import public_edits
    args = SimpleNamespace(qwen=['first', 'second', 'both'], contexts='8192,57344',
                           generation_tokens=512, repeats=1, timeout=600)
    pins = {'first': [4], 'second': [7], 'both': [4, 7]}
    command = ['--model-url', 'pinned', '--ctx-size', '{max_model_len}', '--fit', 'on']
    endpoints = {name: {'model': 'same', 'runtime': {'image': 'same', 'command': command}}
                 for name in args.qwen}
    suite = performance_suite(args, pins, endpoints)
    cases = suite['endpoints']
    assert len(cases) == 22
    for case in cases:
        changes = case['set']
        assert changes['placement.gpu_indices'] == pins[case['profile']]
        assert all(public_edits(changes).get(k) == v for k, v in changes.items()
                   if k != 'runtime.command')
    tensor = next(c['set'] for c in cases if c['set']['runtime.env.LLAMA_ARG_SPLIT_MODE'] == 'tensor')
    assert tensor['runtime.command'][-2:] == ['--fit', 'off']
    assert command[-2:] == ['--fit', 'on']
    assert tensor['runtime.env.LLAMA_ARG_CACHE_TYPE_K'] == 'f16'
    assert tensor['runtime.env.LLAMA_ARG_CACHE_TYPE_V'] == 'f16'
    assert any(c['profile'] == 'both' and
               c['set']['runtime.max_model_len'] == tensor['runtime.max_model_len'] and
               c['set']['runtime.env.LLAMA_ARG_CACHE_TYPE_K'] == 'f16' and
               c['set']['runtime.env.LLAMA_ARG_SPLIT_MODE'] == 'layer' for c in cases)
    assert public_edits({'runtime.env.LLAMA_ARG_TENSOR_SPLIT': 'not-a-ratio'}) == {}


def test_tensor_command_preserves_recipe():
    from dev.e2e_tests.qwen_performance import _tensor_command
    assert _tensor_command(['--fit=on', '--ctx-size', '65536']) == ['--fit=off', '--ctx-size', '65536']
    assert _tensor_command(['--ctx-size', '65536'])[-2:] == ['--fit', 'off']
    with pytest.raises(ValueError, match='ambiguous'):
        _tensor_command(['--fit', 'on', '--fit', 'off'])


def test_screen_prioritizes_multigpu_and_limits_time():
    from dev.e2e_tests.qwen_performance import performance_suite
    args = SimpleNamespace(qwen=['first', 'second', 'both'], contexts='8192,28672',
                           generation_tokens=512, repeats=1, timeout=1800)
    pins = {'first': [4], 'second': [7], 'both': [7, 4]}
    command = ['--ctx-size', '{max_model_len}', '--fit', 'on']
    endpoints = {name: {'model': 'same', 'runtime': {'image': 'same', 'command': command}}
                 for name in args.qwen}
    suite = performance_suite(args, pins, endpoints, screening=True)
    cases = suite['endpoints']
    assert len(cases) == 6
    assert [c['profile'] for c in cases] == ['second'] + ['both'] * 5
    assert [c['set']['runtime.max_model_len'] for c in cases] == [131072, 131072, 196608, 65536, 65536, 131072]
    assert cases[3]['set']['runtime.env.LLAMA_ARG_CACHE_TYPE_K'] == 'f16'
    assert cases[4]['set']['runtime.env.LLAMA_ARG_SPLIT_MODE'] == 'tensor'
    assert cases[5]['set']['runtime.env.LLAMA_ARG_TENSOR_SPLIT'] == '2,1'
    assert suite['execution']['timeout'] == 180
    assert suite['execution']['request_timeout'] == 90


def test_budget_cooperatively_stops_child(monkeypatch):
    proc = Mock()
    proc.wait.side_effect = [w.subprocess.TimeoutExpired('bench', 900), 130]
    manager = Mock()
    manager.__enter__ = Mock(return_value=proc)
    manager.__exit__ = Mock(return_value=False)
    popen = Mock(return_value=manager)
    monkeypatch.setattr(w.subprocess, 'Popen', popen)
    assert w.run_benchmark_child(['bench'], budget_seconds=900, logger=Mock()) == (130, True)
    assert popen.call_args.kwargs['start_new_session']
    proc.send_signal.assert_called_once_with(w.signal.SIGINT)
    proc.kill.assert_not_called()
    assert proc.wait.call_args_list[0].kwargs == {'timeout': 900}
    assert proc.wait.call_args_list[1].kwargs == {}


def test_keyboard_interrupt_reaps_benchmark(monkeypatch):
    proc = Mock()
    proc.wait.side_effect = [KeyboardInterrupt(), 130]
    manager = Mock()
    manager.__enter__ = Mock(return_value=proc)
    manager.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(w.subprocess, 'Popen', Mock(return_value=manager))
    with pytest.raises(KeyboardInterrupt):
        w.run_benchmark_child(['bench'], logger=Mock())
    proc.send_signal.assert_called_once_with(w.signal.SIGINT)
    proc.kill.assert_not_called()
    assert proc.wait.call_count == 2


def test_stop_matches_exact_report(tmp_path):
    from dev.e2e_tests.stop_workload_benchmark import matches_benchmark
    cmd = ['/bin/python', '/bin/infer-stack', 'benchmark', 'run',
           '--results', str(tmp_path / 'benchmark-observations.jsonl'),
           '--archive', str(tmp_path / 'benchmark.zip')]
    assert matches_benchmark(cmd, tmp_path)
    assert not matches_benchmark(cmd, tmp_path / 'different')
    assert not matches_benchmark(cmd[:2] + ['catalog', 'run'] + cmd[4:], tmp_path)
    assert not matches_benchmark(cmd[:-1], tmp_path)


def test_refinement_is_matched_and_keeps_explicit_pins():
    from dev.e2e_tests.qwen_performance import performance_suite, REFINE_CONTEXTS
    args = SimpleNamespace(qwen=['first', 'second', 'both'], contexts=REFINE_CONTEXTS,
                           generation_tokens=512, repeats=1, timeout=1800)
    pins = {'first': [4], 'second': [7], 'both': [7, 4]}
    endpoints = {name: {'model': 'same', 'runtime': {'image': 'same',
                 'command': ['--ctx-size', '{max_model_len}', '--fit', 'on']}}
                 for name in args.qwen}
    suite = performance_suite(args, pins, endpoints, screening=True, screen_stage='refine')
    assert suite['name'] == 'qwen-speed-context-refine'
    assert suite['workload']['contexts'] == [8192, 28672, 57344]
    cases = suite['endpoints']
    assert len(cases) == 5
    a, b, auto, single, long = [c['set'] for c in cases]
    k, v = 'runtime.env.LLAMA_ARG_CACHE_TYPE_K', 'runtime.env.LLAMA_ARG_CACHE_TYPE_V'
    ratio = 'runtime.env.LLAMA_ARG_TENSOR_SPLIT'
    assert a == {**b, k: 'f16', v: 'f16'}
    assert a == {**auto, ratio: '2,1'}
    assert single['placement.gpu_indices'] == [7]
    assert long == {**a, 'runtime.max_model_len': 196608}
    assert all(c['set']['runtime.env.LLAMA_ARG_SPLIT_MODE'] == 'layer' for c in cases)
    assert suite['execution']['timeout'] == 180


def test_long_session_prioritizes_near_full_context_and_matches_precision():
    from dev.e2e_tests.qwen_performance import LONG_SESSION_CONTEXTS, performance_suite
    args = SimpleNamespace(qwen=['first', 'second', 'both'], contexts=LONG_SESSION_CONTEXTS,
                           generation_tokens=512, repeats=1, timeout=1800)
    pins = {'first': [4], 'second': [7], 'both': [7, 4]}
    endpoints = {name: {'model': 'same', 'runtime': {'image': 'same',
                 'command': ['--ctx-size', '{max_model_len}', '--fit', 'on']}}
                 for name in args.qwen}
    suite = performance_suite(args, pins, endpoints, screening=True, screen_stage='long-session')
    assert suite['name'] == 'qwen-long-session-screen'
    assert suite['workload']['contexts'] == [147456, 98304]
    assert [c['profile'] for c in suite['endpoints']] == ['both', 'both', 'second']
    q8, f16, single = [c['set'] for c in suite['endpoints']]
    k, v = 'runtime.env.LLAMA_ARG_CACHE_TYPE_K', 'runtime.env.LLAMA_ARG_CACHE_TYPE_V'
    assert q8[k] == q8[v] == 'q8_0'
    assert f16 == {**q8, k: 'f16', v: 'f16'}
    assert q8['runtime.max_model_len'] == 196608
    assert single == {**q8, 'runtime.max_model_len': 131072, 'placement.gpu_indices': [7]}
    assert 'runtime.env.LLAMA_ARG_TENSOR_SPLIT' not in q8
    assert suite['execution']['timeout'] == 180
    assert suite['execution']['request_timeout'] == 240
    endpoints['both']['runtime']['env'] = {'LLAMA_ARG_TENSOR_SPLIT': '1,2'}
    with pytest.raises(ValueError, match='automatically balanced'):
        performance_suite(args, pins, endpoints, screening=True, screen_stage='long-session')
