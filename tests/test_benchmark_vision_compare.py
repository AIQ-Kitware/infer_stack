"""Paired vision benchmarks use one lease and preserve incomplete observations."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from infer_stack.benchmark import hardware, ledger, report, runner, workload
from infer_stack.vision import VISION_WORKLOAD, solid_color


@pytest.fixture
def bench(tmp_path, monkeypatch):
    calls = []
    image = solid_color('blue', size=512)
    dep = NS(id='deployment', assigned_gpus=[1], demand=1, served={'a': {}},
             engine='llama.cpp', spec={'runtime': {'max_model_len': 8192}})
    endpoint_request = NS(spec=dep.spec, served={'supports_vision': True})
    endpoint = NS(alias='a', managed=True, protocol='chat',
                  to_request=lambda: endpoint_request)
    class Controller:
        backend = NS(inventory={}, connection_info=lambda: True)
        ledger = NS(status=lambda: ([], [dep]), active_endpoint_leases=lambda name: [])
        def acquire(self, owner, requests, **kwargs):
            calls.append(('acquire', kwargs))
            assert requests == [endpoint_request]
            return NS(lease=NS(id='benchmark-lease'), deployments=[dep],
                      reconcile=NS(publication_pending=False),
                      released_on_timeout=False, wait=NS(ready=True))
        def release_leases(self, ids, *, evict):
            calls.append(('release', ids, evict))
            return NS(reconcile=NS(publication_pending=False))
    controller = Controller()
    def request(url, key, model, text, **kw):
        has_image = kw.get('image') is not None
        if has_image:
            assert kw['image'] == image
        calls.append(('request', has_image, text, kw['max_tokens']))
        return {'prompt_tokens': 25 * len(text.splitlines()) + (500 if has_image else 0),
                'completion_tokens': kw['max_tokens'],
                'ttft_seconds': 2.0 if has_image else 1.0,
                'stream_tps_estimate': 80.0 if has_image else 100.0,
                'e2e_completion_tps': 40.0 if has_image else 50.0}
    def descriptor(*args):
        return {'base_url': 'http://h/v1', 'endpoints': {'a': 'a'},
                'serving_provenance': {'a': {'digest': 'same'}},
                'api_key': 'do-not-log'}
    # No live GPU or server; still use the real runner, ledger, and report.
    monkeypatch.setattr(hardware, 'gpu_facts', lambda *a: [])
    monkeypatch.setattr(hardware, 'image_facts', lambda *a: {'image_id': 'sha256:same'})
    monkeypatch.setattr(hardware, 'host_memory_snapshot', lambda: {})
    path = tmp_path / 'observations.jsonl'
    def run(**kw):
        options = dict(descriptor_for=descriptor, contexts=[2048, 4096], repeats=2,
                       generation_tokens=256, request_timeout=5,
                       request_fn=request, image=image, compare_vision=True)
        options.update(kw)
        return runner.benchmark_endpoint(controller, endpoint, NS(timeout=10),
                                         path, 'run', {'hostname': 'host'}, **options)
    return NS(run=run, calls=calls, path=path, image=image, dep=dep,
              controller=controller, endpoint_request=endpoint_request, request=request)


def test_one_acquisition_two_workloads_and_paired_report(bench, tmp_path):
    publisher = report.LiveReport(tmp_path / 'report', 'run')
    assert publisher.start() is None
    html = publisher.directory / 'report.html'
    assert bench.run(on_record=publisher.record) == 0
    records = ledger.read([bench.path])
    trials = [r for r in records if r['kind'] == 'trial']
    assert len(trials) == 24
    assert len([c for c in bench.calls if c[0] == 'acquire']) == 1
    assert bench.calls[-1] == ('release', ['benchmark-lease'], True)
    ttl = bench.calls[0][1]['ttl_seconds']
    assert ttl >= 2 * 10 + 2 * (2 * 2 * 3 + 3) * 5
    assert len([r for r in records if r['kind'] == 'endpoint' and r['status'] == 'ready']) == 1
    assert len([r for r in records if r['kind'] == 'calibration' and r['status'] == 'ready']) == 2
    assert [r['vision_mode'] for r in trials] == ['text'] * 12 + ['vision'] * 12
    assert {r['deployment_id'] for r in trials} == {'deployment'}
    assert len({r['vision_comparison'] for r in trials}) == 1
    assert all(r['settings']['workload'] == workload.WORKLOAD and 'image' not in r['settings'] for r in trials[:12])
    assert all(r['settings']['workload'] == VISION_WORKLOAD and r['settings']['image'] == bench.image.metadata() for r in trials[12:])
    assert trials[0]['seed'] != trials[12]['seed']
    for mode in (False, True):
        requests = [c for c in bench.calls if c[0] == 'request' and c[1] is mode]
        assert len(requests) == 14
        assert [c[3] for c in requests[:2]] == [1, 1]
        for fresh, exact, extended in zip(requests[2::3], requests[3::3], requests[4::3]):
            assert fresh[2] == exact[2]
            assert extended[2].startswith(fresh[2])
    pairs = report.summarize_vision_comparisons(records)
    assert len(pairs) == 6
    assert all(r['paired_ok'] == r['planned_pairs'] == 2 for r in pairs)
    assert all(r['ttft_change_pct'] == 100 and r['stream_tps_change_pct'] == pytest.approx(-20) for r in pairs)
    assert 'Text vs image comparison' in html.read_text()
    assert (html.parent / 'vision-comparison.csv').exists()
    assert 'Text vs image comparison' in (html.parent / 'report.md').read_text()
    assert 'do-not-log' not in bench.path.read_text()
    assert 'data:image' not in bench.path.read_text()
    assert len(publisher.records) == len(records)


def test_vision_failure_has_no_fabricated_pairs(bench):
    def request(*args, **kw):
        if kw.get('image') is not None and kw['max_tokens'] > 1:
            raise RuntimeError('HTTP 500')
        return bench.request(*args, **kw)
    assert bench.run(request_fn=request) == 4
    records = ledger.read([bench.path])
    comparisons = report.summarize_vision_comparisons(records)
    assert len(comparisons) == 6
    assert all(r['planned_pairs'] == r['text_ok'] == 2 for r in comparisons)
    assert all(r['paired_ok'] == r['vision_ok'] == 0 and r['ttft_change_pct'] is None for r in comparisons)
    assert bench.calls[-1][0] == 'release'


def test_calibration_failure_still_runs_other_mode(bench):
    def request(*args, **kw):
        if kw.get('image') is None:
            raise RuntimeError('HTTP 500')
        return bench.request(*args, **kw)
    assert bench.run(request_fn=request) == 1
    records = ledger.read([bench.path])
    assert any(r['kind'] == 'endpoint' and r['status'] == 'failed' and r['vision_mode'] == 'text' for r in records)
    pairs = report.summarize_vision_comparisons(records)
    assert all(r['text_ok'] == r['paired_ok'] == 0 and r['vision_ok'] == 2 for r in pairs)
    assert bench.calls[-1][0] == 'release'


@pytest.mark.parametrize('conflict', ['preexisting', 'race', 'disabled'])
def test_refuses_other_leases_and_explicit_text_only(bench, conflict):
    if conflict == 'preexisting':
        bench.controller.ledger.active_endpoint_leases = lambda name: [NS(id='other')]
    elif conflict == 'race':
        bench.dep.demand = 2
    else:
        bench.endpoint_request.served['supports_vision'] = False
    assert bench.run() == 1
    assert not any(c[0] == 'request' for c in bench.calls)
    if conflict == 'race':
        assert bench.calls[-1] == ('release', ['benchmark-lease'], True)
    else:
        assert not bench.calls
    assert not any(r['paired_ok'] for r in report.summarize_vision_comparisons(ledger.read([bench.path])))


def test_cancellation_keeps_text_and_releases_own_lease(bench):
    def request(*args, **kw):
        if kw.get('image') is not None:
            raise KeyboardInterrupt
        return bench.request(*args, **kw)
    with pytest.raises(KeyboardInterrupt):
        bench.run(request_fn=request)
    assert bench.calls[-1] == ('release', ['benchmark-lease'], True)
    pairs = report.summarize_vision_comparisons(ledger.read([bench.path]))
    assert all(r['text_ok'] == 2 and r['paired_ok'] == 0 for r in pairs)


def test_report_never_matches_across_runs_or_placements(bench):
    assert bench.run() == 0
    records = ledger.read([bench.path])
    edited = deepcopy(records)
    for r in edited:
        if r.get('vision_mode') == 'vision':
            r['assigned_gpu_indices'] = [0]
    assert all(r['paired_ok'] == 0 for r in report.summarize_vision_comparisons(edited))
    for r in edited:
        if r.get('vision_mode') == 'vision':
            r['run_id'] = 'different-run'
    assert all(r['paired_ok'] == 0 for r in report.summarize_vision_comparisons(edited))


def test_missing_metrics_are_not_zero(bench):
    assert bench.run() == 0
    records = ledger.read([bench.path])
    for row in records:
        if row.get('vision_mode') == 'vision' and row.get('kind') == 'trial':
            row['metrics'].pop('stream_tps_estimate')
    pairs = report.summarize_vision_comparisons(records)
    assert all(r['paired_ok'] == 2 and r['stream_tps_change_pct'] is None
               and r['text_stream_tps_estimate'] is None and r['vision_stream_tps_estimate'] is None for r in pairs)


def test_explicit_image_required_by_runner(bench):
    with pytest.raises(ValueError, match='requires an image'):
        bench.run(image=None)
    assert not bench.calls


def test_skipped_context_coverage_and_paired_subset(bench):
    assert bench.run(contexts=[2048, 8192]) == 0
    records = ledger.read([bench.path])
    for row in records:
        if (row.get('kind') == 'trial' and row.get('target_context') == 2048
                and row.get('vision_mode') == 'vision' and row['repeat'] == 1):
            row['status'] = 'failed'
        if (row.get('kind') == 'trial' and row.get('target_context') == 2048
                and row.get('vision_mode') == 'text' and row['repeat'] == 1):
            row['metrics']['ttft_seconds'] = 999
    pairs = report.summarize_vision_comparisons(records)
    valid = [r for r in pairs if r['target'] == 2048]
    skipped = [r for r in pairs if r['target'] == 8192]
    assert len(valid) == len(skipped) == 3
    assert all(r['text_ok'] == 2 and r['vision_ok'] == r['paired_ok'] == 1 for r in valid)
    assert all(r['text_ttft_seconds'] == 1 and r['ttft_change_pct'] == 100 for r in valid)
    assert all(r['planned_pairs'] == 2 and r['text_ok'] == r['vision_ok'] == r['paired_ok'] == 0 for r in skipped)


@pytest.mark.parametrize('capacity', [True, False])
def test_placement_failure_reports_details_locally(bench, capsys, benchmark_logs, capacity):
    from infer_stack.leasing.backend import PlacementError

    detail = 'gpus [1] already in use' if capacity else 'render failure: private-config-value'
    def refused(*args, **kwargs):
        raise PlacementError(['deployment'], [detail], capacity=capacity)

    bench.controller.acquire = refused
    assert bench.run() == 1
    output = '\n'.join(msg for level, msg in benchmark_logs if level == 'ERROR')
    assert detail not in capsys.readouterr().out
    assert 'refused' in output
    assert detail in output
    assert 'infer-stack leases' in output
    records = ledger.read([bench.path])
    assert len(records) == 1
    row, = records
    assert row['kind'] == 'endpoint' and row['status'] == 'failed'
    assert row['error_type'] == 'PlacementError'
    assert row['placement_capacity'] is capacity
    assert row['reason'] != 'PlacementError'
    assert detail not in bench.path.read_text()
    assert not bench.calls  # refused before acquiring any lease or sending requests
