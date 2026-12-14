"""Portable benchmark cases, durable admission and result interchange."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import zipfile

import pytest

from infer_stack.benchmark import bundle, campaign, execution, hardware, ledger, report, runner
from infer_stack.hardware import simulate_inventory
from infer_stack.leasing import Catalog
from infer_stack.leasing.routes import RoutePlan
from test_leasing_profile import cat, controller

PROFILE = 'qwen4-35b-a3b-unsloth-iq4-xs-128k-f16-eager-vision'


def test_bundled_profile_matrix():
    cases = campaign.compile_cases(None, simulate_inventory('2x24'), [{
        'profile': PROFILE,
        'matrix': {'runtime.max_model_len': [131072, 196608],
                   'runtime.env.LLAMA_ARG_CACHE_TYPE_K': ['f16', 'q8_0'],
                   'runtime.env.LLAMA_ARG_CACHE_TYPE_V': {'match': 'runtime.env.LLAMA_ARG_CACHE_TYPE_K'}},
    }], campaign_id='study', portable=True)
    assert len(cases) == len({c.endpoint.alias for c in cases}) == 4
    for c in cases:
        request = c.endpoint.to_request()
        runtime = request.spec['runtime']
        assert runtime['max_model_len'] == c.changes['runtime.max_model_len']
        assert runtime['env']['LLAMA_ARG_CACHE_TYPE_K'] == runtime['env']['LLAMA_ARG_CACHE_TYPE_V']
        assert request.served['supports_vision'] is True
        assert '--no-mmproj' not in runtime['command']
        assert request.sharing == 'dedicated'
        assert campaign.placement_preview(c, simulate_inventory('2x24'), allowed_gpus=[1])['compatible']
    assert len(campaign.compile_cases(None, simulate_inventory('2x24'), [PROFILE], campaign_id='study')) == 1


def test_matrix_validation_and_private_overrides():
    assert campaign.parse_edits(['runtime.max_model_len=196608']) == {'runtime.max_model_len': 196608}
    with pytest.raises(ValueError, match='cycle'):
        list(campaign.expand_matrix({}, {'a': {'match': 'b'}, 'b': {'match': 'a'}}))
    with pytest.raises(ValueError, match='exceeds'):
        list(campaign.expand_matrix({}, {'a': list(range(257))}))
    original = cat('base', placement={'gpu_indices': [0]}, runtime={'env': {'PRIVATE_ENV': 'private-value'}})
    endpoint, fragment = campaign.derive(original, 'base', {'runtime.max_model_len': 2048,
        'runtime.env.SECRET': 'private-value'}, portable=True)
    assert original['endpoints']['base']['placement']['gpu_indices'] == [0]
    assert not (endpoint.to_request().spec.get('placement') or {}).get('gpu_indices')
    public = campaign.Case('base', 'c', endpoint, fragment, {'runtime.env.SECRET': 'private-value'}, endpoint.semantic_key()).public()
    assert 'private-value' not in json.dumps(public)
    assert 'SECRET' not in json.dumps(public)
    assert 'PRIVATE_ENV' not in json.dumps(public)


@pytest.mark.parametrize('key, invalid, valid', [
    ('generation_tokens', [True, 1.5, 0, []], 128),
    ('repeats', [False, 1.5, 0, []], 2),
    ('timeout', [True, '1', 0, float('inf'), []], 1.5),
    ('request_timeout', [False, '1', -1, float('nan'), []], 2.5),
])
def test_workload_numeric_types(key, invalid, valid):
    for value in invalid:
        with pytest.raises(ValueError, match=key):
            campaign.workload_options({key: value})
    assert campaign.workload_options({key: valid})[key] == valid


def test_transient_admission_and_scoped_cleanup(tmp_path):
    original = Catalog.from_dict(cat('base'))
    db, ctl = controller(tmp_path, catalog=original)
    existing = ctl.acquire('other', original.resolve_names(['base']), wait=False)
    invocation = ctl.invocation_profile()
    endpoint, fragment = campaign.derive(original.source, 'base', {'runtime.max_model_len': 2048}, portable=True)
    new = ctl.acquire('benchmark', [endpoint.to_request()], wait=False,
                      catalog_sources=[original.source, fragment])
    assert new.lease.endpoints == [endpoint.alias]
    assert ctl.invocation_profile() == invocation
    assert endpoint.alias in ctl.backend.catalog.endpoints
    assert db.active_endpoint_leases('base')[0].id == existing.lease.id
    ctl.release_leases([new.lease.id], evict=True)
    plan = ctl.plan_route_prune()
    assert endpoint.alias in plan.dropped
    ctl.commit_route_prune(RoutePlan(dropped=[endpoint.alias]))
    assert endpoint.alias not in ctl.backend.catalog.endpoints
    assert db.active_endpoint_leases('base')[0].id == existing.lease.id


@pytest.fixture
def run_campaign(tmp_path, monkeypatch):
    # Real compiler, runner, ledger, report, bundle, resume; fake deployment
    # and inference I/O. Separate test exercises real controller admission.
    original = Catalog.from_dict(cat('base', supports_vision=True))
    inventory = simulate_inventory('2x24')
    host = {'hostname': 'test', 'machine_id_hash': 'test-host'}
    scope_id, devices = campaign.scope(host, inventory, [1])
    assert scope_id
    calls = []
    class Controller:
        backend = NS(catalog=original, inventory=inventory, connection_info=lambda: True)
        def __init__(self):
            self.ledger = NS(active_endpoint_leases=lambda n: [], status=lambda: ([], [self.dep]))
        def invocation_profile(self):
            return {'catalogs': [original.source]}
        def acquire(self, owner, requests, **kwargs):
            req, = requests
            calls.append(('acquire', req.endpoint, kwargs))
            self.dep = NS(id='deployment', assigned_gpus=[1], demand=1,
                          served={req.endpoint: req.served}, engine=req.engine, spec=req.spec)
            return NS(lease=NS(id='lease'), deployments=[self.dep], reconcile=NS(publication_pending=False),
                      released_on_timeout=False, wait=NS(ready=True))
        def release_leases(self, ids, *, evict):
            calls.append(('release', ids, evict))
            return NS(reconcile=NS(publication_pending=False))
        def plan_route_prune(self):
            return RoutePlan(dropped=[c[1] for c in calls if c[0] == 'acquire'])
        def commit_route_prune(self, plan):
            calls.append(('prune', plan.dropped))
            return plan.dropped, NS(publication_pending=False)
    ctl = Controller()
    opts = campaign.workload_options({'contexts': [1024, 2048], 'generation_tokens': 128,
                                      'modalities': ['text', 'image']})
    image = campaign.make_image(opts)
    entries = [{'profile': 'base', 'matrix': {'runtime.max_model_len': [4096, 8192]}}]
    cases = campaign.compile_cases(original, inventory, entries, campaign_id='study', portable=True)
    config = NS(final_report_only=True, base_url='http://test/v1', api_key_env='KEY', allowed_gpus='1')
    monkeypatch.setattr(hardware, 'gpu_facts', lambda *a: [])
    monkeypatch.setattr(hardware, 'image_facts', lambda *a: {})
    monkeypatch.setattr(hardware, 'host_memory_snapshot', lambda: {})
    original_run = runner.benchmark_endpoint
    def request(url, key, name, text, **kw):
        return {'prompt_tokens': 25 * len(text.splitlines()) + (200 if kw.get('image') else 0),
                'completion_tokens': kw['max_tokens'], 'ttft_seconds': 1.0,
                'stream_tps_estimate': 80.0, 'e2e_completion_tps': 60.0}
    def descriptor(controller, lease, deployments, config):
        name = next(iter(deployments[0].served))
        return {'base_url': config.base_url, 'endpoints': {name: name},
                'api_key': 'never-export-this', 'serving_provenance': {name: {'digest': 'test'}}}
    def run(run_id, previous=(), request_fn=request, **kwargs):
        monkeypatch.setattr(runner, 'benchmark_endpoint', lambda *a, **kw: original_run(*a, request_fn=request_fn, **kw))
        return execution.execute(ctl, config, cases, opts, image, campaign_id='study', suite_name='test',
            scope_id=scope_id, devices=devices, inventory=inventory, host=host,
            path=tmp_path / 'ledger.jsonl', destination=tmp_path / run_id, run_id=run_id,
            archive=tmp_path / f'{run_id}.zip', previous=list(previous), descriptor_for=descriptor,
            allowed_gpus=[1], skip_display=False, **kwargs)
    return NS(run=run, calls=calls, cases=cases, request=request, path=tmp_path,
              controller=ctl, config=config, options=opts)


def test_execute_and_resume(run_campaign):
    f = run_campaign
    assert f.run('first') == 0
    first = bundle.read_archive(f.path / 'first.zip')
    assert len([r for r in first if r['kind'] == 'trial']) == 24
    assert {r['status'] for r in campaign.coverage(first)} == {'ok'}
    assert len([c for c in f.calls if c[0] == 'acquire']) == 2
    assert len([c for c in f.calls if c[0] == 'release']) == 2
    assert len([c for c in f.calls if c[0] == 'prune']) == 1
    with zipfile.ZipFile(f.path / 'first.zip') as z:
        for n in z.namelist():
            assert b'never-export-this' not in z.read(n)
            assert b'data:image' not in z.read(n)
        assert json.loads(z.read('plan.json'))['cases'][0]['profile'] == 'base'
    assert f.run('second', first) == 0
    assert len([c for c in f.calls if c[0] == 'acquire']) == 2
    second = bundle.read_archive(f.path / 'second.zip')
    combined = bundle.read_records([f.path / 'first.zip', f.path / 'second.zip'])
    assert len(combined) == len(second)
    assert {r['status'] for r in campaign.coverage(combined)} == {'reused'}
    assert all(r['successful_attempts'] == 1 for r in campaign.coverage(combined))
    # A terminal event without the trials/release is never sufficient to resume.
    assert f.run('third', [r for r in first if r['kind'] == 'case']) == 0
    assert len([c for c in f.calls if c[0] == 'acquire']) == 4


def test_interrupted_run_exports_outstanding_cases(run_campaign):
    f = run_campaign
    def interrupt(*a, **kw):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        f.run('interrupted', request_fn=interrupt)
    records = ledger.read([f.path / 'ledger.jsonl'])
    assert not (f.path / 'interrupted.zip').exists()
    assert not (f.path / 'interrupted').exists()
    assert {r['status'] for r in campaign.coverage(records)} == {'interrupted', 'outstanding'}
    assert len([c for c in f.calls if c[0] == 'release']) == 1


@pytest.mark.parametrize('final_only', [True, False])
def test_refused_placement_is_error_without_empty_report(run_campaign, capsys, benchmark_logs, final_only):
    from infer_stack.leasing.backend import PlacementError
    f = run_campaign
    f.config.final_report_only = final_only
    f.cases[:] = f.cases[:1]

    def refuse(*args, **kwargs):
        raise PlacementError(['deployment'], ['gpus [1] already in use'])

    f.controller.acquire = refuse
    assert f.run('refused') == 1
    out = capsys.readouterr().out
    errors = '\n'.join(msg for level, msg in benchmark_logs if level == 'ERROR')
    assert 'GPU placement refused' in errors and 'gpus [1] already in use' in errors
    assert 'Benchmark produced no successful inference trials' in errors
    assert any('infer-stack benchmark export --run-id refused' in msg for level, msg in benchmark_logs if level == 'INFO')
    assert 'GPU placement refused' not in out and 'gpus [1] already in use' not in out
    assert not any(label in out for label in ('Live report:', 'Report:', 'Archive:', 'Report directory:'))
    assert not (f.path / 'refused').exists()
    assert not (f.path / 'refused.zip').exists()
    records = ledger.read([f.path / 'ledger.jsonl'])
    assert {r['status'] for r in campaign.coverage(records)} == {'failed'}
    assert not report.has_measurements(records)
    assert not f.calls


def test_zero_successful_requests_does_not_overwrite_outputs(run_campaign, capsys, benchmark_logs):
    f = run_campaign
    f.config.final_report_only = False
    (f.path / 'failed').mkdir()
    previous = f.path / 'failed' / 'report.html'
    previous.write_text('previous report')
    archive = f.path / 'failed.zip'
    archive.write_bytes(b'previous archive')

    def reject(*args, **kwargs):
        if kwargs['max_tokens'] != 1:
            raise RuntimeError('HTTP 500')
        return f.request(*args, **kwargs)

    assert f.run('failed', request_fn=reject) == 1
    assert previous.read_text() == 'previous report'
    assert archive.read_bytes() == b'previous archive'
    out = capsys.readouterr().out
    errors = '\n'.join(msg for level, msg in benchmark_logs if level == 'ERROR')
    assert 'HTTP 500' in errors and 'no successful inference trials' in errors
    assert 'HTTP 500' not in out
    assert 'Live report:' not in out
    records = ledger.read([f.path / 'ledger.jsonl'])
    assert not report.has_measurements(records)
    assert any(r['kind'] == 'trial' and r['status'] == 'failed' for r in records)
    assert len([c for c in f.calls if c[0] == 'release']) == 2


def test_partial_results_retained_but_run_fails(run_campaign, capsys, benchmark_logs):
    f = run_campaign
    f.config.final_report_only = False
    f.cases[:] = f.cases[:1]

    def reject_image(*args, **kwargs):
        if kwargs.get('image') and kwargs['max_tokens'] != 1:
            raise RuntimeError('HTTP 500')
        return f.request(*args, **kwargs)

    assert f.run('partial', request_fn=reject_image) == 1
    out = capsys.readouterr().out
    assert 'Live report:' in out
    assert 'Partial report:' in out and 'Partial archive:' in out
    assert 'Report directory:' in out
    assert any('Benchmark finished with failures' in msg for level, msg in benchmark_logs if level == 'ERROR')
    assert (f.path / 'partial' / 'report.html').exists()
    records = bundle.read_archive(f.path / 'partial.zip')
    assert report.has_measurements(records)
    assert {r['status'] for r in campaign.coverage(records)} == {'failed'}
    with zipfile.ZipFile(f.path / 'partial.zip') as z:
        assert json.loads(z.read('manifest.json'))['state'] == 'Finished with failures'


def test_all_incompatible_cases_are_not_success(run_campaign, monkeypatch, capsys, benchmark_logs):
    f = run_campaign
    monkeypatch.setattr(campaign, 'placement_preview', lambda *a, **kw: {
        'compatible': False, 'reason': 'declared placement cannot fit selected hardware'})
    assert f.run('skipped', skip_incompatible=True) == 1
    out = capsys.readouterr().out
    assert 'declared placement' not in out
    assert any('declared placement' in msg for level, msg in benchmark_logs if level == 'WARNING')
    assert any('no successful inference trials' in msg for level, msg in benchmark_logs if level == 'ERROR')
    assert not f.calls
    assert not (f.path / 'skipped.zip').exists()
    assert not (f.path / 'skipped').exists()
    assert {r['status'] for r in campaign.coverage(ledger.read([f.path / 'ledger.jsonl']))} == {'skipped'}


def test_interrupt_after_measurement_keeps_partial_results(run_campaign, capsys, benchmark_logs):
    f = run_campaign
    n = 0

    def interrupt(*args, **kwargs):
        nonlocal n
        if kwargs['max_tokens'] != 1:
            n += 1
            if n > 1:
                raise KeyboardInterrupt
        return f.request(*args, **kwargs)

    with pytest.raises(KeyboardInterrupt):
        f.run('interrupt-partial', request_fn=interrupt)
    out = capsys.readouterr().out
    assert 'Partial report:' in out and 'Partial archive:' in out
    assert 'Report directory:' in out
    assert any('Benchmark interrupted' in msg for level, msg in benchmark_logs if level == 'ERROR')
    assert report.has_measurements(bundle.read_archive(f.path / 'interrupt-partial.zip'))
    assert len([c for c in f.calls if c[0] == 'release']) == 1


def test_archive_integrity_and_dedup(tmp_path):
    path = tmp_path / 'ledger.jsonl'
    r = runner.emit(path, runner.record_base('r', 'e', {}, {}), kind='endpoint', status='failed')
    a = bundle.write_archive(tmp_path / 'a.zip', [r, r])
    assert bundle.read_archive(a) == [r]
    assert bundle.read_records([a, path]) == [r]
    with pytest.raises(ValueError, match='conflicting observation'):
        bundle.write_archive(tmp_path / 'conflict.zip', [r, {**r, 'status': 'ok'}])
    with zipfile.ZipFile(a) as z:
        files = {name: z.read(name) for name in z.namelist()}
    with zipfile.ZipFile(tmp_path / 'tampered.zip', 'w') as z:
        for name, data in files.items():
            z.writestr(name, data + b' ' if name == 'observations.jsonl' else data)
    with pytest.raises(ValueError, match='checksum mismatch'):
        bundle.read_archive(tmp_path / 'tampered.zip')
    with zipfile.ZipFile(a, 'a') as z:
        z.writestr('../outside', 'bad')
    with pytest.raises(ValueError, match='bundle members'):
        bundle.read_archive(a)


def test_host_activity(tmp_path):
    (tmp_path / 'meminfo').write_text('MemTotal: 1024 kB\nMemAvailable: 512 kB\n')
    (tmp_path / 'stat').write_text('cpu 1 2 3 4 5 6 7 8 9 10\n')
    (tmp_path / 'vmstat').write_text('pswpin 42\npswpout 15\npgmajfault 3\n')
    result = hardware.host_activity_snapshot(tmp_path)
    assert result['pswpin'] == 42 and result['pswpout'] == 15
    assert result['cpu_ticks']['idle'] == 4


def test_example_suite_and_preview():
    suite = campaign.read_suite(Path(__file__).resolve().parents[1] / 'examples/benchmarks/qwen4-vision-context.yaml')
    cases = campaign.compile_cases(None, simulate_inventory('1x8'), suite['endpoints'],
                                   campaign_id=campaign.digest(suite), portable=True)
    assert len(cases) == 4
    assert all(not campaign.placement_preview(c, simulate_inventory('1x8'))['compatible'] for c in cases)


def test_plan_only_does_not_acquire_or_write(run_campaign, capsys):
    f = run_campaign
    assert f.run('preview', plan_only=True) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan['cases']) == 2
    assert not f.calls
    assert not (f.path / 'preview.zip').exists()
    assert not (f.path / 'ledger.jsonl').exists()


def test_host_summary():
    from infer_stack.benchmark.report import _host_summary
    rows = [{'host_telemetry': [
        {'memory': {'available_kib': 3 * 1048576}, 'pswpin': 10, 'pswpout': 12,
         'cpu_ticks': {'user': 10, 'idle': 10, 'iowait': 10}},
        {'memory': {'available_kib': 2 * 1048576}, 'pswpin': 10, 'pswpout': 15,
         'cpu_ticks': {'user': 20, 'idle': 15, 'iowait': 15}},
    ]}]
    assert _host_summary(rows) == {'peak_host_cpu_pct': 50.0, 'min_host_available_gib': 2.0,
                                  'max_swap_in_pages': 0, 'max_swap_out_pages': 3}
    assert all(v is None for v in _host_summary([{}]).values())


def test_new_recipe_on_clean_host(tmp_path):
    spec = cat('new', runtime={'max_model_len': 4096})
    original = Catalog.from_dict(spec)
    db, ctl = controller(tmp_path, catalog=None)
    cases = campaign.compile_cases(original, ctl.backend.inventory, ['new'],
                                   campaign_id='new-release', portable=True)
    c, = cases
    outcome = ctl.acquire('benchmark', [c.endpoint.to_request()], wait=False,
                          catalog_sources=[c.fragment])
    assert outcome.lease.endpoints == [c.endpoint.alias]
    ctl.release_leases([outcome.lease.id], evict=True)
    ctl.commit_route_prune(RoutePlan(dropped=[c.endpoint.alias]))
    assert ctl.backend.catalog is None or c.endpoint.alias not in ctl.backend.catalog.endpoints


def test_campaign_prints_clickable_artifacts(run_campaign, monkeypatch):
    import io
    import sys

    class TTY(io.StringIO):
        def isatty(self):
            return True

    f = run_campaign
    f.config.final_report_only = False
    f.cases[:] = f.cases[:1]
    out = TTY()
    monkeypatch.setattr(sys, 'stdout', out)
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.delenv('TTY_COMPATIBLE', raising=False)
    assert f.run('linked') == 0
    text = out.getvalue()
    html = f.path / 'linked' / 'report.html'
    archive = f.path / 'linked.zip'
    assert 'Live report: ' in text and 'Report: ' in text
    assert 'Report directory: ' in text and 'Archive: ' in text
    assert text.count(html.as_uri()) == 2
    for path in (f.path / 'ledger.jsonl', html.parent, archive):
        assert path.as_uri() + '\x1b\\' in text
        assert path.exists()
    assert html.is_file()
