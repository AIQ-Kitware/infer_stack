"""Vision configuration, payload, and benchmark contracts without a real GPU."""
from __future__ import annotations

import base64
import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from infer_stack.benchmark import hardware, ledger, report, runner, workload
from infer_stack.leasing import Catalog, CatalogError, Ledger, SqliteStore
from infer_stack.leasing.gateway import (
    Gateway, catalog_routes, deployment_routes, remembered_rows, registry_route,
    upstream_route,
)
from infer_stack.leasing.routes import GatewayRoute
from infer_stack.vision import ImageInput, VISION_QUESTION, probe_image, projector_edit, solid_color


URL = 'https://example.org/pinned-rev/mmproj-F16.gguf'
BASE = {'engine': 'llama.cpp', 'model': 'm', 'served_name': 'same',
        'placement': {'gpu_indices': [1]}, 'max_output_tokens': 32768,
        'runtime': {'image': 'example/llama:tag', 'max_model_len': 131072,
                    'command': ['--model-url', 'https://example.org/m.gguf', '--no-mmproj',
                                '--port', '{port}', '--alias', '{served_model_name}',
                                '--ctx-size', '{max_model_len}'],
                    'env': {'LLAMA_ARG_CACHE_TYPE_K': 'f16', 'LLAMA_ARG_CACHE_TYPE_V': 'f16'}}}


def cat(entry):
    return Catalog.from_dict({'models': {'m': {'source': 'hf://org/m'}}, 'endpoints': {'a': entry}})


def test_projector_edit_preserves_text_baseline_and_changes_launch_identity():
    before = deepcopy(BASE)
    enabled = projector_edit(BASE, URL)
    assert BASE == before
    assert enabled['supports_vision'] is True
    assert enabled['runtime']['command'][-2:] == ['--mmproj-url', URL]
    assert '--no-mmproj' not in enabled['runtime']['command']
    assert enabled['placement'] == BASE['placement']
    assert enabled['runtime']['env'] == BASE['runtime']['env']
    assert enabled['max_output_tokens'] == 32768
    a = cat(BASE).resolve_endpoint('a').to_request()
    b = cat(enabled).resolve_endpoint('a').to_request()
    assert a.compat_key != b.compat_key
    assert b.served['supports_vision'] is True
    cpu = projector_edit(enabled, URL, cpu=True)
    assert cpu['runtime']['command'][-1] == '--no-mmproj-offload'
    assert cat(cpu).resolve_endpoint('a').compat_key != b.compat_key
    assert projector_edit(cpu, URL) == enabled
    assert projector_edit(enabled, URL) == enabled
    disabled = projector_edit(cpu, None)
    assert disabled['supports_vision'] is False
    assert disabled['runtime']['command'].count('--no-mmproj') == 1
    assert URL not in disabled['runtime']['command']
    assert projector_edit(disabled, None) == disabled


def test_projector_edit_replaces_alias_flags_and_env():
    entry = deepcopy(BASE)
    entry['runtime']['command'] += ['-mm', '/old', '--mmproj-url=https://old/old',
                                    '--mmproj-device', 'CUDA0', '--mmproj-auto']
    entry['runtime']['env']['LLAMA_ARG_MMPROJ_URL'] = 'https://old/old'
    entry['runtime']['env']['LLAMA_ARG_MMPROJ_OFFLOAD'] = 'false'
    edited = projector_edit(entry, '/models/mmproj.gguf')
    assert edited['runtime']['command'][-2:] == ['--mmproj', '/models/mmproj.gguf']
    assert all('old' not in str(arg) for arg in edited['runtime']['command'])
    assert edited['runtime']['env'] == BASE['runtime']['env']


@pytest.mark.parametrize('bad', [1, 'true', [], {}])
def test_invalid_vision_metadata(bad):
    with pytest.raises(CatalogError, match='supports_vision'):
        cat(dict(BASE, supports_vision=bad))


def test_declared_vision_rejects_disabled_projector_and_completions():
    with pytest.raises(CatalogError, match='supports_vision'):
        cat(dict(BASE, supports_vision=True))
    with pytest.raises(CatalogError, match='supports_vision'):
        cat(dict(projector_edit(BASE, URL), protocol='completions'))
    with pytest.raises(ValueError, match='llama.cpp'):
        projector_edit({'model': 'm'}, URL)
    with pytest.raises(ValueError, match='CPU'):
        projector_edit(BASE, None, cpu=True)


@pytest.mark.parametrize('dynamic', [False, True])
def test_route_metadata_tracks_real_launch_and_persists(dynamic):
    old = cat(BASE)
    new = cat(projector_edit(BASE, URL))
    db = Ledger(SqliteStore(':memory:'))
    try:
        old_dep = db.acquire('a', [old.resolve_endpoint('a').to_request()]).deployments[0]
        route, = deployment_routes([old_dep], {old_dep.id: [1]}, catalog=new, dynamic=dynamic)
        assert route.supports_vision is False  # no false vision claim for old launch
        dep = db.acquire('b', [new.resolve_endpoint('a').to_request()]).deployments[0]
        assert old_dep.id != dep.id
        route, = deployment_routes([dep], {dep.id: [1]}, catalog=new, dynamic=dynamic)
        info = route.entry()['model_info']
        assert info['supports_vision'] is True and info['max_output_tokens'] == 32768
        rows = remembered_rows([dep], {dep.id: [1]}, defined=set())
        assert registry_route('a', rows['a']).supports_vision is True
        no_meta = deepcopy(projector_edit(BASE, URL))
        no_meta.pop('supports_vision')
        route, = deployment_routes([dep], {dep.id: [1]}, catalog=cat(no_meta), dynamic=dynamic)
        assert route.supports_vision is None
    finally:
        db.store.close()


def test_static_and_external_and_registry_routes():
    route, = catalog_routes(cat(projector_edit(BASE, URL)))
    assert route.entry()['model_info']['supports_vision'] is True
    old, = catalog_routes(cat(BASE))
    assert 'supports_vision' not in old.entry()['model_info']
    ext = Catalog.from_dict({'endpoints': {'box': {'external': {'api_base': 'http://box/v1', 'model': 'm'},
                                                   'supports_vision': False}}})
    route, = catalog_routes(ext, dynamic=True)
    assert route.entry()['model_info']['supports_vision'] is False
    extra = upstream_route('g', 'a', 'm', 'http://h/v1', supports_vision=True)
    assert registry_route('a', remembered_rows([], {}, defined=set(), extra=[extra])['a']).supports_vision is True


def test_dynamic_vision_semantics_update_remove_and_synthesis():
    def sem(value):
        return Gateway._route_semantics(GatewayRoute('a', 'openai', 'm', 'http://h/v1',
                                                     supports_vision=value).entry())
    assert not Gateway._route_semantics_match(sem(True), sem(False))
    assert not Gateway._route_semantics_match(sem(None), sem(False))
    assert not Gateway._route_semantics_match(sem(None), sem(True))
    assert Gateway._route_semantics_match(sem(None), dict(sem(None), supports_vision=True))
    assert not Gateway._route_semantics_match(sem(False), dict(sem(False), supports_vision=True))


def test_dynamic_vision_admin_api(tmp_path):
    from test_leasing_context_metadata import _vllm_dep
    from test_leasing_dynamic_routing import RecordingGateway, make_backend, _route_id
    dep = _vllm_dep('grp-aaaaaa', served='shared')
    dep.served['shared']['supports_vision'] = True
    gw = RecordingGateway()
    be = make_backend(tmp_path, gw)
    be.converge([dep], apply=True)
    rid = _route_id(dep.id, 'shared')
    assert gw.models[rid]['model_info']['supports_vision'] is True
    dep.served['shared']['supports_vision'] = False
    be.converge([dep], apply=True)
    assert gw.models[rid]['model_info']['supports_vision'] is False
    dep.served['shared'].pop('supports_vision')
    be.converge([dep], apply=True)
    assert 'supports_vision' not in gw.models[rid]['model_info']


def test_image_bytes_payload_and_identity(tmp_path):
    red, blue = solid_color('red'), solid_color('blue')
    p = tmp_path / 'private-name.png'
    p.write_bytes(red.data)
    assert ImageInput.load(p) == red
    assert red.metadata()['width'] == 224
    assert red.metadata()['height'] == 224
    assert red.metadata()['sha256'] != blue.metadata()['sha256']
    content = red.content('question')
    assert content[1] == {'type': 'text', 'text': 'question'}
    url = content[0]['image_url']['url']
    assert url.startswith('data:image/png;base64,')
    assert base64.b64decode(url.split(',', 1)[1]) == red.data
    assert 'private-name' not in str(content)
    p.write_bytes(b'not an image')
    with pytest.raises(ValueError, match='PNG'):
        ImageInput.load(p)


@pytest.mark.parametrize('reply, expected, ok', [('RED.', 'red', True), ('red', 'blue', False),
                                                 ('', None, False), (None, 'red', False)])
def test_image_probe_requires_final_answer(monkeypatch, reply, expected, ok):
    image = solid_color('blue')
    def post(url, *, headers, json, timeout):
        assert url == 'http://box/v1/chat/completions'
        assert json['messages'][0]['content'] == image.content(VISION_QUESTION)
        assert json['reasoning_effort'] == 'none'
        return NS(status_code=200, json=lambda: {'choices': [{'message': {'content': reply}}]})
    monkeypatch.setattr('requests.post', post)
    row = probe_image('http://box/v1', 'key', 'a', image, VISION_QUESTION,
                      expected=expected, effort='none')
    assert row['ok'] is ok
    assert 'base64' not in json.dumps(row)


def test_image_probe_http_error_is_sanitized(monkeypatch):
    monkeypatch.setattr('requests.post', lambda *a, **k: NS(status_code=400, text='secret image data'))
    row = probe_image('http://box/v1', 'key', 'a', solid_color('red'), VISION_QUESTION)
    assert not row['ok'] and row['reason'] == 'HTTP 400'
    assert 'secret' not in json.dumps(row)


def test_image_stream_payload(monkeypatch):
    image = solid_color('red')
    class Response:
        ok = True
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def iter_lines(self, **kw):
            yield b'data: {"choices":[{"delta":{"content":"red"},"finish_reason":"stop"}]}'
            yield b'data: {"usage":{"prompt_tokens":123,"completion_tokens":1}}'
            yield b'data: [DONE]'
    def post(url, **kw):
        assert url.endswith('/chat/completions')
        assert kw['json']['messages'][0]['content'] == image.content('prompt')
        return Response()
    monkeypatch.setattr('requests.post', post)
    assert workload.request('http://h/v1', None, 'a', 'prompt', image=image)['prompt_tokens'] == 123
    with pytest.raises(ValueError, match='chat'):
        workload.request('http://h/v1', None, 'a', 'prompt', protocol='completions', image=image)


def test_image_benchmark_calibration_prefix_ledger_and_release(tmp_path, monkeypatch):
    calls = []
    image = solid_color('blue')
    class Controller:
        backend = NS(inventory={}, connection_info=lambda: True)
        ledger = NS(status=lambda: ([], []))
        def acquire(self, owner, requests, **kw):
            d = NS(id='a', assigned_gpus=[1], demand=1, served={'a': {}}, engine='vllm',
                   spec={'runtime': {'max_model_len': 8192}})
            return NS(lease=NS(id='own'), deployments=[d], reconcile=NS(publication_pending=False),
                      released_on_timeout=False, wait=NS(ready=True))
        def release_leases(self, ids, *, evict):
            calls.append(('release', ids, evict))
            return NS(reconcile=NS(publication_pending=False))
    def request(url, key, model, text, **kw):
        assert kw['image'] == image
        calls.append(('request', text, kw['max_tokens']))
        return {'prompt_tokens': 500 + 25 * len(text.splitlines()), 'completion_tokens': 1}
    monkeypatch.setattr(hardware, 'gpu_facts', lambda *a: [])
    monkeypatch.setattr(hardware, 'image_facts', lambda *a: {})
    monkeypatch.setattr(hardware, 'host_memory_snapshot', lambda: {})
    def descriptor(*a):
        return {'base_url': 'http://h/v1', 'endpoints': {'a': 'a'}, 'serving_provenance': {'a': {}}}
    endpoint = NS(alias='a', managed=True, protocol='chat', to_request=lambda: NS(spec={'runtime': {'max_model_len': 8192}}))
    path = tmp_path / 'observations.jsonl'
    result = runner.benchmark_endpoint(Controller(), endpoint, NS(timeout=10), path, 'run', {},
                                       descriptor_for=descriptor, contexts=[128, 2048],
                                       request_fn=request, image=image)
    assert result == 0
    assert calls[-1] == ('release', ['own'], True)
    assert len(calls) == 6  # two calibration requests + three measured phases + release
    assert calls[2][1] == calls[3][1] and calls[4][1].startswith(calls[2][1])
    rows = ledger.read([path])
    assert [r['status'] for r in rows if r['kind'] == 'trial'] == ['skipped', 'ok', 'ok', 'ok']
    assert all(r['settings']['image'] == image.metadata() for r in rows)
    assert 'data:image' not in path.read_text()
    trial = next(r for r in rows if r['kind'] == 'trial' and r['status'] == 'ok')
    text = dict(trial, id='text', settings={'workload': workload.WORKLOAD})
    _, identities = report.summarize([trial, text])
    assert len(identities) == 2


def test_two_image_probe_rejects_constant_answer(monkeypatch):
    from infer_stack.vision import VISION_QUESTION, probe_image
    import base64
    images = {solid_color(c).data: c for c in ('red', 'blue')}
    for blind in (False, True):
        def post(url, **kw):
            parts = kw['json']['messages'][0]['content']
            data = base64.b64decode(parts[0]['image_url']['url'].split(',', 1)[1])
            assert parts[1]['text'] == VISION_QUESTION
            answer = 'red' if blind else images[data]
            return NS(status_code=200, json=lambda: {'choices': [{'message': {'content': answer}}]})
        monkeypatch.setattr('requests.post', post)
        results = [probe_image('http://box/v1', None, 'a', solid_color(c), VISION_QUESTION, expected=c)
                   for c in ('red', 'blue')]
        assert all(r['ok'] for r in results) is (not blind)
