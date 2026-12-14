"""The client completion ceiling is an optional per-alias metadata contract."""
from __future__ import annotations

import json

import pytest
import yaml

from infer_stack.leasing import Catalog, CatalogError, Ledger, SqliteStore
from infer_stack.leasing.gateway import (
    Gateway, front_door_routes, remembered_rows, registry_route, upstream_route,
)
from infer_stack.leasing.routes import GatewayRoute

from test_leasing_context_metadata import _vllm_dep
from test_leasing_dynamic_routing import RecordingGateway, make_backend, _route_id


def catalog(limit=32768, *, second=8192, engine='vllm'):
    entry = {'engine': engine, 'model': 'm', 'served_name': 'shared',
             'runtime': {'max_model_len': 262144}}
    if engine == 'llama.cpp':
        entry['runtime'].update(image='example/llama:tag',
                                command=['--ctx-size', '{max_model_len}', '--port', '{port}'])
    return Catalog.from_dict({
        'models': {'m': {'source': 'hf://org/m'}},
        'endpoints': {'big': dict(entry, max_output_tokens=limit),
                      'small': dict(entry, max_output_tokens=second)},
    })


@pytest.mark.parametrize('bad', [0, -1, True, False, 2.5, '32768', [], {}, 262145])
def test_invalid_catalog_limit(bad):
    with pytest.raises(CatalogError, match='max_output_tokens'):
        catalog(bad)


def test_unsupported_engines_do_not_silently_ignore_limit():
    with pytest.raises(CatalogError, match='max_output_tokens'):
        Catalog.from_dict({'endpoints': {'ext': {
            'external': {'api_base': 'http://box/v1', 'model': 'm'},
            'max_output_tokens': 1024}}})
    with pytest.raises(CatalogError, match='max_output_tokens'):
        Catalog.from_dict({'runtime_hosts': {'h': {'engine': 'ollama'}},
                           'endpoints': {'o': {'engine': 'ollama', 'model': 'm',
                                              'host': 'h', 'max_output_tokens': 1024}}})


@pytest.mark.parametrize('engine', ['vllm', 'llama.cpp'])
def test_output_metadata_does_not_change_launch_or_compatibility(engine):
    a = catalog(engine=engine).resolve_endpoint('big').to_request()
    b = catalog(None, engine=engine).resolve_endpoint('big').to_request()
    assert a.spec == b.spec
    assert a.capacity == b.capacity
    assert a.structural == b.structural
    assert a.compat_key == b.compat_key
    assert a.served['max_output_tokens'] == 32768
    assert 'max_output_tokens' not in b.served
    assert 'max_output_tokens' not in a.spec['runtime']


@pytest.mark.parametrize('dynamic', [False, True])
def test_alias_budget_persists_and_tracks_current_catalog(dynamic):
    cat = catalog()
    ledger = Ledger(SqliteStore(':memory:'))
    try:
        full = ledger.acquire('a', [cat.resolve_endpoint('big').to_request()])
        small = ledger.acquire('b', [cat.resolve_endpoint('small').to_request()])
        assert full.deployments[0].id == small.deployments[0].id
        dep = ledger.get_deployment(full.deployments[0].id)
        assert dep.served['big']['max_output_tokens'] == 32768
        assert dep.served['small']['max_output_tokens'] == 8192
        placement = {dep.id: [0]}
        def limits(source):
            static, live = front_door_routes([dep], placement, catalog=source,
                                             dynamic=dynamic)
            return {route.alias: route for route in static + live}
        routes = limits(cat)
        for name, expected in [('big', 32768), ('small', 8192)]:
            entry = routes[name].entry()
            assert entry['model_info']['max_output_tokens'] == expected
            assert entry['model_info']['max_input_tokens'] == 262144
            assert 'max_tokens' not in entry['litellm_params']
            assert 'max_completion_tokens' not in entry['litellm_params']
        assert limits(catalog(65536))['big'].max_output_tokens == 65536
        assert limits(catalog(None))['big'].max_output_tokens is None
        assert limits(None)['big'].max_output_tokens == 32768
        rows = remembered_rows([dep], placement, defined=set())
        assert registry_route('big', rows['big']).max_output_tokens == 32768
        assert registry_route('small', rows['small']).max_output_tokens == 8192
    finally:
        ledger.store.close()


def test_static_catalog_and_legacy_acquired_routes():
    cat = catalog()
    static, _ = front_door_routes([], {}, catalog=cat)
    assert {r.alias: r.max_output_tokens for r in static} == {'big': 32768, 'small': 8192}
    d = _vllm_dep('grp-old', served='shared', max_len=262144,
                  extra_endpoints=['big', 'small'])
    d.served.pop('shared')
    static, _ = front_door_routes([d], {d.id: [0]}, catalog=cat)
    assert {r.alias: r.max_output_tokens for r in static} == {'big': 32768, 'small': 8192}


def test_registry_legacy_and_invalid_values():
    base = {'engine': 'vllm', 'served': 'shared', 'max_input_tokens': 262144}
    for bad in [None, False, 0, -1, 1.5, '32k']:
        route = registry_route('a', dict(base, max_output_tokens=bad))
        assert 'max_output_tokens' not in route.entry()['model_info']
    extra = upstream_route('g', 'a', 'm', 'http://host/v1',
                           max_input_tokens=262144, max_output_tokens=32768)
    row = remembered_rows([], {}, defined=set(), extra=[extra])['a']
    assert registry_route('a', row).max_output_tokens == 32768


def test_dynamic_reconcile_detects_update_removal_and_ignores_synthesis():
    def semantics(limit):
        return Gateway._route_semantics(GatewayRoute(
            'a', 'openai', 'm', 'http://h/v1', route_id='isr-a',
            max_output_tokens=limit).entry())
    old, changed, removed = semantics(16384), semantics(32768), semantics(None)
    assert not Gateway._route_semantics_match(changed, old)
    assert not Gateway._route_semantics_match(removed, old)
    assert Gateway._route_semantics_match(removed, dict(removed, max_output_tokens=16384))
    assert not Gateway._route_semantics_match(changed, dict(changed, max_output_tokens=16384))
    assert Gateway._route_semantics_match(changed, changed)


def test_dynamic_reconcile_via_admin_api(tmp_path):
    d = _vllm_dep('grp-aaaaaa', served='shared', max_len=262144)
    d.served['shared']['max_output_tokens'] = 32768
    gw = RecordingGateway()
    be = make_backend(tmp_path, gw)
    be.converge([d], apply=True)
    rid = _route_id(d.id, 'shared')
    assert gw.models[rid]['model_info']['max_output_tokens'] == 32768
    gw.models[rid]['model_info']['max_output_tokens'] = 16384
    before = len(gw.calls)
    assert be.gateway._reconcile_routes()
    assert gw.calls[before:] == [('delete', rid), ('new', rid)]
    assert gw.models[rid]['model_info']['max_output_tokens'] == 32768
    d.served['shared'].pop('max_output_tokens')
    be.converge([d], apply=True)
    assert 'max_output_tokens' not in gw.models[rid]['model_info']


@pytest.mark.parametrize('dynamic', [False, True])
def test_kubeai_route_paths(tmp_path, dynamic):
    from test_leasing_kubeai import make_front_door_backend, vllm

    be, _ = make_front_door_backend(tmp_path, dynamic_routing=dynamic)
    be.catalog = Catalog.from_dict({
        'models': {'m': {'source': 'hf://org/m'}},
        'endpoints': {'tiny': {'model': 'm', 'runtime': {'max_model_len': 4096},
                               'max_output_tokens': 2048}},
    })
    def check():
        if dynamic:
            entries = json.loads((be.gateway.state_dir / 'litellm_routes.json').read_text())
        else:
            entries = yaml.safe_load((be.gateway.state_dir / 'litellm_config.yaml').read_text())['model_list']
        (entry,) = [e for e in entries if e['model_name'] == 'tiny']
        assert entry['model_info']['max_input_tokens'] == 4096
        assert entry['model_info']['max_output_tokens'] == 2048
    if not dynamic:
        be.converge([], apply=False)
        check()
    dep = vllm('grp-a', served='tiny')
    dep.served = {'tiny': {'served_model_name': 'tiny', 'protocol': 'chat'}}
    be.converge([dep], apply=False)
    check()


def test_static_render_changes_gateway_metadata_not_engine_service(tmp_path):
    from test_leasing_compose import IMAGES, PORTS, STATE, render_compose

    with_limit = catalog()
    without = catalog(None, second=None)
    d = _vllm_dep('grp-a', served='shared', max_len=262144,
                  extra_endpoints=['big', 'small'])
    d.served.pop('shared')
    def render(source):
        return render_compose([d], {d.id: [0]}, images=IMAGES, ports=PORTS,
                              state=STATE, litellm=True, litellm_port=14042,
                              aux_dir=tmp_path, catalog=source)
    a, b = render(with_limit), render(without)
    assert a.compose['services']['vllm-shared'] == b.compose['services']['vllm-shared']
    entries = {e['model_name']: e for e in yaml.safe_load(a.litellm_config)['model_list']}
    assert entries['big']['model_info']['max_output_tokens'] == 32768
    assert entries['small']['model_info']['max_output_tokens'] == 8192
    assert all('max_output_tokens' not in e['model_info']
               for e in yaml.safe_load(b.litellm_config)['model_list'])
