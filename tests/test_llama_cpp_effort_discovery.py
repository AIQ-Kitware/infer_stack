"""Discover llama.cpp reasoning capabilities without changing engine identity."""
from __future__ import annotations

import json
from copy import deepcopy

import pytest
import yaml

from infer_stack.leasing import Catalog, Controller, Ledger, SqliteStore
from infer_stack.leasing.gateway import Gateway, front_door_routes
from infer_stack.leasing.models import Deployment, DeploymentState
from infer_stack.leasing.reasoning import llama_cpp_efforts
from infer_stack.leasing.routes import GatewayRoute
from infer_stack.leasing.suggest import suggest_catalog
from infer_stack.hardware import simulate_inventory

ALIAS = 'qwen4-35b-a3b-unsloth-iq4-xs'
LEVELS = ('none', 'low', 'high', 'xhigh')
PROPS = {'chat_template_caps': {'reasoning_effort_levels': ['low', 'high', 'xhigh'],
                                'reasoning_effort_rejected': ['medium']}}


def catalog(*, explicit=False):
    fragment = suggest_catalog(simulate_inventory('1x24@8.6'), include=[ALIAS])
    if not explicit:
        fragment['endpoints'][ALIAS].pop('reasoning_efforts', None)
    return Catalog.from_dict(fragment)


def deployment(cat):
    req = cat.resolve_endpoint(ALIAS).to_request()
    return Deployment('grp-12345678', req.compat_key, req.engine, req.sharing,
                      req.capacity, req.spec, {ALIAS: req.served},
                      DeploymentState.LIVE, 0, 0)


@pytest.mark.parametrize('props, expected', [
    (PROPS, LEVELS),
    ({'chat_template_caps': {'reasoning_effort_levels': ['none', 'low', 'low', 'ultra'],
                             'reasoning_effort_rejected': []}}, ('none', 'low')),
    ({'chat_template_caps': {'reasoning_effort_levels': ['low', 'high'],
                             'reasoning_effort_rejected': ['high']}}, ('none', 'low')),
    ({'chat_template_caps': {'reasoning_effort_levels': []}}, ()),
    ({'chat_template_caps': {'reasoning_effort_levels': ['ultra']}}, None),
    ({'chat_template_caps': {'reasoning_effort_levels': 'high'}}, None),
    ({'chat_template_caps': {'reasoning_effort_levels': [1]}}, None),
    ({'chat_template_caps': {'reasoning_effort_levels': ['low'],
                             'reasoning_effort_rejected': 7}}, None),
    ({'chat_template_caps': {'supports_reasoning_effort': True}}, None),
    ({}, None), (None, None),
])
def test_props_parser(props, expected):
    assert llama_cpp_efforts(props) == expected


@pytest.mark.parametrize('dynamic', [False, True])
def test_render_cache_precedence_and_identity(dynamic):
    cat = catalog()
    d = deployment(cat)
    declared = catalog(explicit=True)
    assert declared.resolve_endpoint(ALIAS).to_request().compat_key == d.compat_key
    cache = {d.compat_key: ('none', 'low')}
    static, live = front_door_routes([d], {d.id: [0]}, catalog=cat,
                                     dynamic=dynamic, discovered_efforts=cache)
    route = next(r for r in static + live if r.alias == ALIAS)
    assert route.reasoning_efforts == ('none', 'low')
    assert route.entry()['litellm_params']['allowed_openai_params'] == ['reasoning_effort']
    static, live = front_door_routes([d], {d.id: [0]}, catalog=declared,
                                     dynamic=dynamic, discovered_efforts=cache)
    assert next(r for r in static + live if r.alias == ALIAS).reasoning_efforts == LEVELS
    static, live = front_door_routes([d], {d.id: [0]}, catalog=cat,
                                     dynamic=dynamic, discovered_efforts={'other': LEVELS})
    assert next(r for r in static + live if r.alias == ALIAS).reasoning_efforts == ()
    if not dynamic:
        static, _ = front_door_routes([], {}, catalog=cat, discovered_efforts=cache)
        assert next(r for r in static if r.alias == ALIAS).reasoning_efforts == ('none', 'low')


def test_dynamic_reconcile_removes_old_positive_metadata():
    old = GatewayRoute(ALIAS, 'openai', ALIAS, 'http://q:8000/v1',
                       route_id='isr-test', reasoning_efforts=LEVELS).entry()
    new = GatewayRoute(ALIAS, 'openai', ALIAS, 'http://q:8000/v1',
                       route_id='isr-test').entry()
    assert not Gateway._route_semantics_match(Gateway._route_semantics(new),
                                              Gateway._route_semantics(old))


def test_acquire_discovers_and_publishes_without_restarting_engine(tmp_path):
    from test_leasing_compose import make_backend

    cat = catalog()
    be = make_backend(tmp_path, spec='1x24@8.6', catalog=cat, ui=False)
    docker = be.run
    probes = []
    engine_ids = []
    payload = [PROPS]

    def run(args, **kw):
        if 'exec' in args and args[-1].endswith('/props'):
            probes.append((args[-1], kw['timeout']))
            engine_ids.extend(cid for cid, c in docker.containers.items()
                              if c['service'].startswith('llama-cpp-'))
            if payload[0] is None:
                raise RuntimeError('old or unavailable server')
            return json.dumps(payload[0])
        return docker(args, **kw)

    be.run = run
    ctl = Controller(Ledger(SqliteStore(':memory:')), be)
    request = cat.resolve_endpoint(ALIAS).to_request()
    out = ctl.acquire('first', [request])
    assert out.wait.ready
    assert probes == [(f'http://llama-cpp-{ALIAS}:8000/props', 5)]
    assert engine_ids and engine_ids[0] in docker.containers
    assert out.deployments[0].compat_key == request.compat_key
    assert 'reasoning_efforts' not in ctl.ledger.get_deployment(out.deployments[0].id).served[ALIAS]
    assert json.loads(be._effort_cache_path.read_text())[request.compat_key] == list(LEVELS)

    def current_entry():
        cfg = yaml.safe_load((tmp_path / 'litellm_config.yaml').read_text())
        return next(e for e in cfg['model_list'] if e['model_name'] == ALIAS)

    assert current_entry()['model_info']['reasoning_effort_levels'] == list(LEVELS)
    assert current_entry()['litellm_params']['allowed_openai_params'] == ['reasoning_effort']
    # A failed probe retains the last observation, without blocking acquisition.
    payload[0] = None
    before = deepcopy(docker.containers)
    second = ctl.acquire('second', [request])
    assert second.wait.ready and docker.containers == before
    # After release the catalog's stable route still advertises learned levels.
    ctl.release(second.lease.id)
    ctl.release(out.lease.id)
    assert current_entry()['model_info']['reasoning_effort_levels'] == list(LEVELS)


def test_apply_discovers_for_existing_live_endpoint(tmp_path):
    from test_leasing_compose import make_backend

    cat = catalog()
    be = make_backend(tmp_path, spec='1x24@8.6', catalog=cat, ui=False)
    ctl = Controller(Ledger(SqliteStore(':memory:')), be)
    be._probe_llama_cpp_efforts = lambda _: None
    out = ctl.acquire('user', [cat.resolve_endpoint(ALIAS).to_request()])
    assert out.wait.ready and not be._effort_cache_path.exists()
    be._probe_llama_cpp_efforts = lambda _: LEVELS
    result = ctl.apply_now()
    assert not result.publication_pending
    assert be._discovered_efforts()[out.deployments[0].compat_key] == LEVELS
    # A staged change from another invocation is not promoted by discovery.
    ctl.ledger.mark_publication_pending(apply_requested=False)
    be._probe_llama_cpp_efforts = lambda _: ('none', 'low')
    assert not ctl._refresh_reasoning_metadata(out.deployments, result)
    assert be._discovered_efforts()[out.deployments[0].compat_key] == LEVELS


def test_optional_discovery_requires_persistence():
    from infer_stack.leasing import NullBackend, ReconcileResult

    class DiscoveryOnlyBackend(NullBackend):
        def discover_reasoning_efforts(self, deployments):
            pytest.fail('discovery must not run without a persistence capability')

    ctl = Controller(Ledger(SqliteStore(':memory:')), DiscoveryOnlyBackend())
    result = ReconcileResult()
    assert not ctl._refresh_reasoning_metadata([], result)
    assert not result.publication_pending
    assert ctl.ledger.publication_pending() is None


def test_dynamic_discovery_updates_route_without_restarting_containers(tmp_path):
    from infer_stack.leasing.backend import Readiness
    from infer_stack.leasing.naming import openai_service_name
    from test_leasing_dynamic_routing import RecordingGateway, make_backend, _route_id

    gw = RecordingGateway()
    be = make_backend(tmp_path, gw, spec='1x24@8.6')
    cat = catalog()
    be.catalog = cat
    # RecordingGateway implements the route admin API but not readiness.
    be.probe_ready = lambda *_: Readiness(True, 'generation verified')
    docker = be.run
    probes = []
    before = []
    payload = [PROPS]

    def run(args, **kw):
        if 'exec' in args and args[-1].endswith('/props'):
            probes.append(args[-1])
            before.append(set(docker.containers))
            return json.dumps(payload[0])
        return docker(args, **kw)

    be.run = run
    ctl = Controller(Ledger(SqliteStore(':memory:')), be)
    out = ctl.acquire('user', [cat.resolve_endpoint(ALIAS).to_request()])
    d = out.deployments[0]
    rid = _route_id(d.id, ALIAS)
    assert out.wait.ready
    assert probes == [f'http://{openai_service_name(d, unique=True)}:8000/props']
    assert set(docker.containers) == before[0]
    assert gw.models[rid]['model_info']['reasoning_effort_levels'] == list(LEVELS)
    # Re-probe can withdraw levels when the live template changes in place.
    payload[0] = {'chat_template_caps': {'reasoning_effort_levels': []}}
    ctl.apply_now()
    assert 'reasoning_effort_levels' not in gw.models[rid]['model_info']
    assert 'allowed_openai_params' not in gw.models[rid]['litellm_params']
    assert set(docker.containers) == before[0]


def test_explicit_declaration_skips_discovery(tmp_path):
    from test_leasing_compose import make_backend

    cat = catalog(explicit=True)
    be = make_backend(tmp_path, spec='1x24@8.6', catalog=cat, ui=False)
    ctl = Controller(Ledger(SqliteStore(':memory:')), be)
    calls = []
    be._probe_llama_cpp_efforts = lambda d: calls.append(d.id) or LEVELS
    out = ctl.acquire('user', [cat.resolve_endpoint(ALIAS).to_request()])
    assert out.wait.ready and not calls
    assert not be._effort_cache_path.exists()
