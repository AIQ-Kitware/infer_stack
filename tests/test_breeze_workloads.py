"""Breeze admission, pool topology, connection descriptor and workload transitions."""
import copy
from types import SimpleNamespace

import pytest

from infer_stack.leasing import Catalog, Controller, Ledger, MemoryBackend, SqliteStore, render_compose
from infer_stack.leasing import breeze
from infer_stack.leasing.envfile import build_descriptor, descriptor_env
from infer_stack.leasing.models import Deployment, DeploymentState
from infer_stack.leasing.workload import owner_for, snapshot, switch_workload


def catalog():
    fragment = breeze.catalog_fragment([0, 1], '/weights/breeze', '/voices', qwen='qwen')
    fragment['models']['q'] = {'source': 'hf://example/qwen'}
    fragment['endpoints']['qwen'] = {'model': 'q', 'engine': 'vllm', 'placement': {'gpu_indices': [1]}}
    return Catalog.from_dict(fragment)


def test_breeze_replica_identity_and_assets(tmp_path):
    cat = catalog()
    a, b = cat.resolve_requests(['tts-dual'])
    assert a.compat_key != b.compat_key
    assert a.served == b.served
    assert a.spec['placement']['gpu_indices'] == [0]
    assert b.spec['placement']['gpu_indices'] == [1]
    with pytest.raises(ValueError, match='provision'):
        breeze.check_assets(a)
    fragment = copy.deepcopy(cat.source)
    model_dir = tmp_path / 'weights'; model_dir.mkdir()
    voices_dir = tmp_path / 'voices'; voices_dir.mkdir()
    for file in breeze.MODEL_FILES:
        (model_dir / file).touch()
    (model_dir / '.local-ai-revision').write_text(breeze.BREEZE_MODEL_REF)
    for file in ('ryan.wav', 'ryan.txt'):
        (voices_dir / file).touch()
    fragment['endpoints']['breeze-gpu0']['runtime'].update(model_dir=str(model_dir), voices_dir=str(voices_dir))
    request = Catalog.from_dict(fragment).resolve_requests(['breeze-gpu0'])[0]
    breeze.check_assets(request)


def test_render_pool_survivor_and_descriptor():
    cat = catalog()
    ledger = Ledger(SqliteStore(':memory:'))
    a, b = cat.resolve_requests(['tts-dual'])
    result = ledger.acquire('owner', [a, b])
    g0, g1 = result.deployments
    options = dict(images={'vllm': 'test/vllm', 'ollama': 'test/ollama', 'litellm': 'test/litellm'},
                   ports={'ollama': 11434}, state={'runtime': '/tmp/inferstack'}, catalog=cat, litellm=True)
    dual = render_compose([g0, g1], {g0.id: [0], g1.id: [1]}, **options)
    single = render_compose([g0], {g0.id: [0]}, **options)
    services = dual.compose['services']
    name0, name1 = breeze.worker_name(g0), breeze.worker_name(g1)
    assert name0 != name1
    assert services[name0] == single.compose['services'][name0]
    assert services[breeze.GATEWAY]['ports'] == ['127.0.0.1:11441:8000']
    assert name0 in services[breeze.GATEWAY]['environment']['BREEZE_WORKERS']
    assert name1 in services[breeze.GATEWAY]['environment']['BREEZE_WORKERS']
    assert name1 not in single.compose['services'][breeze.GATEWAY]['environment']['BREEZE_WORKERS']
    assert 'ports' not in services[name0]
    assert all('breeze-gpu' not in str(route) for route in dual.litellm_routes)
    descriptor = build_descriptor(result.lease, [g0, g1], base_url='http://localhost:14042/v1',
                                  request_names={a.endpoint: a.endpoint, b.endpoint: b.endpoint})
    assert descriptor['base_url'] == breeze.BASE_URL
    assert descriptor['models'] == [breeze.MODEL_ALIAS]
    assert descriptor_env(descriptor)['BREEZE_BASE_URL'] == breeze.BASE_URL
    qwen = ledger.acquire('other', cat.resolve_requests(['qwen'])).deployments[0]
    mixed = build_descriptor(None, [g0, qwen], base_url='http://localhost:14042/v1',
                             endpoints=[a.endpoint, 'qwen'], request_names={'qwen': 'qwen'})
    assert mixed['base_url'] == 'http://localhost:14042/v1'
    assert mixed['models'] == ['qwen']
    assert mixed['endpoint_connections'][a.endpoint]['model'] == breeze.MODEL_ALIAS


def test_readiness_checks_each_replica():
    a, b = catalog().resolve_requests(['tts-dual'])
    ledger = Ledger(SqliteStore(':memory:'))
    g0, g1 = ledger.acquire('owner', [a, b]).deployments
    workers = [{'endpoint': f'http://{breeze.worker_name(g0)}:8000', 'ready': True},
               {'endpoint': f'http://{breeze.worker_name(g1)}:8000', 'ready': False}]
    http = SimpleNamespace(get=lambda *_a, **_kw: SimpleNamespace(status_code=200, json=lambda: {'workers': workers}))
    assert breeze.ready(g0, http)[0]
    assert not breeze.ready(g1, http)[0]


def test_workload_switch_retains_leases_and_protects_other_owner():
    cat = catalog()
    ledger = Ledger(SqliteStore(':memory:'))
    backend = MemoryBackend()
    controller = Controller(ledger, backend)
    owner = owner_for('default')

    def switch(bundle):
        requests = cat.resolve_requests([bundle]) if bundle else []
        plan = snapshot(controller, owner, requests)
        return switch_workload(controller, owner, requests, plan).keep

    dual = switch('tts-dual')
    original = ledger.get_lease(dual['breeze-gpu0']).deployment_ids[0]
    other = controller.acquire('pipeline-job', cat.resolve_requests(['breeze-gpu1'])).lease
    mixed = switch('tts-chat')
    assert mixed['breeze-gpu0'] == dual['breeze-gpu0']
    assert original not in backend.teardown_calls
    assert ledger.get_lease(other.id).state == 'active'
    assert ledger.get_deployment(other.deployment_ids[0]).demand == 1
    chat = switch('chat-only')
    assert chat['qwen'] == mixed['qwen']
    assert switch('chat-only') == chat
    assert switch(None) == {}
    assert ledger.get_lease(other.id).state == 'active'
