"""Tests for the KubeAI leasing backend, driven by a stateful fake kubectl.

Mirrors tests/test_leasing_compose.py: render + converge + observe + probe
without a real cluster. The real kubectl/cluster path is validated separately
on a k3s host (docs/kubeai-backend.md).
"""

from __future__ import annotations

from test_leasing_compose import access_info

import json
from pathlib import Path

import pytest
import yaml

from infer_stack.backends.kubeai import KubeaiBackend, render_models
from infer_stack.leasing import (
    Controller,
    EndpointRequest,
    Ledger,
    LeaseState,
    SqliteStore,
    vllm_structural,
)
from infer_stack.leasing.models import Deployment, DeploymentState


def vllm(gid, *, hf='org/model', served=None, tp=1, profile='rtx-4090',
         reclaim='keep-warm', protocol='chat', t=0.0, **runtime_extra):
    served_name = served or gid
    runtime = {'tensor_parallel_size': tp, 'max_model_len': 4096}
    if profile is not None:
        runtime['resource_profile'] = profile
    runtime.update(runtime_extra)
    return Deployment(
        gid, 'ck-' + gid, 'vllm', 'shared-compatible', {},
        {
            'engine': 'vllm',
            'hf_model_id': hf,
            'served_model_name': served_name,
            'runtime': runtime,
            'reclaim': reclaim,
        },
        {gid: {'served_model_name': served_name, 'protocol': protocol}},
        DeploymentState.LIVE, t, t,
    )


def ollama(gid, *, t=0.0):
    return Deployment(
        gid, 'ck-' + gid, 'ollama', 'shared-compatible', {},
        {'engine': 'ollama', 'gpu_indices': [], 'settings': {}},
        {gid: {'model': 'm:1b'}}, DeploymentState.LIVE, t, t,
    )


class FakeKubectl:
    """Stateful kubectl stand-in: `apply` reflects the manifest file."""

    def __init__(self):
        self.applied: dict[str, dict] = {}  # model name -> CR doc
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        verb = args[3] if len(args) > 3 else ''
        if verb == 'apply':
            path = Path(args[args.index('-f') + 1])
            for doc in yaml.safe_load_all(path.read_text()):
                if doc:
                    self.applied[doc['metadata']['name']] = doc
            return ''
        if verb == 'get' and args[4] == 'pods':
            # KubeAI runs one pod per applied Model; here it is up at once.
            return json.dumps({'items': [
                _pod(f'model-{name}-0', doc['metadata']['labels']['infer-stack/deployment'])
                for name, doc in self.applied.items()]})
        if verb == 'get':
            items = list(self.applied.values())
            if '-l' in args:  # emulate the label selector
                key, _, value = args[args.index('-l') + 1].partition('=')
                items = [
                    doc for doc in items
                    if (doc.get('metadata', {}).get('labels') or {})
                    .get(key) == value
                ]
            return json.dumps({'items': items})
        if verb == 'delete':
            self.applied.pop(args[5], None)
            return ''
        return ''


class FakeHttp:
    """OpenAI-surface fake: /models lists applied names, POSTs generate."""

    def __init__(self, kubectl: FakeKubectl):
        self.kubectl = kubectl

    class _Resp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    def get(self, url, **kw):
        if url.endswith('/models'):
            data = [{'id': n} for n in self.kubectl.applied]
            return self._Resp(200, {'data': data})
        return self._Resp(404, {'detail': 'not found'})

    def post(self, url, **kw):
        model = (kw.get('json') or {}).get('model')
        if model not in self.kubectl.applied:
            return self._Resp(404, {'detail': f'{model} not found'})
        if 'chat/completions' in url:
            return self._Resp(
                200, {'choices': [{'message': {'content': 'ok'}}]}
            )
        return self._Resp(200, {'choices': [{'text': 'ok'}]})


def make_backend(tmp_path, **kw):
    kubectl = FakeKubectl()
    be = KubeaiBackend(
        state_dir=tmp_path,
        run=kubectl,
        http=FakeHttp(kubectl),
        **kw,
    )
    return be, kubectl


# -- pure render -----------------------------------------------------------


def test_render_model_doc_shape():
    rendered = render_models(
        [vllm('grp-a', hf='Qwen/Q', served='qwen', tp=2)],
        namespace='kubeai', default_resource_profile=None,
    )
    assert rendered.errors == []
    (doc,) = rendered.docs
    assert doc['metadata']['name'] == 'qwen'
    assert doc['metadata']['labels']['infer-stack/deployment'] == 'grp-a'
    assert doc['metadata']['labels']['infer-stack/managed'] == 'true'
    spec = doc['spec']
    assert spec['url'] == 'hf://Qwen/Q'
    assert spec['engine'] == 'VLLM'
    assert spec['resourceProfile'] == 'rtx-4090:2'  # tp=2 -> 2 GPUs
    assert spec['minReplicas'] == 1 and spec['maxReplicas'] == 1
    assert '--tensor-parallel-size=2' in spec['args']
    # the gateway request name and vLLM's served name must agree
    assert not any(a.startswith('--served-model-name') for a in spec['args'])
    # KubeAI prepends this argument from the Model name before spec.args.
    effective = ['--served-model-name=' + doc['metadata']['name'], *spec['args']]
    assert effective.count('--served-model-name=qwen') == 1
    assert rendered.models == {'qwen': 'grp-a'}
    assert rendered.request_names == {'grp-a': 'qwen'}


def test_render_serving_knobs_reach_args():
    """The compat-key knobs flow through the same vllm_args path as compose."""
    dep = vllm('grp-k', served='q-awq', pipeline_parallel_size=2)
    dep.spec['quantization'] = 'awq'
    dep.spec['dtype'] = 'half'
    rendered = render_models(
        [dep], namespace='kubeai', default_resource_profile=None,
    )
    (doc,) = rendered.docs
    args = doc['spec']['args']
    assert '--quantization=awq' in args
    assert '--dtype=half' in args
    assert '--pipeline-parallel-size=2' in args
    assert doc['spec']['resourceProfile'] == 'rtx-4090:2'  # pp counts


def test_render_attention_backend_reaches_cr_env():
    """attention_backend is a vLLM env var, so it lands in the Model CR's env
    map (not spec.args) — parity with the compose backend's environment."""
    rendered = render_models(
        [vllm('grp-attn', served='q', attention_backend='TORCH_SDPA')],
        namespace='kubeai', default_resource_profile=None,
    )
    (doc,) = rendered.docs
    assert doc['spec']['env'] == {'VLLM_ATTENTION_BACKEND': 'TORCH_SDPA'}
    assert not any('attention' in a.lower() for a in doc['spec']['args'])


@pytest.mark.parametrize('launch', [
    {'serve_recipe': 'hyperqwen-3090-single'},       # a legacy entry, translated
    {'command': ['single']},
    {'image': 'my-vllm:foo'},
    {'mounts': {'/cache': 'x/cache'}},
])
def test_render_refuses_a_custom_container_launch(launch):
    rendered = render_models(
        [vllm('grp-q38', **launch)],
        namespace='kubeai', default_resource_profile=None,
    )
    assert rendered.docs == []
    assert rendered.unrenderable == {'grp-q38'}
    assert len(rendered.errors) == 1
    assert 'the compose backend supports' in rendered.errors[0]


def test_render_omits_env_without_attention_backend():
    rendered = render_models(
        [vllm('grp-a', served='q')],
        namespace='kubeai', default_resource_profile=None,
    )
    (doc,) = rendered.docs
    assert 'env' not in doc['spec']


def test_render_explicit_profile_count_wins():
    """A `profile:N` value is passed through, not re-suffixed."""
    rendered = render_models(
        [vllm('a', profile='l4:4')],
        namespace='kubeai', default_resource_profile=None,
    )
    assert rendered.docs[0]['spec']['resourceProfile'] == 'l4:4'


def test_render_missing_profile_is_unrenderable():
    """No resource profile anywhere -> loud error, never an invalid CR."""
    rendered = render_models(
        [vllm('a', profile=None)],
        namespace='kubeai', default_resource_profile=None,
    )
    assert rendered.docs == []
    assert rendered.unrenderable == {'a'}
    assert any('resource profile' in e for e in rendered.errors)
    # ...but the settings-level default fills it in
    rendered = render_models(
        [vllm('a', profile=None)],
        namespace='kubeai', default_resource_profile='default-gpu',
    )
    assert rendered.errors == []
    assert rendered.docs[0]['spec']['resourceProfile'] == 'default-gpu:1'


def test_render_ollama_is_unrenderable():
    rendered = render_models(
        [ollama('daemon')],
        namespace='kubeai', default_resource_profile='p',
    )
    assert rendered.unrenderable == {'daemon'}
    assert any('ollama' in e.lower() for e in rendered.errors)


def test_render_name_collision_oldest_wins():
    a = vllm('grp-old', served='qwen', t=0)
    b = vllm('grp-new', served='qwen', t=1)
    rendered = render_models(
        [a, b], namespace='kubeai', default_resource_profile=None,
    )
    assert rendered.models == {'qwen': 'grp-old'}
    assert rendered.unrenderable == {'grp-new'}
    assert any(e.startswith('grp-new') and 'grp-old' in e
               for e in rendered.errors)


# -- converge / apply / observe ---------------------------------------------


def test_converge_applies_and_observes(tmp_path):
    be, kubectl = make_backend(tmp_path)
    be.converge([vllm('grp-a', served='qwen')])
    assert be.models_file.exists()
    assert 'qwen' in kubectl.applied
    assert be.observe() == {'grp-a'}


def test_converge_render_only_defers_apply(tmp_path):
    be, kubectl = make_backend(tmp_path)
    be.converge([vllm('grp-a', served='qwen')], apply=False)
    assert be.models_file.exists()
    assert kubectl.applied == {}          # nothing hit the cluster
    assert be.observe() == set()
    be.apply()                            # the coalesced apply catches up
    assert be.observe() == {'grp-a'}


def test_converge_prunes_dropped_models(tmp_path):
    be, kubectl = make_backend(tmp_path)
    be.converge([vllm('a', served='aa', t=0), vllm('b', served='bb', t=1)])
    assert set(kubectl.applied) == {'aa', 'bb'}
    be.converge([vllm('a', served='aa', t=0)])
    assert set(kubectl.applied) == {'aa'}  # bb pruned
    be.converge([])
    assert kubectl.applied == {}


def test_converge_surfaces_collision_as_unplaced(tmp_path):
    be, _ = make_backend(tmp_path)
    be.converge([
        vllm('grp-old', served='qwen', t=0),
        vllm('grp-new', served='qwen', t=1),
    ])
    assert 'grp-new' in be.last_unplaced
    assert any('grp-new' in e for e in be.last_errors)
    assert be.observe() == {'grp-old'}


def test_prune_never_touches_unmanaged_models(tmp_path):
    """A hand-applied Model (no infer-stack labels) must survive converges —
    prune diffs only against the managed-label selector."""
    be, kubectl = make_backend(tmp_path)
    kubectl.applied['hand-rolled'] = {
        'metadata': {'name': 'hand-rolled', 'labels': {}}
    }
    be.converge([vllm('a', served='aa')])
    assert 'hand-rolled' in kubectl.applied   # untouched by the prune
    assert be.observe() == {'a'}              # and invisible to observe
    be.converge([])
    assert 'hand-rolled' in kubectl.applied   # even a full drain spares it


def test_observe_is_best_effort_on_kubectl_failure(tmp_path):
    def broken(args):
        raise RuntimeError('no cluster')

    be = KubeaiBackend(state_dir=tmp_path, run=broken, http=object())
    assert be.observe() == set()


def test_node_inventory_keeps_capacity_when_allocation_is_unavailable(tmp_path):
    node = {'metadata': {'name': 'worker', 'labels': {'nvidia.com/gpu.product': 'L4'}},
            'status': {'allocatable': {'nvidia.com/gpu': '2'},
                       'conditions': [{'type': 'Ready', 'status': 'True'}]}}
    def run(args):
        if 'nodes' in args:
            return json.dumps({'items': [node]})
        raise RuntimeError('pod-list RBAC failure')
    backend = KubeaiBackend(state_dir=tmp_path, run=run)
    observed = backend.node_inventory()
    assert observed['nodes'][0]['gpu_count'] == 2
    assert observed['nodes'][0]['gpu_requested'] is None
    assert observed['errors']['pods'] and observed['source'] == 'kubernetes'


# -- probe / access -----------------------------------------------------------


def test_probe_ready_requires_generation(tmp_path):
    be, kubectl = make_backend(tmp_path)
    dep = vllm('grp-a', served='qwen')
    assert not be.probe_ready(dep, 'grp-a').ready  # nothing applied yet
    be.converge([dep])
    assert be.probe_ready(dep, 'grp-a').ready


def test_probe_ready_completions_protocol(tmp_path):
    be, _ = make_backend(tmp_path)
    dep = vllm('grp-a', served='qwen', protocol='completions')
    be.converge([dep])
    assert be.probe_ready(dep, 'grp-a').ready


def test_access_maps_endpoints_to_model_names(tmp_path):
    be, _ = make_backend(tmp_path, base_url='http://10.0.0.5:8000/openai/v1/')
    be.converge([vllm('grp-a', served='qwen-32b')])
    info = access_info(be, ['grp-a'])
    assert info['base_url'] == 'http://10.0.0.5:8000/openai/v1'
    assert info['api_key'] == 'EMPTY'          # unauthenticated gateway
    assert info['api_key_env'] is None
    assert info['request_names'] == {'grp-a': 'qwen-32b'}


# -- controller + ledger integration ------------------------------------------


def _req(endpoint, *, profile='rtx-4090', reclaim='stop'):
    return EndpointRequest(
        endpoint=endpoint,
        engine='vllm',
        structural=vllm_structural(model_ref=endpoint),
        capacity={'max_model_len': 4096},
        spec={
            'engine': 'vllm',
            'hf_model_id': f'org/{endpoint}',
            'served_model_name': endpoint,
            'runtime': {'resource_profile': profile},
            'reclaim': reclaim,
        },
        served={'served_model_name': endpoint, 'protocol': 'chat'},
    )


def make_controller(tmp_path):
    ledger = Ledger(SqliteStore(str(tmp_path / 'ledger.db')))
    be, kubectl = make_backend(tmp_path / 'state')
    return Controller(ledger, be), be, kubectl


def test_acquire_release_lifecycle(tmp_path):
    ctl, be, kubectl = make_controller(tmp_path)
    out = ctl.acquire('alice', [_req('qwen')], wait=True, timeout=10)
    assert out.wait is not None and out.wait.ready
    assert set(kubectl.applied) == {'qwen'}

    rel = ctl.release(out.lease.id)
    assert ctl.ledger.get_lease(out.lease.id).state == LeaseState.RELEASED
    # reclaim=stop -> the Model leaves the desired set and is pruned
    assert kubectl.applied == {}
    assert rel.reconcile is not None


def test_acquire_missing_profile_commits_nothing(tmp_path):
    """An unrenderable deployment fails admission, as an unplaceable one does
    on compose: the preview refuses it before any lease is written or any
    kubectl apply runs."""
    from infer_stack.leasing.backend import PlacementError

    ctl, be, kubectl = make_controller(tmp_path)
    with pytest.raises(PlacementError, match='resource profile'):
        ctl.acquire('alice', [_req('qwen', profile=None)], wait=False)
    leases, deployments = ctl.ledger.status()
    assert leases == []
    assert not any('apply' in call for call in kubectl.calls)
    assert kubectl.applied == {}


def test_kubeai_takes_the_admission_path(tmp_path):
    """One acquire path: KubeAI admits by preview and commits no GPUs."""
    ctl, be, kubectl = make_controller(tmp_path)
    out = ctl.acquire('alice', [_req('qwen')], wait=False)
    (deployment,) = out.deployments
    assert deployment.assigned_gpus == []     # committed, and empty
    assert ctl._unresolved_allocations() == []


def test_status_shows_no_gpu_for_a_cluster_scheduled_deployment(tmp_path):
    """The committed allocation is empty, which must not read as "cpu"."""
    from infer_stack.cli.commands_leasing import _gpu_label, _placement_view

    ctl, be, kubectl = make_controller(tmp_path)
    out = ctl.acquire('alice', [_req('qwen')], wait=False)
    observed, assignments = _placement_view(ctl)
    (deployment,) = out.deployments
    assert _gpu_label(deployment.id, observed, assignments) == '-'


def test_queued_acquire_of_an_unrenderable_endpoint_fails_at_once(tmp_path):
    """The cluster is the queue, but it cannot queue what it cannot render."""
    from infer_stack.leasing.backend import PlacementError

    ctl, be, kubectl = make_controller(tmp_path)
    slept = []
    ctl.sleep = slept.append
    with pytest.raises(PlacementError, match='resource profile'):
        ctl.acquire('alice', [_req('qwen', profile=None)], wait=False,
                    wait_for_placement=True, timeout=600)
    assert slept == []


def test_keep_warm_stays_resident_after_release(tmp_path):
    ctl, be, kubectl = make_controller(tmp_path)
    out = ctl.acquire(
        'alice', [_req('qwen', reclaim='keep-warm')], wait=False,
    )
    ctl.release(out.lease.id)
    assert set(kubectl.applied) == {'qwen'}   # idle keep-warm stays up
    ctl.evict(None)
    assert kubectl.applied == {}              # evict frees the cluster


def test_existing_on_demand_model_survives_zero_without_recreating_missing_idle(tmp_path):
    class ZeroReplicaKubectl(FakeKubectl):
        def __call__(self, args):
            if 'get' in args and 'pods' in args:
                return json.dumps({'items': []})
            return super().__call__(args)

    run = ZeroReplicaKubectl()
    backend = KubeaiBackend(state_dir=tmp_path / 'state', run=run, http=FakeHttp(run))
    store = SqliteStore(str(tmp_path / 'ledger.db'))
    controller = Controller(Ledger(store), backend)
    request = _req('cold', reclaim='keep-warm')
    request.spec['runtime']['min_replicas'] = 0
    try:
        acquired = controller.acquire('alice', [request], wait=False)
        controller.release(acquired.lease.id)
        controller.gc()
        assert set(run.applied) == {'cold'}
        run.applied.clear()  # external removal is not permission to restart idle
        controller.reconcile()
        assert run.applied == {}
    finally:
        store.close()

# -- edge cases / preflight ----------------------------------------------------


def test_converge_decline_raises_converge_aborted(tmp_path, monkeypatch):
    """assume_yes=False + a declined diff must raise ConvergeAborted (which the
    controller turns into a full lease rollback)."""
    from infer_stack.leasing.backend import ConvergeAborted

    be, kubectl = make_backend(tmp_path, assume_yes=False)
    monkeypatch.setattr(
        'infer_stack.diff_prompt.confirm_writes',
        lambda *a, **kw: False,
    )
    with pytest.raises(ConvergeAborted):
        be.converge([vllm('grp-a', served='qwen')])
    assert kubectl.applied == {}          # nothing reached the cluster


def test_apply_failure_carries_setup_hint(tmp_path):
    """A kubectl apply failure must say what to check, not just traceback."""
    calls = []

    def kubectl(args):
        calls.append(args)
        if len(args) > 3 and args[3] == 'apply':
            raise RuntimeError('the server could not find the requested resource')
        return json.dumps({'items': []})

    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=object())
    with pytest.raises(RuntimeError, match='KubeAI chart installed'):
        be.converge([vllm('grp-a', served='qwen')])


def test_corrupt_sidecar_degrades_gracefully(tmp_path):
    be, _ = make_backend(tmp_path)
    be.converge([vllm('grp-a', served='qwen')])
    be._state_file.write_text('{not json')
    info = access_info(be, ['grp-a'])
    # falls back to the slug-of-endpoint guess rather than crashing
    assert info['request_names'] == {'grp-a': 'grp-a'}
    be.apply()  # and apply still works (prunes against an empty wanted-set...
    # ...which would drop qwen; the next converge re-renders it. No crash is
    # the contract here.)


def test_probe_not_ready_when_gateway_down(tmp_path):
    class DownHttp:
        def get(self, url, **kw):
            raise ConnectionError('refused')

        def post(self, url, **kw):
            raise ConnectionError('refused')

    kubectl = FakeKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=DownHttp())
    dep = vllm('grp-a', served='qwen')
    be.converge([dep])
    ready = be.probe_ready(dep, 'grp-a')
    assert not ready.ready


def test_doctor_all_green(tmp_path):
    be, kubectl = make_backend(tmp_path)
    checks = be.doctor()
    assert all(ok for _, ok, _ in checks), checks
    names = [c[0] for c in checks]
    assert any('cluster' in n for n in names)
    assert any('CRD' in n for n in names)
    assert any("KubeAI's API" in n for n in names)


def test_doctor_stops_at_first_missing_dependency(tmp_path):
    def no_cluster(args):
        raise RuntimeError('connection refused')

    be = KubeaiBackend(state_dir=tmp_path, run=no_cluster, http=object())
    checks = be.doctor()
    assert checks[0][1] is False
    assert 'kubeconfig' in checks[0][2]
    assert 'k3s' not in checks[0][2].lower()
    assert len(checks) == 1               # later checks would only cascade


def test_doctor_reports_gateway_down(tmp_path):
    class DownHttp:
        def get(self, url, **kw):
            raise ConnectionError('refused')

    kubectl = FakeKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=DownHttp())
    checks = be.doctor()
    gateway = [c for c in checks if c[0].startswith("KubeAI's API")][0]
    assert gateway[1] is False
    assert 'infer-stack kube status' in gateway[2]


def test_doctor_cli_exit_codes(tmp_path, monkeypatch, capsys):
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.cli.commands_runtime import DoctorCLI

    kubectl = FakeKubectl()
    be = KubeaiBackend(
        state_dir=tmp_path, run=kubectl, http=FakeHttp(kubectl),
    )
    monkeypatch.setattr(cl, '_make_backend', lambda config, **kw: be)
    assert DoctorCLI.main(argv=[]) == 0
    assert 'all checks passed' in capsys.readouterr().out

    be.run = lambda args: (_ for _ in ()).throw(RuntimeError('down'))
    assert DoctorCLI.main(argv=[]) == 1
    out = capsys.readouterr().out
    assert 'FAIL' in out


def test_doctor_cli_backends_without_preflight(monkeypatch, capsys):
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.cli.commands_runtime import DoctorCLI
    from infer_stack.leasing import NullBackend

    monkeypatch.setattr(
        cl, '_make_backend', lambda config, **kw: NullBackend()
    )
    assert DoctorCLI.main(argv=[]) == 0
    assert 'nothing to verify' in capsys.readouterr().out


# -- the LiteLLM gateway in front of the cluster (plan step K1) ---------------
#
# Real-cluster evidence: dev/e2e_tests/kubeai_k3s.sh. Without the gateway a
# card's alias got HTTP 404 from KubeAI; with it the same request answered.


UPSTREAM = 'http://10.43.0.9/openai/v1'


class GatewayHttp(FakeHttp):
    """The LiteLLM gateway on 127.0.0.1, routing by its rendered model_list."""

    def __init__(self, kubectl, gateway_dir):
        super().__init__(kubectl)
        self.gateway_dir = Path(gateway_dir)

    def _routes(self):
        cfg = self.gateway_dir / 'litellm_config.yaml'
        doc = yaml.safe_load(cfg.read_text()) if cfg.exists() else {}
        return {e['model_name']: e['litellm_params'] for e in doc.get('model_list') or []}

    def get(self, url, **kw):
        if url.startswith('http://127.0.0.1:') and url.endswith('/models'):
            return self._Resp(200, {'data': [{'id': a} for a in self._routes()]})
        return super().get(url, **kw)

    def post(self, url, **kw):
        if url.startswith('http://127.0.0.1:'):
            route = self._routes().get((kw.get('json') or {}).get('model'))
            if route is None or route['api_base'] != UPSTREAM:
                return self._Resp(404, {'detail': 'no such alias'})
            kw = {**kw, 'json': {**kw['json'], 'model': route['model'].split('/', 1)[1]}}
        return super().post(url, **kw)


def make_gateway_backend(tmp_path):
    from infer_stack.leasing.compose import ComposeBackend
    from test_leasing_compose import FakeDocker

    kubectl = FakeKubectl()
    gateway = ComposeBackend(
        state_dir=tmp_path / 'gateway', inventory={'gpu_count': 0, 'gpus': []},
        run=FakeDocker(), http=GatewayHttp(kubectl, tmp_path / 'gateway'),
        project='infer-stack-gateway', litellm=True, ui=False,
        images={'litellm': 'litellm:test'},
    )
    be = KubeaiBackend(state_dir=tmp_path / 'kubeai', run=kubectl,
                       http=gateway.http, gateway=gateway, gateway_upstream=UPSTREAM)
    return be, kubectl


def test_gateway_routes_each_alias_to_its_model(tmp_path):
    be, _ = make_gateway_backend(tmp_path)
    dep = vllm('grp-a', served='Qwen/Qwen2.5-0.5B')
    dep.served = {'Qwen/Qwen2.5-0.5B': {'served_model_name': 'Qwen/Qwen2.5-0.5B',
                                        'protocol': 'chat'}}
    be.converge([dep])
    route = GatewayHttp._routes(be.gateway.http)['Qwen/Qwen2.5-0.5B']
    assert route == {'model': 'openai/qwen-qwen2-5-0-5b', 'api_base': UPSTREAM,
                     'api_key': 'EMPTY'}


def test_with_a_gateway_clients_use_the_alias_and_the_managed_key(tmp_path):
    be, _ = make_gateway_backend(tmp_path)
    dep = vllm('grp-a', served='Qwen/Qwen2.5-0.5B')
    dep.served = {'tiny': {'served_model_name': 'Qwen/Qwen2.5-0.5B', 'protocol': 'chat'}}
    be.converge([dep])
    info = access_info(be, ['tiny'])
    assert info['request_names'] == {'tiny': 'tiny'}        # the alias, as on compose
    assert info['base_url'].startswith('http://127.0.0.1:')
    assert info['api_key'] == be.front_door().master_key()
    # Ready is judged the way a client sees it: the alias, through the gateway.
    assert be.probe_ready(dep, 'tiny').ready


def test_without_a_gateway_clients_still_see_kubeai_directly(tmp_path):
    be, _ = make_backend(tmp_path)
    be.converge([vllm('grp-a', served='qwen-32b')])
    assert be.litellm is False
    assert access_info(be, ['grp-a'])['request_names'] == {'grp-a': 'qwen-32b'}


def test_rotating_the_key_recreates_the_gateway_in_front_of_the_cluster(tmp_path):
    from infer_stack.leasing.residency import FINGERPRINT_LABEL

    be, _ = make_gateway_backend(tmp_path)
    ledger = Ledger(SqliteStore(str(tmp_path / 'ledger.db')))
    ctl = Controller(ledger, be)
    out = ctl.acquire('alice', [_req('qwen', profile='cpu')], wait=False)
    ctl.release(out.lease.id)
    old = be.front_door().master_key()

    def fingerprint():
        doc = yaml.safe_load(be.gateway.compose_file.read_text())
        return doc['services']['litellm']['labels'][FINGERPRINT_LABEL]

    before = fingerprint()
    ctl.rotate_gateway_key()
    assert be.front_door().master_key() != old
    assert fingerprint() != before


# -- strict residency from pods, and crash diagnosis (plan steps K2, K4) ------
#
# Pod shapes follow real `kubectl get pods -o json` output captured on k3s +
# KubeAI 0.23.4: KubeAI copies the Model's labels onto its pods, and a pod
# whose engine rejected a flag reads Running, restartCount 1, lastState
# terminated {exitCode: 2, reason: Error}.


def _pod(name, gid, *, state=None, restarts=0, last=None, ready=False,
         conditions=None, statuses=True):
    status = {'phase': 'Running',
              'conditions': conditions or [{'type': 'Ready',
                                            'status': 'True' if ready else 'False'}]}
    if statuses:
        status['containerStatuses'] = [{
            'name': 'server', 'restartCount': restarts,
            'state': state or {'running': {'startedAt': 't'}},
            'lastState': {'terminated': last} if last else {},
        }]
    return {'metadata': {'name': name, 'labels': {
                'infer-stack/deployment': gid, 'infer-stack/managed': 'true',
                'model': name.split('-')[1], 'app': 'model'}},
            'status': status}


class PodKubectl(FakeKubectl):
    """FakeKubectl plus pods and per-pod logs (current, and --previous)."""

    def __init__(self):
        super().__init__()
        self.pods: list[dict] = []
        self.logs: dict[tuple[str, bool], str] = {}
        self.fail_pods = False

    def __call__(self, args):
        if len(args) > 4 and args[3] == 'get' and args[4] == 'pods':
            self.calls.append(args)
            if self.fail_pods:
                raise RuntimeError('connection refused')
            return json.dumps({'items': self.pods})
        if len(args) > 3 and args[3] == 'logs':
            self.calls.append(args)
            return self.logs.get((args[4], '--previous' in args), '')
        return super().__call__(args)


def make_pod_backend(tmp_path):
    kubectl = PodKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=FakeHttp(kubectl))
    return be, kubectl


def test_residency_reads_pods_and_never_guesses(tmp_path):
    from infer_stack.leasing.residency import ResidencyUnknown

    be, kubectl = make_pod_backend(tmp_path)
    kubectl.pods = [_pod('model-qwen-1', 'grp-a', ready=True)]
    pod = be.residency().unique_unit('grp-a')
    assert (pod.state, pod.health, pod.labelled) == ('running', 'healthy', True)
    kubectl.fail_pods = True
    with pytest.raises(ResidencyUnknown):
        be.residency()                    # a failed look is never "nothing running"


def test_an_unschedulable_pod_says_why(tmp_path):
    be, kubectl = make_pod_backend(tmp_path)
    kubectl.pods = [_pod('model-big-1', 'grp-b', statuses=False, conditions=[
        {'type': 'PodScheduled', 'status': 'False', 'reason': 'Unschedulable'}])]
    (pod,) = be.residency().units('grp-b')
    assert (pod.state, pod.reason, pod.warm) == ('created', 'Unschedulable', False)


def test_a_rejected_flag_fails_the_wait_with_the_engines_words(tmp_path):
    be, kubectl = make_pod_backend(tmp_path)
    dep = vllm('grp-x', served='broken')
    be.converge([dep])
    kubectl.pods = [_pod('model-broken-1', 'grp-x', restarts=1,
                         last={'exitCode': 2, 'reason': 'Error'})]
    kubectl.logs[('model-broken-1', True)] = (
        'usage: ...\napi_server.py: error: unrecognized arguments: --bogus\n')
    be.http.post = lambda url, **kw: FakeHttp._Resp(503, {'detail': 'not ready'})
    probe = be.probe_ready(dep, 'grp-x')
    assert probe.fatal and not probe.ready
    assert 'unrecognized arguments: --bogus' in probe.detail   # the previous run's log
    assert 'rejected a command-line flag' in probe.detail


def test_a_slow_start_is_not_a_failure(tmp_path):
    be, kubectl = make_pod_backend(tmp_path)
    dep = vllm('grp-y', served='slow')
    be.converge([dep])
    kubectl.pods = [_pod('model-slow-1', 'grp-y')]           # running, not ready
    be.http.post = lambda url, **kw: FakeHttp._Resp(503, {'detail': 'not ready'})
    probe = be.probe_ready(dep, 'grp-y')
    assert not probe.ready and not probe.fatal


def test_gc_orphans_on_kubeai_finds_nothing_to_remove(tmp_path, monkeypatch, capsys):
    """Residency selects pods by infer-stack's label, so none is an orphan:
    the command runs on kubeai and never deletes anything."""
    from infer_stack.cli import commands_leasing

    be, kubectl = make_pod_backend(tmp_path)
    kubectl.pods = [_pod('model-a-0', 'grp-1', ready=True)]
    ctl = Controller(Ledger(SqliteStore(str(tmp_path / 'l.db'))), be)
    monkeypatch.setattr(commands_leasing, '_open_controller', lambda *a, **k: ctl)
    assert commands_leasing.GcCLI.main(argv=['--orphans', '--yes']) == 0
    assert 'removed 0' in capsys.readouterr().out
    assert not any('delete' in call or 'rm' in call for call in kubectl.calls)


def test_runtime_env_reaches_the_model_like_it_reaches_a_container():
    rendered = render_models(
        [vllm('grp-e', served='q', env={'MODE': 'fast', 'CTX': '{max_model_len}', 'ON': True},
              attention_backend='TORCH_SDPA')],
        namespace='kubeai', default_resource_profile='cpu',
    )
    (doc,) = rendered.docs
    assert doc['spec']['env'] == {'MODE': 'fast', 'CTX': '4096', 'ON': 'true',
                                  'VLLM_ATTENTION_BACKEND': 'TORCH_SDPA'}


# -- the front door: same settings, same approval, same routes (P3) -----------


def make_front_door_backend(tmp_path, **gateway_kw):
    from infer_stack.leasing.compose import ComposeBackend
    from test_leasing_compose import FakeDocker

    kubectl = FakeKubectl()
    gateway = ComposeBackend(
        state_dir=tmp_path / 'gateway', inventory={'gpu_count': 0, 'gpus': []},
        run=FakeDocker(), http=GatewayHttp(kubectl, tmp_path / 'gateway'),
        project='infer-stack-gateway', litellm=True,
        images={'litellm': 'litellm:test', 'open-webui': 'owui:test',
                'nginx': 'nginx:test', 'postgres': 'pg:test'},
        **gateway_kw,
    )
    be = KubeaiBackend(state_dir=tmp_path / 'kubeai', run=kubectl,
                       http=gateway.http, gateway=gateway, gateway_upstream=UPSTREAM)
    return be, kubectl


def _services(be):
    doc = yaml.safe_load(be.gateway.compose_file.read_text())
    return set(doc['services'])


def test_the_gateway_project_takes_the_front_door_settings(tmp_path):
    be, _ = make_front_door_backend(tmp_path, ui=True, reverse_proxy=True)
    from infer_stack.leasing.gateway import NGINX_SERVICE, OPEN_WEBUI_SERVICE

    be.converge([vllm('grp-a', served='tiny')], apply=False)
    assert {'litellm', OPEN_WEBUI_SERVICE, NGINX_SERVICE} <= _services(be)


def test_dynamic_routing_gives_each_dedicated_deployment_its_own_model(tmp_path):
    be, kubectl = make_front_door_backend(tmp_path, dynamic_routing=True)
    a = vllm('grp-aaaaaaaa1111', served='tiny', t=1.0)
    b = vllm('grp-bbbbbbbb2222', served='tiny', t=2.0)
    for dep in (a, b):
        dep.served = {'tiny': {'served_model_name': 'tiny', 'protocol': 'chat'}}
    be.converge([a, b], apply=False)
    models = yaml.safe_load_all(be.models_file.read_text())
    assert {m['metadata']['name'] for m in models} == {'tiny-aaaaaaaa', 'tiny-bbbbbbbb'}
    routes = json.loads((be.gateway.state_dir / 'litellm_routes.json').read_text())
    assert sorted(r['litellm_params']['model'] for r in routes) == [
        'openai/tiny-aaaaaaaa', 'openai/tiny-bbbbbbbb']
    assert {r['model_name'] for r in routes} == {'tiny'}   # one alias, two upstreams
    assert 'postgres-litellm' in _services(be)


def test_catalog_endpoints_are_routed_before_they_run(tmp_path):
    """The static superset, as on compose: acquiring a catalog endpoint does
    not change the gateway's config, so the gateway is not recreated."""
    from infer_stack.leasing import Catalog

    be, _ = make_front_door_backend(tmp_path)
    be.catalog = Catalog.from_dict({
        'models': {'m': {'source': 'hf://org/m'}},
        # Same runtime as the ``vllm`` fixture below, so the catalog route and
        # the deployment serving it advertise the same window.
        'endpoints': {'tiny': {'engine': 'vllm', 'model': 'm',
                               'runtime': {'tensor_parallel_size': 1,
                                           'max_model_len': 4096}}},
    })
    be.converge([], apply=False)
    before = (be.gateway.state_dir / 'litellm_config.yaml').read_text()
    assert 'tiny' in before
    dep = vllm('grp-a', served='tiny')
    dep.served = {'tiny': {'served_model_name': 'tiny', 'protocol': 'chat'}}
    be.converge([dep], apply=False)
    assert (be.gateway.state_dir / 'litellm_config.yaml').read_text() == before


def test_the_gateways_changes_are_approved_in_the_preview(tmp_path, monkeypatch):
    """One approval, before the lease commits: a decline writes neither the
    Models nor the gateway's route registry."""
    from infer_stack import diff_prompt as dp
    from infer_stack.leasing.backend import ConvergeAborted

    be, _ = make_front_door_backend(tmp_path)
    be.assume_yes = be.gateway.assume_yes = False
    asked = []
    monkeypatch.setattr(dp, 'confirm_writes', lambda changed, **kw: asked.append(
        sorted(p.name for p in changed)) or False)
    with pytest.raises(ConvergeAborted):
        be.preview([vllm('grp-a', served='tiny')], approve=True)
    assert not be.models_file.exists()
    assert not be.gateway.gateway._registry_file.exists()

    asked.clear()
    monkeypatch.setattr(dp, 'confirm_writes', lambda changed, **kw: asked.append(
        sorted(p.name for p in changed)) or True)
    desired = [vllm('grp-a', served='tiny')]
    be.preview(desired, approve=True)
    approved = be.last_preview_digest
    assert any('litellm_config.yaml' in names for names in asked)
    asked.clear()
    be.converge(desired, apply=False)
    assert asked == []                                # not asked a second time
    assert be.last_planned_digest == approved         # the approved-digest guard holds


def test_routes_list_shows_kubeai_upstreams(tmp_path, monkeypatch, capsys):
    from infer_stack.cli import commands_leasing

    be, _ = make_front_door_backend(tmp_path)
    dep = vllm('grp-a', served='Qwen/Qwen2.5-0.5B')
    dep.served = {'tiny': {'served_model_name': 'Qwen/Qwen2.5-0.5B', 'protocol': 'chat'}}
    be.converge([dep], apply=False)
    ctl = Controller(Ledger(SqliteStore(str(tmp_path / 'l.db'))), be)
    monkeypatch.setattr(commands_leasing, '_open_controller', lambda *a, **k: ctl)
    capsys.readouterr()                                  # the render's own output
    assert commands_leasing.RoutesListCLI.main(argv=['--json']) == 0
    (row,) = json.loads(capsys.readouterr().out)['routes']
    assert row['name'] == 'tiny' and row['engine'] == 'upstream'
    assert row['target'] == 'qwen-qwen2-5-0-5b' and row['upstream'] == UPSTREAM


def test_the_front_doors_settings_are_in_the_recovery_profile(tmp_path):
    be, _ = make_front_door_backend(tmp_path, ui=True, dynamic_routing=True)
    profile = be.render_profile()
    assert profile['gateway']['ui'] is True and profile['gateway']['dynamic_routing'] is True
    other, _ = make_front_door_backend(tmp_path / 'other')
    other.use_profile(profile)
    assert other.gateway.ui is True and other.dynamic_routing is True
    other.use_profile({**profile, 'gateway': True})     # a profile from before
    assert other.dynamic_routing is True                 # keeps what it has


# -- placement information: profiles chosen by GPU size (P4) ------------------

SIZED_PROFILES = {
    'small': {'nodeSelector': {'nvidia.com/gpu.product': 'FAKE-24G'}},
    'big': {'nodeSelector': {'nvidia.com/gpu.product': 'FAKE-80G'}},
    'generic': {'limits': {'nvidia.com/gpu': '1'}},          # the chart's kind
}


def _gpu_node(name, product, mib, count=2):
    return {'metadata': {'name': name, 'labels': {
                'nvidia.com/gpu.product': product, 'nvidia.com/gpu.memory': str(mib)}},
            'status': {'allocatable': {'nvidia.com/gpu': str(count)}}}


class SizedKubectl(FakeKubectl):
    """A cluster with a 24 GiB node and an 80 GiB node, and the chart's config."""

    def __call__(self, args):
        if len(args) > 4 and args[3] == 'get' and args[4] == 'nodes':
            return json.dumps({'items': [_gpu_node('a', 'FAKE-24G', 24576),
                                         _gpu_node('b', 'FAKE-80G', 81920)]})
        if len(args) > 4 and args[3] == 'get' and args[4] == 'configmap':
            system = yaml.safe_dump({'resourceProfiles': SIZED_PROFILES})
            return json.dumps({'data': {'system.yaml': system}})
        return super().__call__(args)


def _sized(gid, min_vram, **runtime):
    dep = vllm(gid, profile=None, **runtime)
    dep.spec['placement'] = {'min_vram_gib': min_vram}
    return dep


def test_min_vram_gib_picks_the_smallest_profile_that_fits(tmp_path):
    kubectl = SizedKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=FakeHttp(kubectl))
    be.converge([_sized('grp-a', 40), _sized('grp-b', 10)])
    profiles = {doc['metadata']['labels']['infer-stack/deployment']: doc['spec']['resourceProfile']
                for doc in kubectl.applied.values()}
    assert profiles == {'grp-a': 'big:1', 'grp-b': 'small:1'}


def test_an_explicit_profile_wins_and_too_large_is_refused(tmp_path):
    kubectl = SizedKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=FakeHttp(kubectl))
    explicit = _sized('grp-a', 40, resource_profile='generic')
    be.converge([explicit, _sized('grp-b', 200)], apply=False)
    assert be.last_unplaced == {'grp-b'}
    assert any('no resource profile has GPUs that large' in e for e in be.last_errors)
    (doc,) = yaml.safe_load_all(be.models_file.read_text())
    assert doc['spec']['resourceProfile'] == 'generic:1'


def test_sizing_reads_the_cluster_only_when_asked(tmp_path):
    kubectl = SizedKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=FakeHttp(kubectl))
    be.converge([vllm('grp-a')], apply=False)
    assert not any('nodes' in call or 'configmap' in call for call in kubectl.calls)


def test_catalog_suggest_on_kubeai_sizes_to_the_cluster(tmp_path, monkeypatch, capsys):
    from infer_stack.cli import commands_catalog, commands_leasing

    kubectl = SizedKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=FakeHttp(kubectl))
    monkeypatch.setattr(commands_leasing, '_make_backend', lambda config, **kw: be)
    monkeypatch.setenv('INFER_STACK_CONFIG_DIR', str(tmp_path / 'config'))
    assert commands_catalog.CatalogSuggestCLI.main(argv=['--backend', 'kubeai']) == 0
    out, err = capsys.readouterr()
    assert "largest GPU node" in err
    values = yaml.safe_load(err[err.index('resourceProfiles:'):])['resourceProfiles']
    assert values['nvidia-fake-80g']['nodeSelector'] == {'nvidia.com/gpu.product': 'FAKE-80G'}
    assert 'gpu_indices' not in out                    # no host indices on a cluster


def test_a_recorded_measurement_picks_the_profile(tmp_path):
    """`measure --record` works on kubeai: the overlay fills min_vram_gib."""
    from infer_stack.leasing.vram import measurement_key_for_spec

    kubectl = SizedKubectl()
    be = KubeaiBackend(state_dir=tmp_path, run=kubectl, http=FakeHttp(kubectl))
    dep = vllm('grp-a', profile=None)
    be.measurements.record(measurement_key_for_spec(dep.spec), 50.0, endpoint='grp-a')
    be.converge([dep], apply=False)
    (doc,) = yaml.safe_load_all(be.models_file.read_text())
    assert doc['spec']['resourceProfile'] == 'big:1'


# -- the gateway inside the cluster (P5) ----------------------------------------


class ClusterKubectl(FakeKubectl):
    """FakeKubectl that keeps the gateway's objects apart from the Models."""

    def __init__(self):
        super().__init__()
        self.gateway_objects: dict[str, dict] = {}
        self.rollouts = 0

    def __call__(self, args):
        if len(args) > 4 and args[3] == 'get' and args[4] == 'nodes':
            return json.dumps({'items': [{'status': {'addresses': [
                {'type': 'InternalIP', 'address': '10.0.0.7'}]}}]})
        if len(args) > 3 and args[3] == 'rollout':
            self.rollouts += 1
            return ''
        if len(args) > 3 and args[3] == 'apply':
            path = Path(args[args.index('-f') + 1])
            docs = [d for d in yaml.safe_load_all(path.read_text()) if d]
            if all(d.get('kind') != 'Model' for d in docs):
                for d in docs:
                    self.gateway_objects[d['kind']] = d
                return ''
        return super().__call__(args)


def make_cluster_gateway_backend(tmp_path):
    from infer_stack.backends.kubeai_gateway import ClusterGateway

    kubectl = ClusterKubectl()
    gateway = ClusterGateway(state_dir=tmp_path / 'gw', namespace='kubeai', run=kubectl,
                             images={'litellm': 'litellm:test'})
    be = KubeaiBackend(state_dir=tmp_path / 'kubeai', run=kubectl, http=FakeHttp(kubectl),
                       gateway=gateway)
    return be, kubectl


def test_config_apply_in_cluster_gateway_image(tmp_path):
    from copy import deepcopy

    be, kubectl = make_cluster_gateway_backend(tmp_path)
    ledger = Ledger(SqliteStore(str(tmp_path / 'ledger.db')))
    ctl = Controller(ledger, be)
    out = ctl.acquire('alice', [_req('tiny')], wait=False)
    previous = deepcopy(kubectl.applied)
    old_key = be.front_door().master_key()
    # Resolve a different image on a new controller, retaining the fake cluster.
    be.gateway.images = {**be.gateway.images, 'litellm': 'litellm:upgrade'}
    later = Controller(ledger, be)
    rec = later.apply_gateway_settings(force=True)
    assert rec is not None and not rec.publication_pending
    assert kubectl.applied == previous
    assert ledger.get_lease(out.lease.id).state == LeaseState.ACTIVE
    template = kubectl.gateway_objects['Deployment']['spec']['template']
    assert template['spec']['containers'][0]['image'] == 'litellm:upgrade'
    assert be.front_door().master_key() == old_key
    assert later.config_status()['effective_image'] == 'litellm:upgrade'


def test_the_in_cluster_gateway_routes_by_cluster_dns(tmp_path):
    be, kubectl = make_cluster_gateway_backend(tmp_path)
    dep = vllm('grp-a', served='tiny')
    dep.served = {'tiny': {'served_model_name': 'tiny', 'protocol': 'chat'}}
    be.converge([dep])
    config = yaml.safe_load(kubectl.gateway_objects['ConfigMap']['data']['config.yaml'])
    (route,) = config['model_list']
    assert route['model_name'] == 'tiny'
    assert route['litellm_params']['api_base'] == \
        'http://kubeai.kubeai.svc.cluster.local/openai/v1'
    assert kubectl.gateway_objects['Service']['spec']['type'] == 'NodePort'
    assert kubectl.rollouts == 1
    assert access_info(be, ['tiny'])['base_url'] == 'http://10.0.0.7:30442/v1'
    assert be.compose_project() is None and be.front_door() is be.gateway


def test_the_key_is_a_secret_never_a_diff_and_rotating_it_rolls_the_pods(tmp_path):
    import stat

    be, kubectl = make_cluster_gateway_backend(tmp_path)
    be.converge([])
    key = be.front_door().master_key()
    assert key not in be.gateway.manifests_file.read_text()
    secret = be.gateway.state_dir / 'gateway-secret.yaml'
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600
    assert kubectl.gateway_objects['Secret']['stringData']['LITELLM_MASTER_KEY'] == key

    def key_hash():
        tmpl = kubectl.gateway_objects['Deployment']['spec']['template']
        return tmpl['metadata']['annotations']['infer-stack/key-hash']

    before = key_hash()
    be.front_door().rotate_master_key()
    be.converge([])
    assert key_hash() != before


def test_doctor_checks_the_in_cluster_gateway_not_a_port_forward(tmp_path):
    be, _ = make_cluster_gateway_backend(tmp_path)
    be.front_door().gateway_accepts = lambda key, wait=0.0: True
    names = [name for name, ok, _ in be.doctor()]
    assert names[-1] == 'in-cluster gateway at http://10.0.0.7:30442/v1'
    assert not any('port-forward' in name for name in names)


def test_the_recovery_profile_says_where_the_gateway_runs(tmp_path):
    """Changing `kubeai_gateway` is adopted like any setting: the snapshot
    decides which gateway renders, host or cluster, and switches it."""
    from infer_stack.backends.kubeai_gateway import ClusterGateway

    cluster_be, _ = make_cluster_gateway_backend(tmp_path / 'c')
    host_be, _ = make_front_door_backend(tmp_path / 'h')
    host_gateway = host_be.gateway
    host_be.gateway_factory = lambda placement: (
        cluster_be.gateway if placement == 'cluster' else host_gateway)
    host_be.use_profile(cluster_be.render_profile())
    assert isinstance(host_be.gateway, ClusterGateway)
    host_be.use_profile({**cluster_be.render_profile(),
                         'gateway': host_gateway.render_profile()})
    assert host_be.gateway is host_gateway


def test_a_render_refusal_is_not_a_capacity_problem(tmp_path):
    """"Free a GPU first" is advice only for a lack of GPUs."""
    from infer_stack.leasing.backend import PlacementError

    ctl, be, kubectl = make_controller(tmp_path)
    with pytest.raises(PlacementError) as ei:
        ctl.acquire('alice', [_req('qwen', profile=None)], wait=False)
    assert ei.value.capacity is False


def test_env_and_test_use_the_kubeai_gateways_key(tmp_path, monkeypatch):
    """They read a hard-coded compose .env, so `test` got 401 on kubeai and
    `env LITELLM_MASTER_KEY` printed nothing."""
    from infer_stack.cli import commands_leasing

    be, _ = make_front_door_backend(tmp_path)
    monkeypatch.setattr(commands_leasing, '_make_backend', lambda config, **kw: be)
    key = be.front_door().master_key()
    env_path, base = commands_leasing._gateway_state(None)
    assert env_path == be.gateway.gateway._env_path
    assert commands_leasing._front_door(None) == (base.rstrip('/'), key)


def test_doctor_checks_the_host_gateways_docker_too(tmp_path):
    """The gateway on this host is a Compose project: without Docker the
    first acquire failed after a clean preflight."""
    be, _ = make_front_door_backend(tmp_path)
    names = [name for name, ok, _ in be.doctor()]
    assert 'gateway: docker daemon reachable' in names
    assert not any('image vllm' in n or 'GPUs visible' in n for n in names)


def test_the_host_gateways_unverified_routes_leave_the_apply_incomplete(tmp_path):
    """KubeAI's apply used to drop its gateway's result: a publication whose
    routes did not verify was cleared as complete (queue item 15)."""
    from infer_stack.leasing.backend import ApplyResult

    be, _ = make_gateway_backend(tmp_path)
    be.converge([vllm('grp-a', served='a')], apply=False)
    be.gateway.apply = lambda: ApplyResult(routes=False, detail='routes not verified')
    outcome = be.apply()
    assert outcome.runtime and not outcome.routes and not outcome.complete


def test_kubeai_served_name_override_uses_model_identity_once():
    # Catalog served_name changes Model identity; KubeAI uses that identity.
    from infer_stack.leasing import Catalog
    catalog = Catalog.from_dict({'models': {'m': {'source': 'hf://org/model'}},
        'endpoints': {'alias': {'model': 'm', 'engine': 'vllm', 'served_name': 'Custom/Name',
                               'runtime': {'resource_profile': 'gpu-single-default'}}}})
    ledger = Ledger(SqliteStore(':memory:'))
    result = ledger.acquire('test', catalog.resolve_requests(['alias']))
    rendered = render_models(result.deployments, namespace='default', default_resource_profile=None)
    (doc,) = rendered.docs
    assert doc['metadata']['name'] == 'custom-name'
    effective = ['--served-model-name=' + doc['metadata']['name'], *doc['spec']['args']]
    assert effective.count('--served-model-name=custom-name') == 1
    assert rendered.request_names['alias'] == 'custom-name'


def test_kubeai_extra_args_preserve_nonidentity_repetitions():
    dep = vllm('grp-a', extra_args=['--dtype=half', '--dtype=bfloat16'])
    rendered = render_models([dep], namespace='default', default_resource_profile=None)
    assert rendered.docs[0]['spec']['args'][-2:] == ['--dtype=half', '--dtype=bfloat16']


def test_explicit_served_name_extra_argument_is_rejected():
    from infer_stack.leasing import Catalog, CatalogError
    with pytest.raises(CatalogError, match='repeats --served-model-name'):
        Catalog.from_dict({'models': {'m': {'source': 'hf://org/model'}},
            'endpoints': {'alias': {'engine': 'vllm', 'model': 'm', 'runtime': {
                'extra_args': ['--served-model-name=incorrect']}}}})


@pytest.mark.parametrize('served,deployment_id,expected', [
    ('short-name', None, 'short-name'),
    ('Qwen/Qwen3-8B', 'grp-0123456789ab', 'qwen-qwen3-8b-01234567'),
    ('x' * 40, None, 'x' * 40),
    ('x' * 31, 'grp-0123456789ab', 'x' * 31 + '-01234567'),
])
def test_model_name_preserves_names_within_kubeai_limit(served, deployment_id, expected):
    from infer_stack.backends.kubeai import model_name_for
    assert model_name_for(served, deployment_id) == expected


@pytest.mark.parametrize('deployment_id', [None, 'grp-0e0b4141abcd'])
def test_long_model_names_are_bounded_stable_and_collision_resistant(deployment_id):
    from infer_stack.backends.kubeai import model_name_for
    prefix = 'very-long-served-model-name-' * 4
    names = [model_name_for(prefix + ending, deployment_id) for ending in ('a', 'b')]
    assert len(set(names)) == 2
    assert all(len(name) <= 40 and not name.endswith('-') for name in names)
    assert names[0] == model_name_for(prefix + 'a', deployment_id)
    if deployment_id:
        assert names[0].endswith('-0e0b4141')
        assert names[0] != model_name_for(prefix + 'a', 'grp-abcdef123456')


def test_e2e_long_dynamic_model_name_matches_render_and_gateway(tmp_path):
    from infer_stack.backends.kubeai import model_name_for
    served = 'HuggingFaceTB/SmolLM2-135M-Instruct'
    be, _ = make_front_door_backend(tmp_path, dynamic_routing=True)
    deps = [vllm(gid, hf=served, served=served) for gid in
            ('grp-0e0b4141abcd', 'grp-abcdef123456')]
    for dep in deps:
        dep.served = {served: {'served_model_name': served, 'protocol': 'chat'}}
    be.converge(deps, apply=False)
    docs = list(yaml.safe_load_all(be.models_file.read_text()))
    expected = {model_name_for(served, dep.id) for dep in deps}
    assert len(expected) == 2
    assert all(len(name) <= 40 for name in expected)
    assert {m['metadata']['name'] for m in docs} == expected
    routes = json.loads((be.gateway.state_dir / 'litellm_routes.json').read_text())
    assert {r['litellm_params']['model'] for r in routes} == {'openai/' + n for n in expected}


def test_config_apply_in_cluster_gateway_transport(tmp_path):
    from copy import deepcopy
    from infer_stack.leasing.gateway import ANTHROPIC_CHAT_ENV

    be, kubectl = make_cluster_gateway_backend(tmp_path)
    ledger = Ledger(SqliteStore(str(tmp_path / 'ledger.db')))
    ctl = Controller(ledger, be)
    out = ctl.acquire('alice', [_req('tiny')], wait=False)
    old_models = deepcopy(kubectl.applied)
    old_key = be.front_door().master_key()
    old_image = be.gateway.images['litellm']
    for transport in ('chat-completions', 'auto'):
        be.gateway.anthropic_transport = transport
        later = Controller(ledger, be)
        rec = later.apply_gateway_settings(force=True)
        assert rec is not None and not rec.publication_pending
        assert kubectl.applied == old_models
        assert ledger.get_lease(out.lease.id).state == LeaseState.ACTIVE
        container = kubectl.gateway_objects['Deployment']['spec']['template']['spec']['containers'][0]
        assert container['image'] == old_image
        env = {item['name']: item['value'] for item in container.get('env', [])}
        assert env.get(ANTHROPIC_CHAT_ENV) == ('true' if transport != 'auto' else None)
        assert be.front_door().master_key() == old_key
        assert later.config_status()['effective_anthropic_transport'] == transport
        assert later.apply_gateway_settings() is None
