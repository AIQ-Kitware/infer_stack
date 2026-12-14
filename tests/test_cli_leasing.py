"""Tests for the leasing CLI verbs (dry-run / NullBackend)."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from infer_stack.cli.commands_leasing import (
    AcquireCLI,
    LeasesCLI,
    ReleaseCLI,
    RenewCLI,
    RunCLI,
    _default_owner,
)

CATALOG = {
    'models': {
        'qc': {'source': 'hf://Qwen/Qwen2.5-Coder-32B-Instruct'},
        'rr': {'source': 'hf://BAAI/bge-reranker-base'},
    },
    'endpoints': {
        'qwen-coder': {
            'engine': 'vllm',
            'model': 'qc',
            'runtime': {'max_model_len': 32768},
            'reclaim': {'policy': 'keep-warm'},  # explicit resident deployment
        },
        'reranker': {'engine': 'vllm', 'model': 'rr'},
    },
    'bundles': {'both': ['qwen-coder', 'reranker']},
}


@pytest.fixture
def env(tmp_path):
    cat = tmp_path / 'catalog.yaml'
    cat.write_text(yaml.safe_dump(CATALOG))
    return SimpleNamespace(
        cat=str(cat), db=str(tmp_path / 'ledger.db'), tmp=tmp_path
    )


def _base(env):
    return ['--ledger', env.db, '--catalog', env.cat]


def _leases_json(env, capsys):
    capsys.readouterr()
    LeasesCLI.main(argv=['--ledger', env.db, '--json'])
    return json.loads(capsys.readouterr().out)


def test_load_catalog_without_flag_uses_default_path(tmp_path, monkeypatch):
    """Regression: release/gc/evict have no --catalog flag, so converging their
    compose backend must fall back to the DEFAULT-path catalog via getattr —
    `config.catalog` raised AttributeError and crashed `gc --backend compose`."""
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.cli.commands_leasing import GcCLI, _load_catalog
    from infer_stack.leasing.catalog import Catalog

    cfg = GcCLI.cli(argv=['--backend', 'compose'], strict=False)
    assert not hasattr(cfg, 'catalog') or cfg.catalog is None

    # Default-path catalog present -> loaded (proves no AttributeError + fallback).
    (tmp_path / 'catalog.yaml').write_text(yaml.safe_dump(CATALOG))
    monkeypatch.setattr(cl, 'config_root', lambda: tmp_path)
    assert isinstance(_load_catalog(cfg), Catalog)

    # No default-path catalog -> SystemExit (caught by _make_backend), NOT AttributeError.
    monkeypatch.setattr(cl, 'config_root', lambda: tmp_path / 'nope')
    with pytest.raises(SystemExit):
        _load_catalog(cfg)


def test_release_gc_evict_accept_catalog_flag(tmp_path):
    """release/gc/evict take --catalog so pipelines can pass the superset
    explicitly (keeps the no-blip gateway without relying on the default path)."""
    from infer_stack.cli.commands_leasing import (
        EvictCLI, GcCLI, ReleaseCLI, _load_catalog,
    )
    from infer_stack.leasing.catalog import Catalog

    cat_path = tmp_path / 'catalog.yaml'
    cat_path.write_text(yaml.safe_dump(CATALOG))
    for cls in (GcCLI, ReleaseCLI, EvictCLI):
        cfg = cls.cli(
            argv=['--backend', 'compose', '--catalog', str(cat_path)],
            strict=False,
        )
        assert isinstance(_load_catalog(cfg), Catalog), cls.__name__


def test_acquire_writes_env_file(env):
    envf = env.tmp / 'is.env'
    rc = AcquireCLI.main(
        argv=['qwen-coder', *_base(env), '--env-file', str(envf),
              '--base-url', 'http://x:1/v1']
    )
    assert rc == 0
    text = envf.read_text()
    assert 'INFER_STACK_LEASE_ID=lease-' in text
    assert 'OPENAI_BASE_URL=http://x:1/v1' in text
    assert 'INFER_STACK_ENDPOINT_QWEN_CODER=qwen-coder' in text
    assert 'INFER_STACK_API_KEY_ENV=LITELLM_MASTER_KEY' in text


def test_acquire_timeout_releases_lease(env, capsys, monkeypatch):
    """A readiness timeout must not leave a phantom ACTIVE lease pinning a GPU:
    the controller releases it and ``acquire`` exits non-zero (--timeout 0 makes
    the never-ready wait fail on the first poll)."""
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.leasing import MemoryBackend

    monkeypatch.setattr(
        cl, '_make_backend',
        lambda config, *, interactive=False: MemoryBackend(ready=False),
    )
    rc = AcquireCLI.main(argv=['qwen-coder', *_base(env), '--timeout', '0'])
    assert rc == 2
    assert 'released' in capsys.readouterr().out
    data = _leases_json(env, capsys)
    assert data['leases'][0]['state'] == 'released'


def test_acquire_timeout_skips_env_file(env, capsys, monkeypatch):
    """A released-on-timeout lease has no standing endpoint, so --env-file is not
    written (pointing a sourceable file at a torn-down lease would be a trap)."""
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.leasing import MemoryBackend

    monkeypatch.setattr(
        cl, '_make_backend',
        lambda config, *, interactive=False: MemoryBackend(ready=False),
    )
    envf = env.tmp / 'is.env'
    rc = AcquireCLI.main(
        argv=['qwen-coder', *_base(env), '--timeout', '0',
              '--env-file', str(envf)]
    )
    assert rc == 2
    assert not envf.exists()


def test_acquire_coalesces_demand(env, capsys):
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--owner', 'alice'])
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--owner', 'bob'])
    data = _leases_json(env, capsys)
    assert len(data['leases']) == 2
    assert len(data['deployments']) == 1
    assert data['deployments'][0]['demand'] == 2


def test_dedicated_makes_separate_deployment(env, capsys):
    AcquireCLI.main(argv=['qwen-coder', *_base(env)])
    AcquireCLI.main(argv=['qwen-coder', '--dedicated', *_base(env)])
    data = _leases_json(env, capsys)
    assert len(data['deployments']) == 2


def test_bundle_acquire_expands(env, capsys):
    capsys.readouterr()
    AcquireCLI.main(argv=['both', *_base(env), '--json'])
    data = json.loads(capsys.readouterr().out)
    assert set(data['descriptor']['endpoints']) == {'qwen-coder', 'reranker'}


def test_release_via_env_file(env, capsys):
    envf = env.tmp / 'is.env'
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--env-file', str(envf)])
    rc = ReleaseCLI.main(argv=['--ledger', env.db, '--env-file', str(envf)])
    assert rc == 0
    data = _leases_json(env, capsys)
    assert data['leases'][0]['state'] == 'released'
    # qwen-coder explicitly opts into keep-warm, so the deployment stays idle.
    assert data['deployments'][0]['state'] == 'idle'
    assert data['deployments'][0]['demand'] == 0


def test_release_all_releases_every_active_lease(env, capsys):
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--owner', 'a'])
    AcquireCLI.main(argv=['reranker', *_base(env), '--owner', 'b'])
    rc = ReleaseCLI.main(argv=['--ledger', env.db, '--all'])
    assert rc == 0
    data = _leases_json(env, capsys)
    assert data['leases']                                  # leases still listed
    assert all(le['state'] == 'released' for le in data['leases'])


def test_release_all_with_no_leases_is_friendly(env, capsys):
    rc = ReleaseCLI.main(argv=['--ledger', env.db, '--all'])
    assert rc == 0
    assert 'no active leases' in capsys.readouterr().out


def test_evict_idle_deployment_by_endpoint(env, capsys):
    from infer_stack.cli.commands_leasing import EvictCLI

    # keep-warm: releasing leaves the deployment resident (idle), not stopped.
    AcquireCLI.main(argv=['qwen-coder', *_base(env)])
    ReleaseCLI.main(argv=['--ledger', env.db, '--all'])
    assert _leases_json(env, capsys)['deployments'][0]['state'] == 'idle'

    # evict by the served endpoint alias -> the deployment is stopped (GPU freed).
    rc = EvictCLI.main(argv=['qwen-coder', '--ledger', env.db])
    assert rc == 0
    assert _leases_json(env, capsys)['deployments'][0]['state'] == 'stopped'


def test_evict_requires_target_or_all(env):
    from infer_stack.cli.commands_leasing import EvictCLI

    with pytest.raises(SystemExit):
        EvictCLI.main(argv=['--ledger', env.db])      # neither name nor --all


def test_release_evict_tears_down_immediately(env, capsys):
    # --evict overrides keep-warm: the released deployment is stopped, not idle.
    AcquireCLI.main(argv=['qwen-coder', *_base(env)])
    rc = ReleaseCLI.main(argv=['--ledger', env.db, '--all', '--evict'])
    assert rc == 0
    assert _leases_json(env, capsys)['deployments'][0]['state'] == 'stopped'


def test_gc_forget_drops_only_finished_rows(env, capsys):
    """`gc --forget` is the TUI's Clean up: history goes, live rows stay."""
    from infer_stack.cli.commands_leasing import GcCLI

    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--owner', 'a'])
    ReleaseCLI.main(argv=['--ledger', env.db, '--all', '--evict'])
    AcquireCLI.main(argv=['reranker', *_base(env), '--owner', 'b'])
    capsys.readouterr()
    assert GcCLI.main(argv=['--ledger', env.db, '--forget', '--json']) == 0
    assert json.loads(capsys.readouterr().out) == {'leases': 1, 'deployments': 1}
    data = _leases_json(env, capsys)
    assert [le['owner'] for le in data['leases']] == ['b']
    assert [g['state'] for g in data['deployments']] != ['stopped']
    assert len(data['deployments']) == 1


def test_acquire_without_ttl_is_standing_lease(env, capsys):
    # No --ttl -> an infinite (standing-service) lease owned by the caller.
    AcquireCLI.main(argv=['qwen-coder', *_base(env)])
    data = _leases_json(env, capsys)
    assert data['leases'][0]['owner'] == _default_owner()
    assert data['leases'][0]['expires_at'] is None


def test_wait_after_parallel_no_wait_acquire(env, capsys):
    from infer_stack.cli.commands_leasing import WaitCLI

    # fan out: kick both off without blocking, then wait for both
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--no-wait'])
    AcquireCLI.main(argv=['reranker', *_base(env), '--no-wait'])
    capsys.readouterr()
    rc = WaitCLI.main(argv=['qwen-coder', 'reranker', '--ledger', env.db])
    assert rc == 0                                    # null backend: ready now
    assert 'ready' in capsys.readouterr().out


def test_wait_unknown_endpoint_errors(env):
    from infer_stack.cli.commands_leasing import WaitCLI

    with pytest.raises(SystemExit):
        WaitCLI.main(argv=['ghost', '--ledger', env.db])   # nothing serving it


def test_acquire_no_apply_stages_without_applying(env, capsys):
    capsys.readouterr()
    rc = AcquireCLI.main(argv=['qwen-coder', *_base(env), '--no-apply', '--json'])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data['applied'] is False                   # staged, not brought up
    assert data['lease_id'].startswith('lease-')
    # the lease is recorded (staged intent), so it shows up in `leases`...
    ls = _leases_json(env, capsys)
    assert ls['leases'][0]['state'] == 'active'
    # ...and can be discarded
    ReleaseCLI.main(argv=['--ledger', env.db, '--all'])
    assert _leases_json(env, capsys)['leases'][0]['state'] == 'released'


def test_release_evict_apply_accept_yes_flag(env, capsys):
    # release/evict/apply now gate the compose diff on a TTY; --yes skips it.
    # (null backend never prompts, so this is the plumbing + batched-release path.)
    from infer_stack.cli.commands_leasing import ApplyCLI, EvictCLI

    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--owner', 'a'])
    AcquireCLI.main(argv=['reranker', *_base(env), '--owner', 'b'])
    assert ReleaseCLI.main(argv=['--ledger', env.db, '--all', '--yes']) == 0
    assert all(le['state'] == 'released'
               for le in _leases_json(env, capsys)['leases'])
    assert EvictCLI.main(argv=['--ledger', env.db, '--all', '--yes']) == 0
    assert ApplyCLI.main(argv=['--ledger', env.db, '--yes']) == 0


def test_reverse_proxy_resolution_flag_bool_block(monkeypatch):
    import infer_stack.cli.commands_leasing as mod
    import infer_stack.paths as paths

    def resolve(argv, setting=None):
        monkeypatch.setattr(
            paths, 'get_setting',
            lambda k: setting if k == 'reverse_proxy' else None,
        )
        cfg = AcquireCLI.cli(argv=argv, strict=False)
        return mod._resolve_reverse_proxy(cfg)

    base = ['qwen-coder']
    assert resolve(base) == (False, 80, None)                  # default off
    assert resolve([*base, '--reverse-proxy']) == (True, 80, None)   # flag
    assert resolve(base, setting=True) == (True, 80, None)     # bool setting
    # a block carries port + BYO config; flag still overrides enabled
    block = {'enabled': True, 'port': 8080, 'config_path': '/etc/n.conf'}
    assert resolve(base, setting=block) == (True, 8080, '/etc/n.conf')
    assert resolve([*base, '--no-reverse-proxy'], setting=block) == (
        False, 8080, '/etc/n.conf')


def test_render_and_apply_are_lease_free(env, capsys):
    from infer_stack.cli.commands_leasing import ApplyCLI, RenderCLI

    # declare intent without applying, then the lease-free verbs operate on it
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--no-apply'])
    before = len(_leases_json(env, capsys)['leases'])
    assert RenderCLI.main(argv=['--ledger', env.db]) == 0   # render: no `up`
    assert ApplyCLI.main(argv=['--ledger', env.db]) == 0    # apply: brings up
    after = _leases_json(env, capsys)
    # neither render nor apply minted a lease — still exactly one
    assert len(after['leases']) == before == 1


def test_leases_reports_running_and_gpus(env, capsys):
    # NullBackend serves nothing, so a leased deployment is desired-live but not
    # actually running and has no GPU assignment — the view must say so.
    AcquireCLI.main(argv=['qwen-coder', *_base(env)])
    data = _leases_json(env, capsys)
    g = data['deployments'][0]
    assert g['state'] == 'live'        # desired (ledger)
    assert g['running'] is False       # actual (backend.observe)
    assert g['gpus'] is None           # no placement on the dry-run backend


def test_leases_gpu_and_running_labels():
    from infer_stack.cli.commands_leasing import _gpu_label, _running_label

    observed = {'g1'}
    assignments = {'g1': [0, 1], 'g2': [2], 'g3': []}
    assert _running_label('g1', observed) == 'running'
    assert _running_label('g2', observed) == '—'
    assert _gpu_label('g1', observed, assignments) == '0,1'   # on these GPUs
    assert _gpu_label('g2', observed, assignments) == '→2'    # slated, not up
    assert _gpu_label('g3', observed, assignments) == '→cpu'  # cpu, slated
    assert _gpu_label('gX', observed, assignments) == '-'     # unknown


def test_lease_status_preserves_creation_on_renewal(monkeypatch, capsys):
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.leasing import Catalog, Controller, Ledger, NullBackend, SqliteStore

    created_at = now = 1767225600.0
    ledger = Ledger(SqliteStore(':memory:'), clock=lambda: now)
    controller = Controller(ledger, NullBackend())
    endpoints = Catalog.from_dict(CATALOG).resolve_names(['qwen-coder'])
    older = controller.acquire('alice', endpoints).lease
    now += 3600
    newer = controller.acquire('bob', endpoints).lease
    now += 3600
    ledger.renew(older.id, ttl_seconds=None)
    monkeypatch.setattr(cl, '_open_controller', lambda config: controller)

    LeasesCLI.main(argv=['--json'])
    rows = json.loads(capsys.readouterr().out)['leases']
    assert [row['id'] for row in rows] == [older.id, newer.id]
    assert rows[0]['created_at'] == created_at
    assert rows[0]['heartbeat_at'] == now

    LeasesCLI.main(argv=[])
    assert 'ttl=inf  created=2026-01-01T00:00:00Z' in capsys.readouterr().out


def test_renew_extends(env):
    envf = env.tmp / 'is.env'
    AcquireCLI.main(
        argv=['qwen-coder', *_base(env), '--ttl', '1h', '--env-file', str(envf)]
    )
    rc = RenewCLI.main(
        argv=['--ledger', env.db, '--env-file', str(envf), '--ttl', '3h']
    )
    assert rc == 0


def test_run_propagates_env_and_exit(env):
    out = env.tmp / 'out.txt'
    code = (
        'import os, pathlib; '
        f'pathlib.Path({str(out)!r}).write_text('
        "os.environ.get('OPENAI_BASE_URL', ''))"
    )
    rc = RunCLI.main(
        argv=['--endpoint', 'qwen-coder', *_base(env),
              '--base-url', 'http://run:9/v1', '--', sys.executable, '-c', code]
    )
    assert rc == 0
    assert out.read_text() == 'http://run:9/v1'


def test_run_returns_child_exit_code(env):
    rc = RunCLI.main(
        argv=['--endpoint', 'qwen-coder', *_base(env), '--',
              sys.executable, '-c', 'import sys; sys.exit(3)']
    )
    assert rc == 3


@pytest.mark.parametrize('source', ['list', 'sys', 'none'])
def test_run_preserves_literal_child_arguments(env, monkeypatch, source):
    out = env.tmp / 'child-args.json'
    code = 'import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]))'
    child_args = ['8192', '001', '0.6', 'false', 'None', '', '--timeout', '1200', '3,6']
    args = ['--endpoint', 'qwen-coder', *_base(env), '--',
            sys.executable, '-c', code, str(out), *child_args]
    monkeypatch.setattr(sys, 'argv', ['infer-stack run', *args])
    rc = RunCLI.main(argv=args if source == 'list' else True if source == 'sys' else None)
    assert rc == 0
    assert json.loads(out.read_text()) == child_args


@pytest.mark.parametrize('source', ['list', 'sys'])
def test_public_entrypoint_preserves_literal_run_arguments(env, monkeypatch, source):
    from infer_stack.cli import main

    out = env.tmp / 'public-child-args.json'
    code = 'import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]))'
    child_args = ['512', '001', '0.6', 'false', 'None', '', '--timeout', '180']
    args = ['run', '--endpoint', 'qwen-coder', *_base(env), '--',
            sys.executable, '-c', code, str(out), *child_args]
    monkeypatch.setattr(sys, 'argv', ['infer-stack', *args])
    assert main(argv=args if source == 'list' else None) == 0
    assert json.loads(out.read_text()) == child_args


def test_run_releases_on_exit(env, capsys):
    RunCLI.main(
        argv=['--endpoint', 'qwen-coder', *_base(env), '--',
              sys.executable, '-c', 'pass']
    )
    data = _leases_json(env, capsys)
    assert data['leases'][0]['state'] == 'released'


def test_unimplemented_backend_errors(env):
    from infer_stack.cli.commands_leasing import _make_backend
    from types import SimpleNamespace
    with pytest.raises(SystemExit, match='not implemented'):
        _make_backend(SimpleNamespace(backend='nomad'))


def test_kubeai_backend_constructs(env, monkeypatch, tmp_path):
    """--backend kubeai builds a KubeaiBackend wired from settings."""
    from types import SimpleNamespace

    from infer_stack.backends.kubeai import KubeaiBackend
    from infer_stack.cli import commands_leasing as cl

    settings = {
        'kubeai_namespace': 'serving',
        'kubeai_base_url': 'http://10.0.0.5:8000/openai/v1',
        'kubeai_resource_profile': 'rtx-4090',
    }
    monkeypatch.setattr(cl, 'data_root', lambda: tmp_path)
    monkeypatch.setattr(
        'infer_stack.paths.get_setting', lambda key: settings.get(key)
    )
    be = cl._make_backend(SimpleNamespace(backend='kubeai', yes=True))
    assert isinstance(be, KubeaiBackend)
    assert be.namespace == 'serving'
    assert be.base_url == 'http://10.0.0.5:8000/openai/v1'
    assert be.default_resource_profile == 'rtx-4090'
    assert be.state_dir == tmp_path / 'leasing' / 'kubeai'


@pytest.mark.parametrize('backend,placement', [
    ('compose', None), ('kubeai', 'host'), ('kubeai', 'cluster'),
])
def test_litellm_image_setting(backend, placement, capsys):
    """All managed front doors consume the same optional durable setting."""
    from infer_stack.cli.commands_leasing import _make_backend
    from infer_stack.cli.commands_meta import ConfigGetCLI, ConfigSetCLI
    from infer_stack.config import PINNED_IMAGES

    cfg = SimpleNamespace(backend=backend, yes=True)
    if placement:
        assert ConfigSetCLI.main(argv=['kubeai_gateway', placement]) == 0

    def gateway():
        be = _make_backend(cfg)
        return be if backend == 'compose' else be.gateway

    assert gateway().images == PINNED_IMAGES
    image = 'ghcr.io/berriai/litellm:v1.108.26'
    capsys.readouterr()
    assert ConfigSetCLI.main(argv=['litellm_image', image]) == 0
    assert 'warning:' not in capsys.readouterr().out
    assert ConfigGetCLI.main(argv=['litellm_image']) == 0
    assert capsys.readouterr().out.strip() == image
    front = gateway()
    assert front.images == {**PINNED_IMAGES, 'litellm': image}
    profile = front.render_profile()
    assert (profile['image'] if placement == 'cluster'
            else profile['images']['litellm']) == image
    assert ConfigSetCLI.main(argv=['litellm_image', 'null']) == 0
    assert gateway().images == PINNED_IMAGES


@pytest.mark.parametrize('backend,placement', [
    ('compose', None), ('kubeai', 'host'), ('kubeai', 'cluster'),
])
def test_litellm_anthropic_transport_setting(backend, placement, capsys):
    from infer_stack.cli.commands_leasing import _make_backend
    from infer_stack.cli.commands_meta import ConfigSetCLI

    cfg = SimpleNamespace(backend=backend, yes=True)
    if placement:
        assert ConfigSetCLI.main(argv=['kubeai_gateway', placement]) == 0

    def gateway():
        be = _make_backend(cfg)
        return be if backend == 'compose' else be.gateway

    assert gateway().anthropic_transport == 'chat-completions'
    assert ConfigSetCLI.main(argv=['litellm_anthropic_transport', 'auto']) == 0
    assert gateway().anthropic_transport == 'auto'
    assert 'litellm_anthropic_transport' not in gateway().render_profile()
    with pytest.raises(SystemExit, match='litellm_anthropic_transport'):
        ConfigSetCLI.main(argv=['litellm_anthropic_transport', 'false'])
    assert gateway().anthropic_transport == 'auto'
    assert ConfigSetCLI.main(argv=['litellm_anthropic_transport', 'null']) == 0
    assert gateway().anthropic_transport == 'chat-completions'
    assert gateway().render_profile()['litellm_anthropic_transport'] == 'chat-completions'


def test_config_status_and_apply_cli(env, monkeypatch, capsys):
    """Exercise the public dispatch, refusal, diff approval and JSON result."""
    from infer_stack.cli import main, commands_leasing as cl
    from test_leasing_profile import controller, cat
    from test_leasing_compose import FakeDocker, IMAGES
    from infer_stack.leasing import Catalog

    catalog = Catalog.from_dict(cat('alpha'))
    docker = FakeDocker()
    ledger, old = controller(env.tmp, catalog=catalog, docker=docker, ui=False)
    old.acquire('owner', catalog.resolve_names(['alpha']), wait=False)
    _, new = controller(env.tmp, catalog=catalog, docker=docker, ui=False,
                        images={**IMAGES, 'litellm': 'litellm:upgrade'})
    monkeypatch.setattr(cl, '_open_controller', lambda *a, **kw: new)
    monkeypatch.setattr(new.backend.gateway, 'gateway_accepts', lambda *a, **kw: True)
    assert main(argv=['config', 'status', '--json']) == 0
    status = json.loads(capsys.readouterr().out)
    assert status['configured_image'] == 'litellm:upgrade'
    assert status['effective_image'] == IMAGES['litellm']
    with pytest.raises(SystemExit, match='--force'):
        main(argv=['config', 'apply', '--yes'])
    capsys.readouterr()
    assert main(argv=['config', 'apply', '--force', '--yes', '--json']) == 0
    status = json.loads(capsys.readouterr().out)
    assert status['changed'] and status['ready']
    assert status['effective_image'] == 'litellm:upgrade'
    assert not status['publication_pending'] and status['active_leases'] == 1
    assert ledger.profile()['images']['litellm'] == 'litellm:upgrade'


def test_litellm_image_rejects_non_string_setting(capsys):
    from infer_stack.cli.commands_leasing import _make_backend
    from infer_stack.cli.commands_meta import ConfigSetCLI

    ConfigSetCLI.main(argv=['litellm_image', 'true'])
    with pytest.raises(SystemExit, match='litellm_image.*image reference or null'):
        _make_backend(SimpleNamespace(backend='compose', yes=True))


def test_unknown_endpoint_errors(env):
    with pytest.raises(SystemExit):
        AcquireCLI.main(argv=['ghost', *_base(env)])


def test_missing_catalog_errors(env):
    with pytest.raises(SystemExit):
        AcquireCLI.main(
            argv=['qwen-coder', '--ledger', env.db, '--catalog',
                  str(env.tmp / 'nope.yaml')]
        )


def test_env_set_read_list_roundtrip(tmp_path, monkeypatch):
    """`env` does it all: set KEY=VALUE, read KEY, --export, path."""
    import contextlib
    import io

    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI

    # `env KEY=VALUE` works before any serve (creates the .env), merges keys
    EnvCLI.main(argv=['HF_TOKEN=hf_demo'])
    EnvCLI.main(argv=['OTHER=x'])
    env_file = tmp_path / 'leasing' / 'compose' / '.env'
    text = env_file.read_text()
    assert 'HF_TOKEN=hf_demo' in text and 'OTHER=x' in text   # both preserved

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        EnvCLI.main(argv=['HF_TOKEN'])               # `env KEY` prints the value
    assert buf.getvalue().strip() == 'hf_demo'

    # `--export` dumps every entry as shell-sourceable export lines
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        EnvCLI.main(argv=['--export'])
    out = buf.getvalue()
    assert 'export HF_TOKEN=hf_demo' in out and 'export OTHER=x' in out


def test_env_refuses_runtime_secret_change_while_a_lease_is_active(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI
    from infer_stack.leasing import Ledger, SqliteStore, default_ledger_path
    from infer_stack.leasing.models import reservation_request

    ledger = Ledger(SqliteStore(str(default_ledger_path())))
    ledger.acquire('owner', [reservation_request(1)])

    with pytest.raises(SystemExit, match='affects running services'):
        EnvCLI.main(argv=['HF_TOKEN=new'])
    # Client-only values do not alter a service fingerprint and remain writable.
    assert EnvCLI.main(argv=['OPENAI_BASE_URL=https://gw.example/v1']) == 0


def test_env_prints_path_first(tmp_path, monkeypatch):
    import contextlib
    import io

    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI

    # `env` with no args prints the .env path even before it exists.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        EnvCLI.main(argv=[])
    assert buf.getvalue().strip() == str(
        tmp_path / 'leasing' / 'compose' / '.env'
    )


def test_env_read_missing_is_friendly(tmp_path, monkeypatch):
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI

    with pytest.raises(SystemExit):
        EnvCLI.main(argv=['NOPE'])                    # no .env yet


def test_env_answers_the_front_door_without_a_file(tmp_path, monkeypatch):
    """The URL needs no secret to exist, so it answers before any acquire.

    This is what lets a script be copy-pasteable: the base url and the key come
    from the same verb, so neither gets hardcoded next to the other.
    """
    import contextlib
    import io

    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI

    for key, expected in [('OPENAI_BASE_URL', 'http://127.0.0.1:14042/v1'),
                          ('LITELLM_PORT', '14042')]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            EnvCLI.main(argv=[key])
        assert buf.getvalue().strip() == expected

    # --export still works with no file: the secrets are simply absent.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        EnvCLI.main(argv=['--export'])
    assert 'export OPENAI_BASE_URL=http://127.0.0.1:14042/v1' in buf.getvalue()


def test_env_stored_base_url_wins_and_the_port_follows_it(tmp_path, monkeypatch):
    """Writing the key pins it -- and the reported port tracks the written URL.

    A derived port beside an overridden URL is the mismatch this command exists
    to prevent, so it is read back off the effective URL, not re-derived.
    """
    import contextlib
    import io

    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI

    EnvCLI.main(argv=['OPENAI_BASE_URL=https://gw.internal:8443/v1'])

    def read(key):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            EnvCLI.main(argv=[key])
        return buf.getvalue().strip()

    assert read('OPENAI_BASE_URL') == 'https://gw.internal:8443/v1'
    assert read('LITELLM_PORT') == '8443'

    # A front door that names no port reports none rather than inventing one.
    EnvCLI.main(argv=['OPENAI_BASE_URL=https://gw.internal/v1'])
    with pytest.raises(SystemExit):
        EnvCLI.main(argv=['LITELLM_PORT'])


def test_skip_display_gpus_default_off_flag_and_setting(env, monkeypatch):
    """Display GPUs are used by default; --skip-display-gpus / the setting opt in."""
    import infer_stack.cli.commands_leasing as mod
    import infer_stack.hardware as hw
    import infer_stack.paths as paths

    seen = {}

    class FakeCompose:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(mod, 'ComposeBackend', FakeCompose)
    # _make_backend / _resolve_skip_display import these lazily from their home
    # modules, so patch them there.
    monkeypatch.setattr(hw, 'detect_inventory', lambda: {})

    def skip_display_for(argv, setting=None):
        seen.clear()
        monkeypatch.setattr(
            paths, 'get_setting',
            lambda k: setting if k == 'skip_display_gpus' else None,
        )
        cfg = AcquireCLI.cli(argv=argv, strict=False)
        mod._make_backend(cfg)
        return seen['skip_display']

    base = ['qwen-coder', '--backend', 'compose']
    assert skip_display_for(base) is False                       # default: use all
    assert skip_display_for([*base, '--skip-display-gpus']) is True   # flag opts in
    assert skip_display_for(base, setting='true') is True        # setting opts in
    # explicit flag wins over the setting
    assert skip_display_for([*base, '--no-skip-display-gpus'], setting='true') is False


def test_ui_flag_and_setting_resolution(env, monkeypatch):
    """Open WebUI: default on, --no-ui off, and `config set ui` honored."""
    import infer_stack.cli.commands_leasing as mod
    import infer_stack.hardware as hw

    seen = {}

    class FakeCompose:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(mod, 'ComposeBackend', FakeCompose)
    monkeypatch.setattr(hw, 'detect_inventory', lambda: {})

    def ui_for(argv, setting=None):
        # _make_backend / _resolve_ui both do `from ..paths import get_setting`.
        monkeypatch.setattr(
            'infer_stack.paths.get_setting',
            lambda k: {'backend': 'compose', 'ui': setting}.get(k),
        )
        seen.clear()
        mod._make_backend(mod.AcquireCLI.cli(argv=argv, strict=False))
        return seen['ui']

    assert ui_for(['e', '--backend', 'compose']) is True          # default on
    assert ui_for(['e', '--backend', 'compose', '--no-ui']) is False
    assert ui_for(['e', '--backend', 'compose'], setting=False) is False  # setting
    # explicit flag overrides the setting
    assert ui_for(['e', '--backend', 'compose', '--ui'], setting=False) is True


def test_test_command_smokes_endpoint(tmp_path, monkeypatch, capsys):
    """`infer-stack test <alias>` posts a chat completion and prints the reply."""
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    import requests

    from infer_stack.cli.commands_leasing import EnvCLI, TestCLI

    EnvCLI.main(argv=['LITELLM_MASTER_KEY=sk-test'])
    capsys.readouterr()

    captured = {}

    class Resp:
        status_code = 200
        text = '{}'

        def json(self):
            return {'choices': [{'message': {'content': 'ready'}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        assert headers is not None and json is not None
        captured['url'] = url
        captured['auth'] = headers.get('Authorization')
        captured['model'] = json['model']
        return Resp()

    monkeypatch.setattr(requests, 'post', fake_post)
    rc = TestCLI.main(argv=['chat'])
    out = capsys.readouterr().out
    assert rc == 0
    assert captured['url'] == 'http://127.0.0.1:14042/v1/chat/completions'
    assert captured['auth'] == 'Bearer sk-test'   # managed key applied
    assert captured['model'] == 'chat'            # asks for the alias
    assert 'ready' in out


def test_test_command_reports_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    import requests

    from infer_stack.cli.commands_leasing import TestCLI

    def boom(*a, **k):
        raise requests.exceptions.ConnectionError('refused')

    monkeypatch.setattr(requests, 'post', boom)
    rc = TestCLI.main(argv=['chat'])
    out = capsys.readouterr().out
    assert rc == 1
    assert 'FAILED' in out and 'chat' in out


def _completions_catalog(path, *, protocol='completions'):
    """A catalog whose single endpoint declares its API surface."""
    path.write_text(yaml.safe_dump({
        'models': {'base': {'source': 'hf://org/base'}},
        'endpoints': {
            'chat': {'engine': 'vllm', 'model': 'base', 'protocol': protocol},
        },
    }))
    return path


def _capture_post(monkeypatch, reply_text='ready'):
    """Stand in for requests.post and record what `test` sent."""
    import requests

    captured = {}

    class Resp:
        status_code = 200
        text = '{}'

        def json(self):
            return {'choices': [{'text': reply_text,
                                 'message': {'content': reply_text}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured['url'] = url
        captured['payload'] = json
        return Resp()

    monkeypatch.setattr(requests, 'post', fake_post)
    return captured


def test_test_command_honors_the_catalog_env_var(tmp_path, monkeypatch, capsys):
    """`test` must read the same catalog leasing does.

    Protocol lookup reimplemented catalog resolution and left out
    INFER_STACK_CATALOG, so a run that leased from the environment-selected
    catalog would probe the default one, miss the endpoint, fall back to chat,
    and report a healthy completions-only endpoint as FAILED.
    """
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    cat = _completions_catalog(tmp_path / 'env-catalog.yaml')
    monkeypatch.setenv('INFER_STACK_CATALOG', str(cat))

    from infer_stack.cli.commands_leasing import TestCLI

    captured = _capture_post(monkeypatch)
    rc = TestCLI.main(argv=['chat'])          # no --catalog, no --protocol
    out = capsys.readouterr().out

    assert rc == 0
    assert captured['url'].endswith('/v1/completions')
    assert 'prompt' in captured['payload']
    assert 'messages' not in captured['payload']
    # The completions surface reads choices[0].text, not .message.content.
    assert 'ready' in out


def test_an_explicit_catalog_beats_the_env_var(tmp_path, monkeypatch, capsys):
    """Precedence is --catalog, then the env, then the default."""
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    env_cat = _completions_catalog(tmp_path / 'env.yaml')
    explicit = _completions_catalog(tmp_path / 'explicit.yaml', protocol='chat')
    monkeypatch.setenv('INFER_STACK_CATALOG', str(env_cat))

    from infer_stack.cli.commands_leasing import TestCLI

    captured = _capture_post(monkeypatch)
    rc = TestCLI.main(argv=['chat', '--catalog', str(explicit)])
    capsys.readouterr()

    assert rc == 0
    # The explicit file says chat, so chat is what gets probed.
    assert captured['url'].endswith('/v1/chat/completions')
    assert 'messages' in captured['payload']


def test_test_command_falls_back_to_chat_when_the_catalog_is_unusable(
        tmp_path, monkeypatch, capsys):
    """A diagnostic must not fail on catalog lookup."""
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('INFER_STACK_CATALOG', str(tmp_path / 'absent.yaml'))

    from infer_stack.cli.commands_leasing import TestCLI

    captured = _capture_post(monkeypatch)
    rc = TestCLI.main(argv=['chat'])
    capsys.readouterr()

    assert rc == 0
    assert captured['url'].endswith('/v1/chat/completions')


def test_release_unknown_lease_fails(env):
    """Regression: `release <typo>` printed `released 1 lease(s)` and exited 0
    while the real lease kept pinning its GPU."""
    with pytest.raises(SystemExit, match='no such lease'):
        ReleaseCLI.main(argv=['lease-nope', '--ledger', env.db])


def test_renew_released_lease_fails(env):
    """Regression: renew silently resurrected a released lease (state back to
    ACTIVE) without re-realizing anything behind it."""
    envf = env.tmp / 'is.env'
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--env-file', str(envf)])
    ReleaseCLI.main(argv=['--ledger', env.db, '--env-file', str(envf)])
    with pytest.raises(SystemExit, match='no active lease'):
        RenewCLI.main(
            argv=['--ledger', env.db, '--env-file', str(envf), '--ttl', '3h']
        )


def test_evict_json_stdout_is_pure_json(env, capsys):
    """Regression: the `no idle deployment for: ...` diagnostic printed to stdout
    ahead of the JSON document, breaking `json.loads`/jq consumers."""
    from infer_stack.cli.commands_leasing import EvictCLI

    capsys.readouterr()
    rc = EvictCLI.main(argv=['ghost', '--ledger', env.db, '--json'])
    out, err = capsys.readouterr()
    data = json.loads(out)  # must parse: no human text mixed into stdout
    assert data == {'evicted': [], 'torn_down': [], 'missing': ['ghost']}
    assert 'evict: ghost is not a deployment or served endpoint' in err
    assert rc == 0


def test_acquire_json_redacts_api_key(env, capsys, monkeypatch):
    """Regression: `acquire --json` printed the real LiteLLM master key inside
    the descriptor — stdout lands in job logs that get collected and rsynced.
    The env-file (the delivery mechanism) must still carry the real key."""
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.leasing import MemoryBackend

    from infer_stack.leasing.backend import ConnectionInfo

    class KeyedBackend(MemoryBackend):
        def connection_info(self):
            return ConnectionInfo('http://x:1/v1', api_key_env='LITELLM_MASTER_KEY',
                                  api_key='sk-secret123')

    monkeypatch.setattr(
        cl, '_make_backend',
        lambda config, *, interactive=False: KeyedBackend(ready=True),
    )
    envf = env.tmp / 'is.env'
    capsys.readouterr()
    rc = AcquireCLI.main(
        argv=['qwen-coder', *_base(env), '--json', '--env-file', str(envf)]
    )
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert 'sk-secret123' not in out
    assert 'redacted' in data['descriptor']['api_key']
    assert 'sk-secret123' in envf.read_text()


# -- `routes` CLI group (registry inspect / seed / prune) -------------------

_ROUTES_IMAGES = {
    'vllm': 'vllm/vllm-openai:test',
    'ollama': 'ollama/ollama:test',
    'litellm': 'ghcr.io/berriai/litellm:test',
}
_ROUTES_STATE = {'hf_cache': '/cache/hf', 'ollama': '/cache/ollama'}


class _RoutesFakeDocker:
    def __init__(self):
        self.running: list[str] = []

    def __call__(self, args):
        return ''


def _routes_compose_backend(state_dir, catalog=None):
    from infer_stack.hardware import simulate_inventory
    from infer_stack.leasing import ComposeBackend

    return ComposeBackend(
        state_dir=state_dir,
        inventory=simulate_inventory('4x80'),
        run=_RoutesFakeDocker(),
        images=_ROUTES_IMAGES, ports={'ollama': 11434}, state=_ROUTES_STATE,
        catalog=catalog,
    )


def _one_endpoint_catalog(endpoint):
    return {
        'models': {'m': {'source': f'hf://org/{endpoint}'}},
        'endpoints': {endpoint: {'engine': 'vllm', 'model': 'm'}},
    }


def _patch_backend(monkeypatch, state_dir, catalog=None):
    from infer_stack.cli import commands_leasing as cl

    monkeypatch.setattr(
        cl, '_make_backend',
        lambda config, *, interactive=False: _routes_compose_backend(
            state_dir, catalog=catalog
        ),
    )


def test_routes_seed_then_list(tmp_path, monkeypatch, capsys):
    """seed two sibling catalogs (publish them), then list shows both."""
    from infer_stack.cli.commands_leasing import RoutesListCLI, RoutesSeedCLI

    state = tmp_path / 'state'
    state.mkdir()
    db = str(tmp_path / 'ledger.db')
    cat_a = tmp_path / 'a.yaml'
    cat_a.write_text(yaml.safe_dump(_one_endpoint_catalog('alpha')))
    cat_b = tmp_path / 'b.yaml'
    cat_b.write_text(yaml.safe_dump(_one_endpoint_catalog('beta')))
    _patch_backend(monkeypatch, state)

    capsys.readouterr()
    rc = RoutesSeedCLI.main(
        argv=['--ledger', db, str(cat_a), str(cat_b), '--json']
    )
    assert rc == 0

    capsys.readouterr()
    rc = RoutesListCLI.main(argv=['--ledger', db, '--json'])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert sorted(r['name'] for r in out['routes']) == ['alpha', 'beta']
    assert {r['origin'] for r in out['routes']} == {'catalog'}
    # Seeding published the catalogs; the registry stores none of their routes.
    assert sorted(_published(db)) == ['alpha', 'beta']
    assert not (state / 'litellm_registry.json').exists()


def _published(db):
    """The published catalog union's endpoints: ``{alias: spec}``."""
    from infer_stack.leasing import Ledger, SqliteStore

    profile = Ledger(SqliteStore(db)).profile() or {}
    return {name: spec for source in profile.get('catalogs') or []
            for name, spec in (source.get('endpoints') or {}).items()}


def test_routes_seed_requires_compose_backend(tmp_path, capsys):
    """Under the null backend there is no registry to touch -> a clear error."""
    from infer_stack.cli.commands_leasing import RoutesSeedCLI

    cat = tmp_path / 'a.yaml'
    cat.write_text(yaml.safe_dump(_one_endpoint_catalog('alpha')))
    with pytest.raises(SystemExit):
        RoutesSeedCLI.main(
            argv=['--ledger', str(tmp_path / 'l.db'), '--backend', 'null',
                  str(cat)]
        )


def test_routes_prune_drops_stale(tmp_path, monkeypatch, capsys):
    """prune rewrites the registry to invoking-catalog ∪ live and converges: a
    registry carrying alpha+beta, pruned under a catalog that only knows alpha
    (nothing live), drops beta."""
    from infer_stack.cli.commands_leasing import RoutesListCLI, RoutesPruneCLI

    state = tmp_path / 'state'
    state.mkdir()
    db = str(tmp_path / 'ledger.db')
    # Pre-seed a registry with two routes.
    (state / 'litellm_registry.json').write_text(json.dumps(
        {
            'version': 1,
            'entries': {
                'alpha': {'engine': 'vllm', 'served': 'alpha'},
                'beta': {'engine': 'vllm', 'served': 'beta'},
            },
        },
        sort_keys=True, indent=2,
    ) + '\n')
    # Invoking catalog only knows alpha, so beta (not live) is stale.
    _patch_backend(
        monkeypatch, state,
        catalog=__import__(
            'infer_stack.leasing', fromlist=['Catalog']
        ).Catalog.from_dict(_one_endpoint_catalog('alpha')),
    )

    capsys.readouterr()
    rc = RoutesPruneCLI.main(argv=['--ledger', db, '--yes', '--json'])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)   # --json output is only the JSON
    assert out['dropped'] == ['beta']
    assert out['kept'] == ['alpha']

    capsys.readouterr()
    RoutesListCLI.main(argv=['--ledger', db, '--json'])
    listed = json.loads(capsys.readouterr().out)
    assert sorted(r['name'] for r in listed['routes']) == ['alpha']


def test_apply_exits_nonzero_while_publication_stays_pending(env, capsys, monkeypatch):
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.cli.commands_leasing import ApplyCLI
    from infer_stack.leasing import Controller, Ledger, SqliteStore
    from infer_stack.leasing.backend import MemoryBackend

    class RoutesNeverVerify(MemoryBackend):
        def converge(self, desired, *, apply=True, placement=None):
            self.last_unplaced, self.last_errors, self.last_assignments = set(), [], {}

        def apply(self):
            return False

    monkeypatch.setattr(cl, '_open_controller', lambda config, **kw: Controller(
        Ledger(SqliteStore(env.db)), RoutesNeverVerify()))
    capsys.readouterr()
    assert ApplyCLI.main(argv=['--ledger', env.db, '--yes', '--json']) == 3
    out = json.loads(capsys.readouterr().out)
    assert out['publication_pending'] is True and out['applied'] is False
    assert ApplyCLI.main(argv=['--ledger', env.db, '--yes']) == 3


def test_read_only_views_show_ttl_expiry_without_writing_the_ledger(env, capsys, monkeypatch):
    import sqlite3

    from infer_stack.cli.commands_leasing import WaitCLI
    from infer_stack.leasing import Ledger, SqliteStore

    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--ttl', '1s', '--owner', 'a'])
    # Expiry semantics are the thing under test, not the wall clock. Move the
    # already-created lease into the past before opening the watcher; this is
    # deterministic and avoids a 1.2 s sleep in every full-suite run.
    with sqlite3.connect(env.db) as conn:
        conn.execute('UPDATE leases SET expires_at = 0')

    # A watcher connection's data_version changes iff another connection
    # COMMITS a write; WAL checkpoints and schema no-ops do not count.
    watcher = sqlite3.connect(env.db)

    def digest():
        return watcher.execute('PRAGMA data_version').fetchone()[0]

    try:
        before = digest()
        data = _leases_json(env, capsys)
        assert data['leases'][0]['state'] == 'expired'       # shown...
        assert data['deployments'][0]['state'] == 'idle'
        WaitCLI.main(argv=['--ledger', env.db, '--timeout', '0'])
        assert digest() == before                            # ...never written
        with SqliteStore(env.db) as store:
            leases, _ = Ledger(store).status()
        assert leases[0].state == 'active'
    finally:
        watcher.close()


def test_routes_seed_and_prune_publish_through_the_controller(tmp_path, monkeypatch, capsys):
    from infer_stack.cli.commands_leasing import RoutesPruneCLI, RoutesSeedCLI
    from infer_stack.leasing import Controller

    state = tmp_path / 'state'
    state.mkdir()
    db = str(tmp_path / 'ledger.db')
    cat = tmp_path / 'a.yaml'
    cat.write_text(yaml.safe_dump(_one_endpoint_catalog('alpha')))
    _patch_backend(monkeypatch, state)
    calls = []
    real = Controller.publish_change

    def spy(self, change, **kw):
        calls.append(self._flock_depth)
        # The registry must not be written before the controller runs the change.
        before = (state / 'litellm_registry.json').exists()
        result = real(self, change, **kw)
        calls.append(before)
        return result

    monkeypatch.setattr(Controller, 'publish_change', spy)
    assert RoutesSeedCLI.main(argv=['--ledger', db, str(cat), '--json']) == 0
    assert calls == [0, False]
    assert RoutesPruneCLI.main(argv=['--ledger', db, '--yes', '--json']) == 0
    from infer_stack.leasing import Ledger, SqliteStore
    assert Ledger(SqliteStore(db)).publication_pending() is None


def test_env_keeps_stored_routes_readable_when_the_master_key_is_set(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI
    from infer_stack.env_utils import parse_env_file

    EnvCLI.main(argv=['LITELLM_MASTER_KEY=sk-first'])
    EnvCLI.main(argv=['LITELLM_MASTER_KEY=sk-second'])
    env = parse_env_file(tmp_path / 'leasing' / 'compose' / '.env')
    assert env['LITELLM_SALT_KEY'] == 'sk-first'
    with pytest.raises(SystemExit, match='sk-'):
        EnvCLI.main(argv=['LITELLM_MASTER_KEY=plain'])


def test_env_refuses_a_db_password_postgres_already_holds(tmp_path, monkeypatch):
    monkeypatch.setenv('INFER_STACK_DATA_DIR', str(tmp_path))
    from infer_stack.cli.commands_leasing import EnvCLI
    from infer_stack.config import default_state_paths

    EnvCLI.main(argv=['LITELLM_DB_PASSWORD=before-init'])     # pinning your own: fine
    from pathlib import Path

    data = Path(default_state_paths()['postgres_litellm'])
    data.mkdir(parents=True)
    (data / 'PG_VERSION').write_text('17\n')
    with pytest.raises(SystemExit, match='lock the gateway out'):
        EnvCLI.main(argv=['LITELLM_DB_PASSWORD=after-init'])


def test_clean_is_a_dry_run_by_default(env, capsys):
    from infer_stack.cli.commands_leasing import CleanCLI

    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--owner', 'a'])
    capsys.readouterr()
    rc = CleanCLI.main(argv=['--ledger', env.db])
    out = capsys.readouterr().out
    assert rc == 0
    assert 'dry run' in out and 'release' in out and 'tear down' in out
    data = _leases_json(env, capsys)
    assert data['leases'][0]['state'] == 'active'       # nothing changed
    assert data['deployments'][0]['state'] == 'live'


def test_clean_force_releases_leases_and_evicts_keep_warm(env, capsys):
    from infer_stack.cli.commands_leasing import CleanCLI

    # One lease still active, and one keep-warm deployment already idle with no
    # lease at all -- the two states `release --all` alone would leave holding
    # a GPU between them.
    AcquireCLI.main(argv=['reranker', *_base(env), '--owner', 'b'])
    ReleaseCLI.main(argv=['--ledger', env.db, '--all'])
    AcquireCLI.main(argv=['qwen-coder', *_base(env), '--owner', 'a'])
    states = {d['served'][0]: d['state'] for d in _leases_json(env, capsys)['deployments']}
    assert states == {'reranker': 'idle', 'qwen-coder': 'live'}

    rc = CleanCLI.main(argv=['--ledger', env.db, '-f'])
    assert rc == 0
    data = _leases_json(env, capsys)
    assert all(le['state'] == 'released' for le in data['leases'])
    assert all(d['state'] == 'stopped' for d in data['deployments'])



def test_a_released_stop_deployment_is_neither_missing_nor_left_to_clean(env, capsys):
    # UX audit pass 5, the README's first run: after `release --all` tore a
    # `reclaim: stop` model down, `leases` warned NOT-RUNNING and `clean`
    # offered to tear it down again. It is IDLE in the ledger by design.
    from infer_stack.cli.commands_leasing import CleanCLI

    with open(env.cat) as file:
        catalog = yaml.safe_load(file)
    catalog['endpoints']['reranker']['reclaim'] = {'policy': 'stop'}
    with open(env.cat, 'w') as file:
        file.write(yaml.safe_dump(catalog))
    AcquireCLI.main(argv=['reranker', *_base(env)])
    ReleaseCLI.main(argv=['--ledger', env.db, '--all'])
    capsys.readouterr()
    LeasesCLI.main(argv=['--ledger', env.db])
    assert 'NOT-RUNNING' not in capsys.readouterr().out
    assert CleanCLI.main(argv=['--ledger', env.db]) == 0
    assert 'already clean' in capsys.readouterr().out

def test_clean_reports_an_already_clean_stack(env, capsys):
    from infer_stack.cli.commands_leasing import CleanCLI

    assert CleanCLI.main(argv=['--ledger', env.db]) == 0
    assert 'already clean' in capsys.readouterr().out


def test_clean_json_dry_run_is_pure_json(env, capsys):
    from infer_stack.cli.commands_leasing import CleanCLI

    AcquireCLI.main(argv=['qwen-coder', *_base(env)])
    capsys.readouterr()
    CleanCLI.main(argv=['--ledger', env.db, '--json'])
    data = json.loads(capsys.readouterr().out)
    assert data['dry_run'] is True
    assert [le['endpoints'] for le in data['leases']] == [['qwen-coder']]
    assert data['deployments'][0]['served'] == ['qwen-coder']


def test_release_and_renew_name_a_missing_env_file(env, tmp_path):
    # UX audit pass 6: a cleanup trap after a failed acquire ran
    # `release --env-file lease.env` on a file never written: a traceback.
    missing = str(tmp_path / 'lease.env')
    with pytest.raises(SystemExit, match='release: no env-file at .*did not finish'):
        ReleaseCLI.main(argv=['--ledger', env.db, '--env-file', missing])
    with pytest.raises(SystemExit, match='renew: no env-file at'):
        RenewCLI.main(argv=['--ledger', env.db, '--env-file', missing, '--ttl', '1h'])
    # An env-file with no lease (an access to external endpoints only): there
    # is nothing to release, and that is not an error.
    (tmp_path / 'lease.env').write_text('export OPENAI_BASE_URL=x\n')
    with pytest.raises(SystemExit) as info:
        ReleaseCLI.main(argv=['--ledger', env.db, '--env-file', missing])
    assert info.value.code == 0
    with pytest.raises(SystemExit, match='names no lease'):
        RenewCLI.main(argv=['--ledger', env.db, '--env-file', missing, '--ttl', '1h'])


def test_routes_seed_adds_but_refuses_to_redefine_without_replace(tmp_path, monkeypatch, capsys):
    """Queue item 19: seeding a new alias is additive; seeding a different
    definition of an existing alias redirects its clients, so it refuses by
    default and leaves the published catalogs as they were."""
    from infer_stack.cli.commands_leasing import RoutesSeedCLI

    state = tmp_path / 'state'
    state.mkdir()
    db = str(tmp_path / 'ledger.db')
    _patch_backend(monkeypatch, state)
    first = tmp_path / 'a.yaml'
    first.write_text(yaml.safe_dump(_one_endpoint_catalog('alpha')))
    other = _one_endpoint_catalog('alpha')
    other['endpoints']['alpha']['served_name'] = 'alpha-v2'   # alpha, routed elsewhere
    second = tmp_path / 'b.yaml'
    second.write_text(yaml.safe_dump(other))

    def seed(*args):
        capsys.readouterr()
        rc = RoutesSeedCLI.main(argv=['--ledger', db, *args, '--json', '--yes'])
        return rc, json.loads(capsys.readouterr().out)

    rc, out = seed(str(first))
    assert rc == 0 and out['added'] == ['alpha']
    published = _published(db)

    rc, out = seed(str(first))                                  # identical: a no-op
    assert out['added'] == [] and out['unchanged'] == ['alpha']
    assert _published(db) == published

    with pytest.raises(SystemExit, match='refused'):
        RoutesSeedCLI.main(argv=['--ledger', db, str(second), '--yes'])
    assert _published(db) == published                          # unchanged

    rc, out = seed(str(second), '--replace')
    assert rc == 0 and out['updated'] == ['alpha']
    assert _published(db)['alpha']['served_name'] == 'alpha-v2'


def test_a_seed_conflict_that_appears_after_the_plan_leaves_no_marker(tmp_path, monkeypatch):
    """Re-review 7: another process redefines the alias between the plan and
    the commit; the commit refuses, writes nothing, and leaves no pending
    publication behind."""
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.leasing import Catalog
    from infer_stack.leasing.routes import RouteConflict

    state = tmp_path / 'state'
    state.mkdir()
    db = str(tmp_path / 'ledger.db')
    _patch_backend(monkeypatch, state)
    config = cl.RoutesSeedCLI.cli(argv=['--ledger', db, str(tmp_path / 'x.yaml')])
    controller = cl._open_controller(config, interactive=False)
    plan = controller.plan_route_seed([Catalog.from_dict(_one_endpoint_catalog('alpha'))])
    gateway = controller.backend.front_door()
    assert gateway is not None
    real_lock = controller._global_lock

    def racing_lock():
        # The other process wins the lock first and redefines alpha.
        gateway.replace_route_entries({'alpha': {'engine': 'vllm', 'served': 'elsewhere'}})
        return real_lock()

    controller._global_lock = racing_lock
    with pytest.raises(RouteConflict):
        controller.commit_route_seed(plan)
    assert controller.ledger.publication_pending() is None
    assert gateway.route_entries() == {'alpha': {'engine': 'vllm', 'served': 'elsewhere'}}


def test_replace_is_compare_and_swap_against_what_was_shown(tmp_path, monkeypatch):
    """`routes seed --replace` replaces exactly the meaning it showed: if
    another process redefined the alias between the plan and the commit,
    nothing is written and no publication is left pending."""
    from infer_stack.cli import commands_leasing as cl
    from infer_stack.leasing import Catalog
    from infer_stack.leasing.routes import RouteConflict

    state = tmp_path / 'state'
    state.mkdir()
    db = str(tmp_path / 'ledger.db')
    _patch_backend(monkeypatch, state)
    config = cl.RoutesSeedCLI.cli(argv=['--ledger', db, str(tmp_path / 'x.yaml')])
    controller = cl._open_controller(config, interactive=False)
    gateway = controller.backend.front_door()
    assert gateway is not None
    gateway.replace_route_entries({'alpha': {'engine': 'vllm', 'served': 'shown'}})
    plan = controller.plan_route_seed([Catalog.from_dict(_one_endpoint_catalog('alpha'))])
    assert list(plan.conflicted) == ['alpha']               # shown: 'shown' -> alpha
    real_lock = controller._global_lock

    def racing_lock():
        gateway.replace_route_entries({'alpha': {'engine': 'vllm', 'served': 'moved'}})
        return real_lock()

    controller._global_lock = racing_lock
    with pytest.raises(RouteConflict, match='changed since the redefinition was shown'):
        controller.commit_route_seed(plan, replace=True)
    assert controller.ledger.publication_pending() is None
    assert gateway.route_entries() == {'alpha': {'engine': 'vllm', 'served': 'moved'}}
    controller._global_lock = real_lock                      # unchanged: it replaces
    fresh = controller.plan_route_seed([Catalog.from_dict(_one_endpoint_catalog('alpha'))])
    controller.commit_route_seed(fresh, replace=True)
    assert 'alpha' not in gateway.route_entries()            # the published definition won
