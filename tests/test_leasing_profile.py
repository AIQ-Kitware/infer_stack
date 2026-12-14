"""The published profile: renders use frozen settings, not each caller's."""

from __future__ import annotations

import json

import pytest
import yaml

from infer_stack.leasing import Catalog, Controller, Ledger, SqliteStore
from infer_stack.leasing.profile import CatalogConflict, CatalogUnion, ProfileMismatch
from test_leasing_compose import IMAGES, PORTS, STATE, FakeDocker, FakeHttp

from infer_stack.hardware import simulate_inventory
from infer_stack.leasing.compose import ComposeBackend


def cat(endpoint, source=None, **extra):
    return {
        'models': {'m': {'source': f'hf://org/{source or endpoint}'}},
        'endpoints': {endpoint: {'engine': 'vllm', 'model': 'm', **extra}},
    }


def backend(state_dir, *, catalog=None, docker=None, **kw):
    return ComposeBackend(
        state_dir=state_dir, inventory=simulate_inventory('4x80'),
        run=docker or FakeDocker(),
        http=kw.pop('http', FakeHttp(state_dir)), images=kw.pop('images', IMAGES), ports=PORTS,
        state=STATE, catalog=catalog, **kw,
    )


def controller(tmp_path, **kw):
    """A controller on this tmp_path's ledger.

    Pass ``docker=`` to share one fake daemon between controllers, the way
    separate CLI processes share the host's containers; without it each
    controller sees an empty host.
    """
    ledger = Ledger(SqliteStore(str(tmp_path / 'ledger.db')))
    return ledger, Controller(ledger, backend(tmp_path / 'state', **kw))


def compose(ctl):
    return yaml.safe_load(ctl.backend.compose_file.read_text())


def test_first_mutation_freezes_the_invocation_settings(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, ui=True)
    assert ledger.profile() is None                      # opening freezes nothing
    out = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    profile = ledger.profile()
    assert profile['backend'] == 'compose' and profile['ui'] is True
    assert 'allowed_gpus' not in profile
    assert 'open-webui' in compose(ctl)['services']

    # A later caller with different settings and newer image pins renders the same.
    images = {**IMAGES, 'litellm': 'litellm:someday'}
    _, ctl2 = controller(tmp_path, catalog=a, ui=False, images=images)
    ctl2.release(out.lease.id)
    after = compose(ctl2)
    assert 'open-webui' in after['services']
    assert after['services']['litellm']['image'] == IMAGES['litellm']
    assert ledger.profile() == profile


def test_gateway_image_adopts_only_after_quiescence(tmp_path):
    """Changing a gateway pin is ordinary global settings drift, not live apply."""
    a = Catalog.from_dict(cat('alpha'))
    b = Catalog.from_dict(cat('beta'))
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, catalog=a, docker=docker)
    first = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    original = ledger.profile()['images']['litellm']
    images = {**IMAGES, 'litellm': 'litellm:upgrade'}

    _, later = controller(tmp_path, catalog=b, images=images, docker=docker)
    second = later.acquire('y', b.resolve_names(['beta']), wait=False)
    assert ledger.profile()['images']['litellm'] == original
    assert compose(later)['services']['litellm']['image'] == original
    later.release_leases([first.lease.id, second.lease.id], evict=True)

    _, after = controller(tmp_path, catalog=a, images=images, docker=docker)
    after.acquire('z', a.resolve_names(['alpha']), wait=False)
    assert ledger.profile()['images']['litellm'] == images['litellm']
    assert compose(after)['services']['litellm']['image'] == images['litellm']
    assert set(after.backend.catalog.endpoints) == {'alpha', 'beta'}


def test_config_apply_keeps_live_model_and_catalog_union(tmp_path):
    """The real fake-Docker converge must retain the exact model container."""
    a = Catalog.from_dict(cat('alpha'))
    b = Catalog.from_dict(cat('beta'))
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, catalog=a, docker=docker, ui=False)
    first = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    _, ctl2 = controller(tmp_path, catalog=b, docker=docker, ui=False)
    second = ctl2.acquire('y', b.resolve_names(['beta']), wait=False)
    before = ledger.profile()
    leases_before = ledger.status()
    old_ids = {c['service']: cid for cid, c in docker.containers.items()}
    old_key = ctl2.backend.gateway.master_key()
    old_routes = (ctl2.backend.state_dir / 'litellm_config.yaml').read_bytes()
    old_started = len(docker.started)
    images = {**IMAGES, 'litellm': 'litellm:upgrade', 'vllm': 'vllm:future'}
    _, later = controller(tmp_path, catalog=a, images=images, docker=docker, ui=True)
    status = later.config_status()
    assert status['configured_image'] == 'litellm:upgrade'
    assert status['effective_image'] == IMAGES['litellm']
    assert status['gateway_image_change'] and status['active_leases'] == 2
    assert set(status['other_settings']) == {'images', 'ui'}
    with pytest.raises(ProfileMismatch, match='--force'):
        later.apply_gateway_settings()
    assert ledger.profile() == before and ledger.publication_pending() is None
    rec = later.apply_gateway_settings(force=True)
    assert rec is not None and not rec.publication_pending
    assert ledger.status() == leases_before
    assert ledger.get_lease(first.lease.id).state == 'active'
    assert ledger.get_lease(second.lease.id).state == 'active'
    assert ledger.profile() == {**before, 'images': {**before['images'], 'litellm': 'litellm:upgrade'}}
    assert compose(later)['services']['litellm']['image'] == 'litellm:upgrade'
    assert later.backend.gateway.master_key() == old_key
    assert (later.backend.state_dir / 'litellm_config.yaml').read_bytes() == old_routes
    new_ids = {c['service']: cid for cid, c in docker.containers.items()}
    assert new_ids['litellm'] != old_ids.pop('litellm')
    assert {k: v for k, v in new_ids.items() if k != 'litellm'} == old_ids
    assert docker.started[old_started:] == [['litellm']]
    assert later.config_status()['other_settings'] == ['images', 'ui']
    assert later.apply_gateway_settings() is None
    assert docker.started[old_started:] == [['litellm']]


def test_config_apply_keeps_idle_warm_model_and_can_rollback(tmp_path):
    a = Catalog.from_dict(cat('alpha', reclaim={'policy': 'keep-warm'}))
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, catalog=a, docker=docker, ui=False)
    out = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    ctl.release(out.lease.id)
    model_ids = {cid for cid, c in docker.containers.items() if c['service'] != 'litellm'}
    assert model_ids
    for image in ('litellm:upgrade', IMAGES['litellm']):
        _, later = controller(tmp_path, catalog=a, docker=docker, ui=False,
                              images={**IMAGES, 'litellm': image})
        rec = later.apply_gateway_settings()  # no active lease, no --force
        assert rec is not None and not rec.publication_pending
        assert compose(later)['services']['litellm']['image'] == image
        assert {cid for cid, c in docker.containers.items()
                if c['service'] != 'litellm'} == model_ids


def test_config_apply_decline_and_pending_are_nonmutating(tmp_path, monkeypatch):
    from infer_stack.leasing.backend import ConvergeAborted

    a = Catalog.from_dict(cat('alpha'))
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, catalog=a, docker=docker)
    ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    before = ledger.profile()
    _, later = controller(tmp_path, catalog=a, docker=docker,
                          images={**IMAGES, 'litellm': 'litellm:upgrade'})
    calls_before = len(docker.started)

    def decline(planned):
        raise ConvergeAborted('declined')

    monkeypatch.setattr(later.backend, '_approve_changes', decline)
    with pytest.raises(ConvergeAborted):
        later.apply_gateway_settings(force=True)
    assert ledger.profile() == before and ledger.publication_pending() is None
    assert later.backend.images['litellm'] == IMAGES['litellm']
    assert len(docker.started) == calls_before
    marker = ledger.mark_publication_pending(apply_requested=False)
    with pytest.raises(ProfileMismatch, match='earlier publication is pending'):
        later.apply_gateway_settings(force=True)
    assert ledger.profile() == before and ledger.publication_pending() == marker


def test_config_apply_fresh_profile_does_not_start_stack(tmp_path):
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, docker=docker)
    status = ctl.config_status()
    assert not status['published'] and status['effective_image'] is None
    assert ctl.apply_gateway_settings() is None
    assert ledger.profile() is None and ledger.publication_pending() is None
    assert docker.calls == []


@pytest.mark.parametrize('rollback', [False, True])
def test_config_apply_failed_runtime_leaves_recoverable_publication(tmp_path, monkeypatch, rollback):
    from infer_stack.leasing.backend import ApplyResult

    a = Catalog.from_dict(cat('alpha'))
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, catalog=a, docker=docker)
    ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    _, later = controller(tmp_path, catalog=a, docker=docker,
                          images={**IMAGES, 'litellm': 'litellm:upgrade'})
    monkeypatch.setattr(later.backend, 'apply', lambda: ApplyResult(runtime=False))
    rec = later.apply_gateway_settings(force=True)
    assert rec is not None and rec.publication_pending
    assert ledger.profile()['images']['litellm'] == 'litellm:upgrade'
    assert ledger.publication_pending()['approved_digest']
    assert later.config_status()['publication_pending']
    # Either retry the durable candidate or explicitly supersede the pending
    # image without first having to bring up a broken version.
    _, retry = controller(tmp_path, catalog=a, docker=docker)
    if rollback:
        with pytest.raises(ProfileMismatch, match='earlier publication is pending'):
            retry.apply_gateway_settings(force=True)
        result = retry.apply_gateway_settings(force=True, replace_pending=True)
        assert result is not None and not result.publication_pending
        assert ledger.profile()['images']['litellm'] == IMAGES['litellm']
        assert compose(retry)['services']['litellm']['image'] == IMAGES['litellm']
    else:
        assert not retry.apply_now().publication_pending
        assert compose(retry)['services']['litellm']['image'] == 'litellm:upgrade'
    assert ledger.publication_pending() is None


@pytest.mark.parametrize('placement', ['compose', 'kubeai-host', 'kubeai-cluster'])
def test_gateway_settings_candidate_preserves_every_other_field(placement):
    from infer_stack.leasing.profile import gateway_image, gateway_settings_candidate
    from copy import deepcopy

    compose_front = {'backend': 'compose', 'litellm': True,
                     'images': {'litellm': 'old', 'vllm': 'engine'}, 'ui': True}
    if placement == 'compose':
        stored = {**compose_front, 'catalogs': [cat('alpha')]}
    else:
        front = (compose_front if placement == 'kubeai-host' else
                 {'placement': 'cluster', 'image': 'old', 'node_port': 30442})
        stored = {'backend': 'kubeai', 'namespace': 'kubeai', 'gateway': front,
                  'catalogs': [cat('alpha')]}
    invocation = deepcopy(stored)
    front = invocation if placement == 'compose' else invocation['gateway']
    if placement == 'kubeai-cluster':
        front['image'] = 'new'
        front['node_port'] = 30443
    else:
        front['images']['litellm'] = 'new'
        front['images']['vllm'] = 'future'
        front['ui'] = False
    invocation['catalogs'] = [cat('beta')]
    candidate = gateway_settings_candidate(stored, invocation)
    assert gateway_image(candidate) == 'new'
    assert gateway_image(stored) == 'old'
    assert gateway_settings_candidate(candidate, stored) == stored
    assert gateway_settings_candidate(candidate, invocation) is None
    if placement.startswith('kubeai'):
        with pytest.raises(ProfileMismatch, match='namespace or kubeconfig'):
            gateway_settings_candidate(stored, {**invocation, 'namespace': 'other'})
        with pytest.raises(ProfileMismatch, match='placement or enablement'):
            gateway_settings_candidate(stored, {**invocation, 'gateway': None})


def test_drift_is_warned_once(tmp_path):
    from infer_stack._log import logger

    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, ui=True)
    ctl.gc()
    seen = []
    logger.enable('infer_stack')
    handle = logger.add(lambda m: seen.append(m.record['message']), level='WARNING')
    try:
        _, ctl2 = controller(tmp_path, catalog=a, ui=False)
        ctl2.gc()
        ctl2.gc()
    finally:
        logger.remove(handle)
        logger.disable('infer_stack')
    warnings = [m for m in seen if 'active recovery snapshot' in m]
    assert len(warnings) == 1 and 'ui' in warnings[0]


def test_a_quiescent_acquire_publishes_its_catalog_beside_the_others(tmp_path):
    """Quiescence lets settings change; it does not unpublish endpoints
    (campaign 2 decision 1: an external endpoint has no lease to keep it)."""
    a = Catalog.from_dict(cat('alpha'))
    b = Catalog.from_dict(cat('beta'))
    ledger, ctl = controller(tmp_path, catalog=a)
    ctl.apply_now()                                       # publishes {alpha}
    _, ctl2 = controller(tmp_path, catalog=b)
    out = ctl2.acquire('x', b.resolve_names(['beta']), wait=False)
    assert out.lease.endpoints == ['beta']
    assert set(ctl2.backend.catalog.endpoints) == {'alpha', 'beta'}
    assert ledger.publication_pending() is None


def test_acquire_auto_merges_compatible_catalog_addition_while_live(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    b = Catalog.from_dict(cat('beta'))
    _, ctl = controller(tmp_path, catalog=a)
    ctl.acquire('alpha-owner', a.resolve_names(['alpha']), wait=False)

    # A second ordinary runbook adds beta. No config-publish step: acquire
    # extends the internal recovery snapshot while preserving alpha's frozen
    # definition and the live deployment.
    _, ctl2 = controller(tmp_path, catalog=b)
    out = ctl2.acquire('beta-owner', b.resolve_names(['beta']), wait=False)
    assert out.lease.endpoints == ['beta']
    assert set(ctl2.backend.catalog.endpoints) == {'alpha', 'beta'}


def test_changed_live_definition_waits_for_quiescence_then_auto_adopts(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    changed = Catalog.from_dict(cat('alpha', runtime={'max_model_len': 1024}))
    _, ctl = controller(tmp_path, catalog=a)
    old = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)

    _, ctl2 = controller(tmp_path, catalog=changed)
    with pytest.raises(ProfileMismatch, match="redefines 'alpha'") as info:
        ctl2.acquire('y', changed.resolve_names(['alpha']), wait=False)
    # The refusal names the endpoint to free, not the whole stack.
    assert 'infer-stack evict alpha' in str(info.value)

    ctl.release_leases([old.lease.id], evict=True)
    _, ctl3 = controller(tmp_path, catalog=changed)
    out = ctl3.acquire('y', changed.resolve_names(['alpha']), wait=False)
    assert out.lease.endpoints == ['alpha']
    assert ctl3.backend.catalog.resolve_endpoint('alpha').to_request().capacity['max_model_len'] == 1024


def test_union_of_catalogs_serves_either_runbook(tmp_path):
    union = CatalogUnion.from_sources([cat('alpha'), cat('beta')])
    ledger, ctl = controller(tmp_path, catalog=union)
    ctl.apply_now()
    # A runbook that only knows `beta` passes its own catalog: no drift, accepted.
    b = Catalog.from_dict(cat('beta'))
    _, ctl2 = controller(tmp_path, catalog=b)
    ctl2.acquire('x', b.resolve_names(['beta']), wait=False)
    assert ctl2.backend.catalog.endpoints.keys() == {'alpha', 'beta'}


def test_union_rejects_conflicts_and_deduplicates_identical_definitions():
    assert sorted(CatalogUnion.from_sources([cat('alpha'), cat('alpha')]).endpoints) == ['alpha']
    with pytest.raises(CatalogConflict):
        CatalogUnion.from_sources([cat('alpha'), cat('alpha', source='other')])
    bundles = [{**cat('alpha'), 'bundles': {'b': ['alpha']}},
               {**cat('alpha'), 'bundles': {'b': []}}]
    with pytest.raises(CatalogConflict, match='bundle'):
        CatalogUnion.from_sources(bundles)


def test_a_crashed_unallocated_acquire_is_never_placed_by_another_caller(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, allowed_gpus=[3])
    ctl.gc()
    # The acquire commits with its scope, then dies before rendering.
    ledger.mark_publication_pending(apply_requested=True,
                                    placement_context={'allowed_gpus': [3]})
    res = ledger.acquire('x', a.resolve_names(['alpha']))
    # A different caller, allowed only GPU 0, runs the next operation.
    _, ctl2 = controller(tmp_path, catalog=a, allowed_gpus=[0])
    ctl2.gc()
    # Admission-mode acquires commit allocations with the lease, so this row can
    # only come from pre-allocation code: it stays unresolved and is never
    # placed at all -- in particular not on the other caller's GPU 0.
    sidecar = json.loads((tmp_path / 'state' / 'leasing-compose-state.json').read_text())
    assert res.deployments[0].id not in sidecar['assignments']
    assert ledger.get_deployment(res.deployments[0].id).assigned_gpus is None
    assert ledger.publication_pending() is None


def test_an_acquire_clears_its_scope_once_rendered(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, allowed_gpus=[2])
    ctl.acquire('x', a.resolve_names(['alpha']), wait=False, apply=False)
    assert ledger.publication_pending()['placement_context'] is None


def test_reverse_proxy_config_is_snapshotted(tmp_path):
    conf = tmp_path / 'nginx.conf'
    conf.write_text('events {}\n# v1\n')
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, reverse_proxy=True,
                             reverse_proxy_config=str(conf))
    ctl.gc()
    conf.write_text('events {}\n# edited later\n')
    _, ctl2 = controller(tmp_path, catalog=a, reverse_proxy=True,
                         reverse_proxy_config=str(conf))
    ctl2.gc()
    snapshot = tmp_path / 'state' / 'reverse-proxy.conf'
    assert snapshot.read_text().endswith('# v1\n')
    assert str(snapshot) in json.dumps(compose(ctl2))


def test_candidate_reverse_proxy_snapshot_is_not_written_before_commit(tmp_path):
    conf = tmp_path / 'nginx.conf'
    conf.write_text('events {}\n# v1\n')
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(
        tmp_path, catalog=a, reverse_proxy=True, reverse_proxy_config=str(conf)
    )
    ctl.gc()
    snapshot = tmp_path / 'state' / 'reverse-proxy.conf'
    assert snapshot.read_text().endswith('# v1\n')
    before = ledger.profile()
    candidate = {
        **before,
        'reverse_proxy': {**before['reverse_proxy'], 'config_text': 'events {}\n# v2\n'},
    }

    def crash(*args, **kwargs):
        raise KeyboardInterrupt('killed before profile commit')

    ledger.store.publish_profile = crash
    with pytest.raises(KeyboardInterrupt):
        ctl.publish_profile(candidate)
    assert ledger.profile() == before
    assert snapshot.read_text().endswith('# v1\n')


def test_a_different_backend_kind_is_refused(tmp_path):
    from infer_stack.backends.kubeai import KubeaiBackend

    ledger, ctl = controller(tmp_path)
    ctl.gc()
    other = Controller(ledger, KubeaiBackend(state_dir=tmp_path / 'k', assume_yes=True))
    with pytest.raises(ProfileMismatch, match='compose'):
        other.gc()                         # refused on the first mutation...


def test_config_publish_refuses_to_change_the_backend_kind(tmp_path):
    from infer_stack.backends.kubeai import KubeaiBackend

    ledger, ctl = controller(tmp_path)
    ctl.gc()
    kube = KubeaiBackend(state_dir=tmp_path / 'k', assume_yes=True, run=lambda args: '')
    other = Controller(ledger, kube)          # opening still works
    with pytest.raises(ProfileMismatch, match='not supported'):
        other.publish_profile(kube.render_profile())
    assert ledger.profile()['backend'] == 'compose'


def test_explicit_missing_or_broken_catalog_is_an_error_after_publishing(tmp_path, monkeypatch):
    from infer_stack.cli import commands_leasing as cl

    state = tmp_path / 'state'
    monkeypatch.setattr(cl, '_make_backend',
                        lambda config, *, interactive=False: backend(state))
    db = str(tmp_path / 'ledger.db')
    f = tmp_path / 'a.yaml'
    f.write_text(yaml.safe_dump(cat('alpha')))
    assert cl.ConfigPublishCLI.main(argv=['--ledger', db, str(f), '--yes']) == 0
    with pytest.raises(SystemExit, match='catalog not found'):
        cl.AcquireCLI.main(argv=['alpha', '--ledger', db, '--catalog',
                                 str(tmp_path / 'typo.yaml'), '--no-wait', '--yes'])
    broken = tmp_path / 'broken.yaml'
    broken.write_text('endpoints: {e: {engine: nope}}\n')
    with pytest.raises(SystemExit, match='invalid catalog'):
        cl.AcquireCLI.main(argv=['alpha', '--ledger', db, '--catalog', str(broken),
                                 '--no-wait', '--yes'])


@pytest.mark.parametrize('failure', ['declined', 'raises'])
def test_publish_on_a_fresh_ledger_that_does_not_complete_stores_nothing(tmp_path, failure):
    from infer_stack.leasing.backend import ConvergeAborted

    ledger, ctl = controller(tmp_path, catalog=Catalog.from_dict(cat('alpha')))

    def fail(planned):
        raise ConvergeAborted('no') if failure == 'declined' else RuntimeError('boom')

    ctl.backend._approve_changes = fail
    candidate = {**ctl.backend.render_profile(), 'catalogs': [cat('alpha'), cat('beta')]}
    with pytest.raises((ConvergeAborted, RuntimeError)):
        ctl.publish_profile(candidate)
    assert ledger.profile() is None
    assert ledger.publication_pending() is None


def test_a_stale_scope_from_pre_admission_code_is_dropped(tmp_path):
    """No render needs a crashed legacy acquire's scope: its row stays
    unresolved (see above), so the next change simply clears it."""
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a)
    ctl.gc()
    ledger.mark_publication_pending(apply_requested=True,
                                    placement_context={'allowed_gpus': [3]})
    ctl.acquire('x', a.resolve_names(['alpha']), wait=False, apply=False)
    assert ledger.publication_pending()['placement_context'] is None

def test_cli_catalog_edit_then_acquire_needs_no_publish_step(tmp_path, monkeypatch):
    from infer_stack.cli import commands_leasing as cl

    state = tmp_path / 'state'
    def make_backend(config, *, interactive=False):
        try:
            catalog = cl._load_catalog(config)
        except SystemExit:
            catalog = None
        return backend(state, catalog=catalog)

    monkeypatch.setattr(cl, '_make_backend', make_backend)
    db = str(tmp_path / 'ledger.db')
    f = tmp_path / 'a.yaml'
    f.write_text(yaml.safe_dump(cat('alpha')))
    assert cl.AcquireCLI.main(
        argv=['alpha', '--ledger', db, '--catalog', str(f), '--no-wait', '--yes']
    ) == 0

    # Extend the same user catalog while alpha is live. This is the primary UX:
    # edit/suggest -> acquire, with no explicit profile publication command.
    data = cat('alpha')
    data['models']['b'] = {'source': 'hf://org/beta'}
    data['endpoints']['beta'] = {'engine': 'vllm', 'model': 'b'}
    f.write_text(yaml.safe_dump(data))
    assert cl.AcquireCLI.main(
        argv=['beta', '--ledger', db, '--catalog', str(f), '--no-wait', '--yes']
    ) == 0
    profile = Ledger(SqliteStore(db)).profile()
    assert profile is not None
    assert set(CatalogUnion.from_sources(profile['catalogs']).endpoints) == {
        'alpha', 'beta'
    }


# -- config publish (quiescent only) ----------------------------------------------


def test_publish_replaces_the_profile_when_quiescent(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, ui=True)
    out = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    ctl.release_leases([out.lease.id], evict=True)

    new = {**ledger.profile(), 'ui': False,
           'catalogs': [cat('alpha'), cat('beta')]}
    ctl.publish_profile(new)
    assert ledger.profile() == new
    assert 'open-webui' not in compose(ctl)['services']
    b = Catalog.from_dict(cat('beta'))
    ctl.acquire('y', b.resolve_names(['beta']), wait=False)      # now published


def test_publish_previews_the_same_post_expiry_state_it_applies(tmp_path):
    """Virtual quiescence and the post-commit sweep must render identically."""
    from infer_stack.leasing.models import LeaseState

    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, ui=True)
    out = ctl.acquire('x', a.resolve_names(['alpha']), ttl_seconds=60, wait=False)
    # Model disappeared out of band; the lease expired but no controller operation
    # has materialized sweep() yet.  This is the exact config-publish crash window.
    ctl.backend.run.containers.clear()
    now = ledger.clock()
    with ledger.store.transaction():
        ledger.store.renew_lease(
            out.lease.id, ttl_seconds=1, expires_at=now - 1, heartbeat_at=now - 2
        )
    candidate = {**ledger.profile(), 'ui': False}
    rec = ctl.publish_profile(candidate)
    assert rec.publication_pending is False
    assert ledger.profile() == candidate
    assert ledger.get_lease(out.lease.id).state == LeaseState.EXPIRED


def test_publish_refuses_with_an_active_lease(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a)
    ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    before = ledger.profile()
    with pytest.raises(ProfileMismatch, match='active lease'):
        ctl.publish_profile({**before, 'ui': not before['ui']})
    assert ledger.profile() == before and ledger.publication_pending() is None


def test_publish_refuses_while_a_deployment_container_exists(tmp_path):
    from infer_stack.leasing.residency import Container, Residency

    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a)
    ctl.gc()
    ctl.backend.residency = lambda: Residency({'grp-warm': (Container('c1', 'grp-warm', 'running'),)})
    with pytest.raises(ProfileMismatch, match='grp-warm'):
        ctl.publish_profile({**ledger.profile(), 'ui': False})


def test_a_declined_publish_stores_nothing(tmp_path):
    from infer_stack.leasing.backend import ConvergeAborted

    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, ui=True)
    ctl.gc()
    before = ledger.profile()

    def decline(planned):
        raise ConvergeAborted('declined')

    ctl.backend._approve_changes = decline
    with pytest.raises(ConvergeAborted):
        ctl.publish_profile({**before, 'ui': False})
    assert ledger.profile() == before
    assert ctl.backend.ui is True


def test_config_publish_cli_publishes_a_union_and_rejects_conflicts(tmp_path, monkeypatch, capsys):
    from infer_stack.cli import commands_leasing as cl

    state = tmp_path / 'state'
    monkeypatch.setattr(cl, '_make_backend', lambda config, *, interactive=False: backend(state))
    db = str(tmp_path / 'ledger.db')
    fa, fb, fc = (tmp_path / n for n in ('a.yaml', 'b.yaml', 'c.yaml'))
    fa.write_text(yaml.safe_dump(cat('alpha')))
    fb.write_text(yaml.safe_dump(cat('beta')))
    fc.write_text(yaml.safe_dump(cat('alpha', source='other')))

    assert cl.ConfigPublishCLI.main(argv=['--ledger', db, str(fa), str(fb), '--yes']) == 0
    profile = Ledger(SqliteStore(db)).profile()
    assert profile is not None
    assert len(profile['catalogs']) == 2
    with pytest.raises(SystemExit, match='defined differently'):
        cl.ConfigPublishCLI.main(argv=['--ledger', db, str(fa), str(fc), '--yes'])


# -- P4: approved digest and image pre-pull ------------------------------------------------


def test_a_render_differing_from_the_approved_one_fails_closed_until_apply(tmp_path):   # 18
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a)
    ctl.gc()
    # A publication was approved, then (say) infer-stack was upgraded before it applied.
    ledger.mark_publication_pending(apply_requested=True, approved_digest='digest-of-old-renderer')
    with pytest.raises(ProfileMismatch, match='approved'):
        ctl.gc()
    assert ledger.publication_pending()['approved_digest'] == 'digest-of-old-renderer'
    ctl.apply_now()                                   # the explicit re-approval
    assert ledger.publication_pending() is None


def test_publish_pulls_images_first_and_a_failed_pull_publishes_nothing(tmp_path, monkeypatch):
    from infer_stack.cli import commands_leasing as cl

    state = tmp_path / 'state'
    pulled = []

    class Pulls(ComposeBackend):
        def pull_images(self, images):
            pulled.append(list(images))
            if fail:
                raise RuntimeError('manifest unknown')
            return []

    def make_backend(config, *, interactive=False):
        return Pulls(state_dir=state, inventory=simulate_inventory('4x80'), run=FakeDocker(),
                     http=FakeHttp(state), images=IMAGES, ports=PORTS, state=STATE)

    monkeypatch.setattr(cl, '_make_backend', make_backend)
    db = str(tmp_path / 'ledger.db')
    f = tmp_path / 'a.yaml'
    f.write_text(yaml.safe_dump(cat('alpha')))
    fail = True
    with pytest.raises(SystemExit, match='image pull failed'):
        cl.ConfigPublishCLI.main(argv=['--ledger', db, str(f), '--yes'])
    assert Ledger(SqliteStore(db)).profile() is None
    fail = False
    assert cl.ConfigPublishCLI.main(argv=['--ledger', db, str(f), '--yes']) == 0
    assert len(pulled) == 2
    assert cl.ConfigPublishCLI.main(argv=['--ledger', db, str(f), '--yes', '--no-pull']) == 0
    assert len(pulled) == 2


def test_prepull_uses_the_candidate_profile_and_its_catalog_images():
    from infer_stack.leasing.compose import profile_images

    images = {'vllm': 'vllm:d', 'ollama': 'ollama:d', 'litellm': 'l', 'postgres': 'p',
              'open_webui': 'w', 'nginx': 'n'}
    catalog = {
        'models': {'m': {'source': 'hf://org/m'}},
        'runtime_hosts': {'oh': {'engine': 'ollama'}},
        'endpoints': {
            'custom': {'engine': 'vllm', 'model': 'm', 'runtime': {'image': 'vllm:custom'}},
            'tag': {'engine': 'ollama', 'model': 'llama3:8b', 'host': 'oh'},
        },
    }
    candidate = {'images': images, 'litellm': True, 'dynamic_routing': False, 'ui': True,
                 'reverse_proxy': {'enabled': False}, 'catalogs': [catalog]}
    got = profile_images(candidate)
    assert 'w' in got                           # UI turned on by the candidate
    assert 'vllm:custom' in got and 'ollama:d' in got
    assert 'p' not in got and 'n' not in got


def test_a_crash_while_publishing_leaves_the_old_profile_and_no_unguarded_marker(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a, ui=True)
    ctl.gc()
    before = ledger.profile()
    store = ledger.store
    real = store._write_marker
    written = []

    def crash(**kw):
        if kw.get('approved_digest'):                 # the write paired with the profile
            written.append(ledger.profile())
            raise KeyboardInterrupt('killed between profile and marker')
        return real(**kw)

    store._write_marker = crash
    with pytest.raises(KeyboardInterrupt):
        ctl.publish_profile({**before, 'ui': False})
    del store._write_marker
    assert written and written[0]['ui'] is False     # the profile had been written...
    assert ledger.profile() == before                # ...and rolled back with the marker


def test_a_publish_that_never_commits_leaves_no_append_only_state(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a)
    ctl.gc()
    before = ledger.profile()
    registry = ctl.backend.gateway._registry_file
    registry_before = registry.read_text() if registry.exists() else None

    def crash(*args, **kw):
        raise KeyboardInterrupt('killed before the profile transaction')

    ledger.store.publish_profile = crash
    candidate = {**before, 'catalogs': [cat('alpha'), cat('beta')]}
    with pytest.raises(KeyboardInterrupt):
        ctl.publish_profile(candidate)
    assert ledger.profile() == before
    after = registry.read_text() if registry.exists() else None
    assert after == registry_before and 'beta' not in (after or '')
    assert ledger.service_addresses() == {}


def test_fingerprints_hash_only_the_env_values_a_service_interpolates(tmp_path):
    from infer_stack.leasing.compose import stamp_fingerprints

    env = tmp_path / '.env'
    doc = lambda: {'services': {'m': {'image': 'x', 'environment': {'HF_TOKEN': '${HF_TOKEN:-}'}}}}  # noqa: E731
    env.write_text('HF_TOKEN=a\nOPENAI_BASE_URL=u1\n')
    first = stamp_fingerprints(doc(), files={}, env_file=env)
    env.write_text('HF_TOKEN=a\nOPENAI_BASE_URL=u2\n')
    assert stamp_fingerprints(doc(), files={}, env_file=env) == first      # unrelated key
    env.write_text('HF_TOKEN=b\nOPENAI_BASE_URL=u2\n')
    assert stamp_fingerprints(doc(), files={}, env_file=env) != first      # the used one


def test_env_writes_hold_the_publication_lock(tmp_path, monkeypatch):
    import fcntl

    from infer_stack.cli import commands_leasing as cl

    from infer_stack.leasing import default_ledger_path

    lock = default_ledger_path().parent / '.leasing.lock'      # the isolated data root
    held = []

    def write(path, values):
        handle = open(lock, 'a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append(False)
            fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            held.append(True)
        finally:
            handle.close()

    monkeypatch.setattr(cl, 'write_env_file', write)
    monkeypatch.setattr(cl, '_secret_env_path', lambda config=None: tmp_path / '.env')
    assert cl.EnvCLI.main(argv=['HF_TOKEN=x']) == 0
    assert held == [True]


def test_redefining_an_endpoint_nothing_runs_does_not_block_the_host(tmp_path):
    """Iterating with `catalog endpoint add --force` must not freeze every acquire.

    Reported from a real host: two endpoints were re-registered while unrelated
    keep-warm deployments were resident, and afterwards EVERY acquire was
    refused until someone ran `evict --all`. Only definitions a resident
    workload is actually running have to stay frozen.
    """
    both = {'models': {**cat('alpha')['models'], **cat('beta')['models']},
            'endpoints': {**cat('alpha')['endpoints'], **cat('beta')['endpoints']}}
    a = Catalog.from_dict(both)
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, catalog=a, docker=docker)
    live = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)   # alpha is resident

    # `beta` is re-registered with a different definition; nothing is running it.
    edited = {**both, 'endpoints': {**both['endpoints'],
                                    'beta': {'engine': 'vllm', 'model': 'm',
                                             'runtime': {'max_model_len': 4096}}}}
    changed = Catalog.from_dict(edited)
    _, ctl2 = controller(tmp_path, catalog=changed, docker=docker)
    out = ctl2.acquire('y', changed.resolve_names(['beta']), wait=False)

    assert out.lease.endpoints == ['beta']
    assert ctl2.backend.catalog.resolve_endpoint('beta').to_request().capacity['max_model_len'] == 4096
    # ...and the resident definition is still frozen as it was.
    assert 'alpha' in ctl2.backend.catalog.endpoints
    assert ledger.get_lease(live.lease.id).state == 'active'


def test_an_idle_but_resident_keep_warm_definition_stays_frozen(tmp_path):
    a = Catalog.from_dict(cat('alpha', reclaim='keep-warm'))
    changed = Catalog.from_dict(cat('alpha', reclaim='keep-warm', runtime={'max_model_len': 1024}))
    docker = FakeDocker()
    ledger, ctl = controller(tmp_path, catalog=a, docker=docker)
    out = ctl.acquire('x', a.resolve_names(['alpha']), wait=False)
    ctl.release(out.lease.id)                      # idle, but its container stays warm

    _, ctl2 = controller(tmp_path, catalog=changed, docker=docker)
    with pytest.raises(ProfileMismatch, match="redefines 'alpha'"):
        ctl2.acquire('y', changed.resolve_names(['alpha']), wait=False)

    ctl2.evict(None)                               # evicting it frees the definition
    _, ctl3 = controller(tmp_path, catalog=changed, docker=docker)
    ctl3.acquire('z', changed.resolve_names(['alpha']), wait=False)
    assert ctl3.backend.catalog.resolve_endpoint('alpha').to_request().capacity['max_model_len'] == 1024


def test_catalogs_naming_one_model_differently_agree_on_its_endpoint():
    """Endpoint meaning is the resolved request, not the catalog's model key
    (campaign 2, item 29): `alias-a` and `alias-b` for one source agree."""
    from infer_stack.leasing.profile import CatalogUnion

    def cat(model_key):
        return {'models': {model_key: {'source': 'hf://org/m'}},
                'endpoints': {'qwen': {'engine': 'vllm', 'model': model_key}}}

    union = CatalogUnion.from_sources([cat('alias-a'), cat('alias-b')])
    assert list(union.endpoints) == ['qwen']
    a, b = (Catalog.from_dict(cat(k)).resolve_endpoint('qwen') for k in ('alias-a', 'alias-b'))
    assert a.semantic_key() == b.semantic_key()


# -- the published endpoint union (campaign 2, decision 1) ---------------------------


def test_quiescence_adopts_new_settings_but_keeps_published_endpoints(tmp_path):
    a = Catalog.from_dict(cat('alpha'))
    b = Catalog.from_dict(cat('beta'))
    ledger, ctl = controller(tmp_path, catalog=a, ui=True)
    ctl.apply_now()                                       # freezes ui=True, {alpha}
    _, ctl2 = controller(tmp_path, catalog=b, ui=False)
    ctl2.acquire('x', b.resolve_names(['beta']), wait=False)
    assert ledger.profile()['ui'] is False               # settings: the invocation's
    assert set(ctl2.backend.catalog.endpoints) == {'alpha', 'beta'}


def test_a_live_redefinition_drops_only_the_redefined_name(tmp_path):
    """A conflict used to drop every unpinned published definition; an
    external endpoint published by another runbook would have gone with it."""
    def beta(**runtime):
        return {'engine': 'vllm', 'model': 'm', 'reclaim': 'stop',
                **({'runtime': runtime} if runtime else {})}

    other = Catalog.from_dict({
        'models': {'m': {'source': 'hf://org/beta'}},
        'endpoints': {'beta': beta(),
                      'remote': {'external': {'api_base': 'http://box/v1', 'model': 'q'}}},
    })
    edited = Catalog.from_dict({'models': {'m': {'source': 'hf://org/beta'}},
                                'endpoints': {'beta': beta(max_model_len=1024)}})
    a = Catalog.from_dict(cat('alpha'))
    ledger, ctl = controller(tmp_path, catalog=a)
    ctl.acquire('a', a.resolve_names(['alpha']), wait=False)       # alpha live, pinned
    _, ctl2 = controller(tmp_path, catalog=other)
    lease = ctl2.acquire('b', other.resolve_names(['beta']), wait=False).lease
    ctl2.release(lease.id)                                          # beta stopped: unpinned
    _, ctl3 = controller(tmp_path, catalog=edited)
    ctl3.acquire('c', edited.resolve_names(['beta']), wait=False)   # redefines beta
    published = ctl3.backend.catalog
    assert {'alpha', 'beta', 'remote'} <= set(published.endpoints)
    assert published.resolve_endpoint('beta').to_request().capacity == {'max_model_len': 1024}


@pytest.mark.parametrize('dynamic', [False, True])
def test_config_apply_transport_only_preserves_live_models(tmp_path, dynamic):
    from infer_stack.leasing.gateway import ANTHROPIC_CHAT_ENV
    from test_leasing_dynamic_routing import RecordingGateway

    a = Catalog.from_dict(cat('alpha'))
    docker = FakeDocker()
    gateway = RecordingGateway() if dynamic else FakeHttp(tmp_path / 'state')
    ledger, old = controller(tmp_path, catalog=a, docker=docker, ui=False,
                             dynamic_routing=dynamic, http=gateway)
    old.acquire('x', a.resolve_names(['alpha']), wait=False)
    before = ledger.profile()
    assert 'litellm_anthropic_transport' not in before
    original = compose(old)['services']
    assert ANTHROPIC_CHAT_ENV not in original['litellm']['environment']
    model_ids = {cid for cid, c in docker.containers.items() if c['service'] != 'litellm'}
    old_key = old.backend.gateway.master_key()
    leases = ledger.status()
    routes_before = json.dumps(gateway.models, sort_keys=True) if dynamic else None
    for transport in ('chat-completions', 'auto'):
        _, later = controller(tmp_path, catalog=a, docker=docker, ui=False,
                              dynamic_routing=dynamic, anthropic_transport=transport, http=gateway)
        status = later.config_status()
        assert status['configured_anthropic_transport'] == transport
        assert status['effective_anthropic_transport'] != transport
        assert status['gateway_transport_change'] and status['gateway_settings_change']
        assert not status['gateway_image_change'] and not status['other_settings']
        with pytest.raises(ProfileMismatch, match='--force'):
            later.apply_gateway_settings()
        old_gateway = {cid for cid, c in docker.containers.items() if c['service'] == 'litellm'}
        rec = later.apply_gateway_settings(force=True)
        assert rec is not None and not rec.publication_pending
        assert {cid for cid, c in docker.containers.items() if c['service'] == 'litellm'} != old_gateway
        if dynamic:
            assert json.dumps(gateway.models, sort_keys=True) == routes_before
        assert ledger.status() == leases
        expected = dict(before)
        if transport != 'auto':
            expected['litellm_anthropic_transport'] = transport
        assert ledger.profile() == expected
        env = compose(later)['services']['litellm']['environment']
        assert env.get(ANTHROPIC_CHAT_ENV) == ('true' if transport != 'auto' else None)
        assert {cid for cid, c in docker.containers.items()
                if c['service'] != 'litellm'} == model_ids
        assert later.backend.gateway.master_key() == old_key
        assert not later.config_status()['gateway_settings_change']
        assert later.apply_gateway_settings() is None
        # A separate invocation with different settings must still recover from
        # the persisted profile, not implicitly adopt its own transport.
        _, recovery = controller(tmp_path, catalog=a, docker=docker, ui=False,
                                 dynamic_routing=dynamic, http=gateway,
                                 anthropic_transport='auto' if transport != 'auto' else 'chat-completions')
        recovery.apply_now()
        assert compose(recovery)['services']['litellm']['environment'] == env
        assert ledger.profile() == expected


@pytest.mark.parametrize('placement', ['compose', 'kubeai-host', 'kubeai-cluster'])
def test_gateway_transport_candidate_preserves_unrelated_settings(placement):
    from copy import deepcopy
    from infer_stack.leasing.profile import gateway_settings_candidate

    front = {'backend': 'compose', 'litellm': True,
             'images': {'litellm': 'old', 'vllm': 'engine'}, 'ui': True}
    if placement == 'kubeai-cluster':
        front = {'placement': 'cluster', 'image': 'old', 'node_port': 30442}
    stored = front if placement == 'compose' else {
        'backend': 'kubeai', 'namespace': 'kubeai', 'gateway': front,
        'catalogs': [cat('alpha')],
    }
    invocation = deepcopy(stored)
    want = invocation if placement == 'compose' else invocation['gateway']
    want['litellm_anthropic_transport'] = 'chat-completions'
    if placement == 'kubeai-cluster':
        want['node_port'] = 30443
    else:
        want['ui'] = False
    candidate = gateway_settings_candidate(stored, invocation)
    expected = deepcopy(stored)
    (expected if placement == 'compose' else expected['gateway'])[
        'litellm_anthropic_transport'] = 'chat-completions'
    assert candidate == expected
    assert gateway_settings_candidate(candidate, stored) == stored
    assert gateway_settings_candidate(candidate, invocation) is None
