"""Named standing workloads: a set of ordinary, independently held leases.

No new authoritative state. A switch is intentionally a resumable sequence of
normal controller operations, not an atomic transaction or a global teardown.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import re

from .models import LeaseState, capacity_satisfies


def owner_for(slot: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', slot):
        raise ValueError('slot must be a nonempty alphanumeric name (also ._- allowed)')
    return f'infer-stack:workload:{slot}'


@contextmanager
def switch_lock(controller):
    """Serialize local standing switches, not independent lease operations."""
    import fcntl

    path = controller._lock_beside_ledger('workload-switch.lock')
    if path is None:
        raise ValueError('workload switching requires a local persistent SQLite ledger')
    handle = controller._open_flock(path)
    if handle is None:
        raise ValueError('cannot open workload switch lock')
    with handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@dataclass
class WorkloadPlan:
    keep: dict[str, str]
    release: dict[str, list[str]]
    acquire: list[str]


def plan_workload(leases, owner, requests, deployments) -> WorkloadPlan:
    """Keep compatible single-endpoint leases, never touch another owner."""
    desired = {req.endpoint: req for req in requests}
    by_id = {d.id: d for d in deployments}
    keep, release = {}, {}
    for lease in sorted(leases, key=lambda le: (le.created_at, le.id)):
        if lease.owner != owner or lease.state != LeaseState.ACTIVE:
            continue
        if len(lease.endpoints) != 1:
            raise ValueError(f'workload owner has a non-workload lease {lease.id}; resolve manually')
        name = lease.endpoints[0]
        req = desired.get(name)
        # Shared-compatible can have a larger capacity, but must still match
        # the structural fingerprint and fulfill each requested capacity field.
        compatible = any(
            d is not None and d.compat_key == req.compat_key
            and name in d.served and d.served[name] == req.served
            and capacity_satisfies(d.capacity, req.capacity)
            for d in (by_id.get(gid) for gid in lease.deployment_ids)
        ) if req is not None else False
        if compatible and name not in keep:
            keep[name] = lease.id
        else:
            release.setdefault(name, []).append(lease.id)
    return WorkloadPlan(keep, release, [name for name in desired if name not in keep])


def snapshot(controller, owner, requests):
    leases, deployments = controller.ledger.status(virtual_expiry=True)
    return plan_workload(leases, owner, requests, deployments)


def switch_workload(controller, owner, requests, plan, *, timeout=1800, interval=5):
    """Apply a displayed plan. Other owners' protection remains authoritative.

    Caller serializes switches on this local ledger. No controller-wide lock
    spans the readiness wait. If interrupted, rerun from the actual ledger.
    """
    current = snapshot(controller, owner, requests)
    if current != plan:
        raise ValueError('workload changed after preview; rerun switch')
    removed = [lid for ids in plan.release.values() for lid in ids]
    if removed:
        outcome = controller.release_leases(removed, evict=True)
        if outcome.reconcile is not None and outcome.reconcile.publication_pending:
            raise RuntimeError('release publication pending; reconcile before retrying switch')
    by_name = {req.endpoint: req for req in requests}
    for name in plan.acquire:
        outcome = controller.acquire(owner, [by_name[name]], timeout=timeout, interval=interval)
        if outcome.reconcile.publication_pending or not outcome.wait or not outcome.wait.ready:
            raise RuntimeError(f'{name} did not become ready; retry from current workload state')
    # A no-op switch also checks retained deployments, not merely ledger intent.
    final = snapshot(controller, owner, requests)
    if final.acquire or final.release:
        raise RuntimeError('workload changed during switch; retry')
    if final.keep:
        leases = [controller.ledger.get_lease(lid) for lid in final.keep.values()]
        deployments = {gid: controller.ledger.get_deployment(gid)
                       for lease in leases if lease is not None for gid in lease.deployment_ids}
        result = controller.wait_ready([d for d in deployments.values() if d is not None],
                                       endpoints=set(final.keep), timeout=timeout, interval=interval)
        if not result.ready:
            raise RuntimeError(f'workload has unready endpoints: {result.pending}')
    return final


def preflight_workload(controller, owner, requests, plan):
    """Best-effort, read-only capacity check including other protecting leases.

    This is not an admission reservation: the regular controller makes the
    authoritative decision for each addition after release.
    """
    if not plan.acquire:
        return
    import copy
    leases, deployments = controller.ledger.status(virtual_expiry=True)
    removed = {lid for ids in plan.release.values() for lid in ids}
    retained_ids = {gid for lease in leases
                    if lease.state == LeaseState.ACTIVE and lease.id not in removed
                    for gid in lease.deployment_ids}
    desired = {d.id: copy.deepcopy(d) for d in deployments if d.id in retained_ids}
    additions = [r for r in requests if r.endpoint in plan.acquire]
    overlay = controller.ledger.plan_acquire(additions)
    desired.update(copy.deepcopy(overlay.deployments))
    placement = controller.backend.plan_on_idle_host(list(desired.values()))
    if not placement.ok:
        raise ValueError('target workload cannot fit alongside protected leases: ' + '; '.join(placement.errors))
