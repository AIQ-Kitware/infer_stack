"""Switch a named standing workload without disturbing other lease owners."""
from __future__ import annotations

import contextlib
import json
import sys
from dataclasses import asdict

import kwconf as kw

from .commands_leasing import _ApprovalMixin, _open_controller, _requests_catalog, _resolve
from ..leasing import ComposeBackend, LeaseState
from ..leasing import breeze
from ..leasing.workload import owner_for, snapshot, switch_workload, preflight_workload


class _WorkloadCommon(_ApprovalMixin):
    slot = kw.Value('default', type=str, help='Standing workload slot (lease owner namespace).')


@contextlib.contextmanager
def _switch_lock(controller):
    # Separate from the controller publication lock: normal lease operations
    # can run while a newly acquired engine loads. Local SQLite only.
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


def _active(controller, owner):
    leases, _ = controller.ledger.status(virtual_expiry=True)
    return {le.id: le.endpoints for le in leases
            if le.owner == owner and le.state == LeaseState.ACTIVE}


def _change(config, names):
    controller = _open_controller(config, interactive=False)
    if not isinstance(controller.backend, ComposeBackend):
        raise SystemExit('workload switching currently requires the local Compose backend')
    try:
        owner = owner_for(config.slot)
        with _switch_lock(controller):
            requests = _resolve(_requests_catalog(controller, config), names) if names else []
            for req in requests:
                if req.engine == breeze.ENGINE:
                    breeze.check_assets(req)
            plan = snapshot(controller, owner, requests)
            preflight_workload(controller, owner, requests, plan)
            print(json.dumps(asdict(plan), indent=2), flush=True)
            if config.dry_run:
                return 0
            if plan.release and not config.yes and sys.stdout.isatty():
                if input('Release listed leases and switch workload? [y/N] ').strip().lower() not in ('y', 'yes'):
                    return 1
            final = switch_workload(controller, owner, requests, plan,
                                    timeout=config.timeout, interval=config.interval)
            print(f'workload {config.slot}: ' + (', '.join(final.keep) or '(empty)'))
            speech = next((req for req in requests if req.engine == breeze.ENGINE), None)
            if speech is not None:
                rt = breeze.runtime_settings(speech.spec['runtime'])
                print(f"  speech: {breeze.base_url(rt)} model={rt['model_alias']}")
        return 0
    except Exception as ex:
        print(f'workload switch failed: {ex}', file=sys.stderr)
        print('Inspect `infer-stack workload status` and `infer-stack leases`; retry from the actual state.', file=sys.stderr)
        return 2


class WorkloadSwitchCLI(_WorkloadCommon):
    """Replace one standing workload with a catalog bundle or endpoint list."""
    __command__ = 'switch'
    names = kw.Value([], position=1, nargs='*', type=str, help='Catalog bundle(s) or endpoint(s).')
    dry_run = kw.Value(False, isflag=True, help='Preview lease changes without mutating the ledger.')
    timeout = kw.Value(1800, type=float, help='Readiness timeout per acquired endpoint (seconds).')
    interval = kw.Value(5, type=float, help='Readiness polling interval (seconds).')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        from .commands_leasing import _collect_names
        names = _collect_names(config.names)
        if not names:
            raise SystemExit('specify at least one catalog endpoint or bundle')
        return _change(config, names)


class WorkloadClearCLI(_WorkloadCommon):
    """Release only the standing leases belonging to this workload slot."""
    __command__ = 'clear'
    dry_run = kw.Value(False, isflag=True)
    timeout = kw.Value(1800, type=float)
    interval = kw.Value(5, type=float)

    @classmethod
    def main(cls, argv=True, **kwargs):
        return _change(cls.cli(argv=argv, data=kwargs), [])


class WorkloadStatusCLI(_WorkloadCommon):
    """Show active leases owned by the named standing workload."""
    __command__ = 'status'

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config)
        print(json.dumps(_active(controller, owner_for(config.slot)), indent=2))
        return 0


class WorkloadModalCLI(kw.ModalCLI):
    __command__ = 'workload'
    switch = WorkloadSwitchCLI
    clear = WorkloadClearCLI
    status = WorkloadStatusCLI
