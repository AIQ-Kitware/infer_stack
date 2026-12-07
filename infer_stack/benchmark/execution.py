"""Campaign orchestration over the existing single-endpoint benchmark runner."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

from . import bundle, campaign, ledger, report, runner


def execute(controller, config, cases, options, image, *, campaign_id, suite_name,
            scope_id, devices, inventory, host, path, destination, run_id,
            archive, previous, descriptor_for, allowed_gpus, skip_display,
            skip_incompatible=False, plan_only=False):
    from ..leasing.profile import catalog_sources
    from .._run_lifecycle import RunCancelled, cancellation_signals

    # The image payload and original local path are deliberately not exported.
    public_options = {k: v for k, v in options.items() if k != 'image'}
    public_options['image'] = image.metadata() if image else None
    previews = [campaign.placement_preview(case, inventory, allowed_gpus=allowed_gpus,
                                           skip_display=skip_display) for case in cases]
    plan = {'schema': campaign.SCHEMA, 'name': suite_name, 'campaign_id': campaign_id,
            'host': host, 'scope_id': scope_id, 'scope_devices': devices,
            'workload_options': public_options,
            'cases': [{**case.public(), 'placement_preview': preview}
                      for case, preview in zip(cases, previews)]}
    if plan_only:
        import json
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    publisher = report.LiveReport(destination, run_id, enabled=not config.final_report_only)
    failures = 0
    state = 'Aborted'
    reused = []
    # Capture the invocation's catalog once; the backend catalog is replaced
    # by the recovery union during admission. Never derive the next input
    # from that moving target.
    invocation = controller.invocation_profile()
    sources = list((invocation or {}).get('catalogs') or [])
    if not sources:
        sources = catalog_sources(controller.backend.catalog)
    planned = []
    temporary_aliases = set()
    print(f'Benchmark {suite_name} / {run_id}\nAppend-only ledger: {path}\nReport directory: {destination}', flush=True)
    try:
        with cancellation_signals():
            live = publisher.start()
            if live is not None:
                print(f'Live report: {live}', flush=True)
            # Record intended coverage before attempting any acquisition. A
            # cancelled run still says which later cases were never attempted.
            for case, preview in zip(cases, previews):
                meta = {'campaign_id': campaign_id, 'campaign_name': suite_name,
                        'case_id': case.case_id, 'resolved_id': case.resolved_id,
                        'scope_id': scope_id, 'scope_devices': devices,
                        'profile': case.profile, 'overrides': campaign.public_edits(case.changes),
                        'attempt_id': uuid.uuid4().hex, 'workload_options': public_options}
                base = {**meta, **runner.record_base(run_id, case.endpoint.alias, host, {})}
                event = runner.emit(path, base, kind='case', status='planned',
                                    placement_preview=preview, requested_configuration=case.public(),
                                    on_record=publisher.record)
                planned.append((case, preview, meta, base, event))
            for case, preview, meta, base, event in planned:
                print(f'Case {case.profile} ({case.case_id[:12]}) {case.endpoint.alias}', flush=True)
                old = campaign.resume_records(previous, meta)
                if old:
                    reused.extend(old)
                    for row in old:
                        publisher.record(row)
                    runner.emit(path, base, kind='case', status='reused',
                                reused_attempt_id=old[0]['attempt_id'], on_record=publisher.record)
                    print('  already completed in supplied results; reusing observations', flush=True)
                    continue
                if not preview['compatible'] and skip_incompatible:
                    runner.emit(path, base, kind='case', status='skipped', reason=preview['reason'], on_record=publisher.record)
                    continue
                rows = [event]
                runner.emit(path, base, kind='case', status='running', on_record=publisher.record)
                def observe(row):
                    rows.append(row)
                    publisher.record(row)
                runtime_config = SimpleNamespace(timeout=options['timeout'], base_url=config.base_url,
                                                 api_key_env=config.api_key_env, allowed_gpus=config.allowed_gpus)
                case_sources = None
                if case.fragment is not None:
                    # Inline definitions or derived variants are admitted only
                    # through a normal catalog snapshot and lease transaction.
                    # Avoid two definitions of the same alias in the input union.
                    case_sources = [*sources, case.fragment]
                    if case.endpoint.alias.startswith('bench-'):
                        temporary_aliases.add(case.endpoint.alias)
                try:
                    count = runner.benchmark_endpoint(
                        controller, case.endpoint, runtime_config, path, run_id, host,
                        descriptor_for=descriptor_for, contexts=options['contexts'], repeats=options['repeats'],
                        generation_tokens=options['generation_tokens'], request_timeout=options['request_timeout'],
                        effort=options['effort'], on_record=observe, image=image,
                        compare_vision=options['modalities'] == ['text', 'image'],
                        catalog_sources=case_sources, record_metadata=meta)
                    status = campaign.case_status(rows, count)
                    if status != 'ok':
                        failures += 1
                    runner.emit(path, base, kind='case', status=status, on_record=publisher.record)
                except BaseException as exc:
                    # In particular, release failures must stop the campaign;
                    # do not blindly acquire the next model on a stranded GPU.
                    status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, RunCancelled)) else 'failed'
                    runner.emit(path, base, kind='case', status=status,
                                reason=type(exc).__name__, on_record=publisher.record)
                    raise
            # Scope pruning to the content-addressed aliases used by this run.
            # Controller rechecks liveness/current catalog under its publication
            # lock; unrelated clients and preexisting named routes are untouched.
            if temporary_aliases:
                from ..leasing.routes import RoutePlan
                try:
                    candidates = temporary_aliases & set(controller.plan_route_prune().dropped)
                    if candidates:
                        _, cleanup = controller.commit_route_prune(RoutePlan(dropped=sorted(candidates)))
                        if cleanup.publication_pending:
                            raise RuntimeError('route publication pending')
                except Exception as exc:
                    failures += 1
                    runner.emit(path, runner.record_base(run_id, 'benchmark-campaign', host, {}),
                                kind='cleanup', status='failed', reason=type(exc).__name__,
                                on_record=publisher.record)
                    print('Benchmark route cleanup incomplete; inspect infer-stack routes', file=sys.stderr)
            state = 'Finished with failures' if failures else 'Finished'
    except (KeyboardInterrupt, RunCancelled):
        state = 'Interrupted'
        raise
    finally:
        try:
            records = bundle._dedup([*reused, *([r for r in ledger.read([path]) if r['run_id'] == run_id]
                                                   if Path(path).exists() else [])])
            final = publisher.finish(records, state=state)
            if final is not None:
                print(f'Report: {final}', flush=True)
            else:
                failures += 1
            if archive is not None:
                print(f'Archive: {bundle.write_archive(archive, records, plan=plan, state=state, run_id=run_id)}', flush=True)
        except Exception as exc:
            failures += 1
            print(f'Unable to finish benchmark export ({type(exc).__name__}); ledger remains at {path}', file=sys.stderr, flush=True)
    return 1 if failures else 0
