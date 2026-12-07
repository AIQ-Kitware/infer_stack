"""Campaign orchestration over the existing single-endpoint benchmark runner."""
from __future__ import annotations

import shlex
import uuid
from pathlib import Path
from types import SimpleNamespace

from .._log import logger
from .._terminal import print_artifact_path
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
    live_announced = False

    def publish(row):
        nonlocal live_announced
        live = publisher.record(row)
        if live is not None and not live_announced:
            print_artifact_path('Live report', live)
            live_announced = True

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
    print(f'Benchmark {suite_name} / {run_id}', flush=True)
    print_artifact_path('Append-only ledger', path)
    try:
        with cancellation_signals():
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
                                    on_record=publish)
                planned.append((case, preview, meta, base, event))
            for case, preview, meta, base, event in planned:
                logger.info('Case {} ({}) {}', case.profile, case.case_id[:12], case.endpoint.alias)
                resolved = campaign.resolved_options(case.endpoint)
                # Show the same allowlisted serving knobs as the archived plan
                # before admission, so a wrong experimental recipe is visible.
                import json
                if resolved:
                    logger.info('Resolved serving options: {}', json.dumps(resolved, sort_keys=True))
                old = campaign.resume_records(previous, meta)
                if old:
                    reused.extend(old)
                    for row in old:
                        publish(row)
                    runner.emit(path, base, kind='case', status='reused',
                                reused_attempt_id=old[0]['attempt_id'], on_record=publish)
                    logger.info('Already completed in supplied results; reusing observations')
                    continue
                if not preview['compatible'] and skip_incompatible:
                    runner.emit(path, base, kind='case', status='skipped', reason=preview['reason'], on_record=publish)
                    logger.warning('Skipped {}: {}', case.profile, preview['reason'])
                    continue
                rows = [event]
                runner.emit(path, base, kind='case', status='running', on_record=publish)
                def observe(row):
                    rows.append(row)
                    publish(row)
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
                        # Only ledger-safe diagnostic summaries here. The runner
                        # logs private placement details locally at the source.
                        reasons = list(dict.fromkeys(r['reason'] for r in rows
                            if r.get('status') in ('failed', 'skipped') and r.get('reason')))
                        detail = '; '.join(reasons) or 'required trials or release did not complete'
                        logger.error('Benchmark case {} {}: {}', case.profile, status, detail)
                    runner.emit(path, base, kind='case', status=status, on_record=publish)
                except BaseException as exc:
                    # In particular, release failures must stop the campaign;
                    # do not blindly acquire the next model on a stranded GPU.
                    status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, RunCancelled)) else 'failed'
                    runner.emit(path, base, kind='case', status=status,
                                reason=type(exc).__name__, on_record=publish)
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
                                on_record=publish)
                    logger.error('Benchmark route cleanup incomplete ({}); inspect infer-stack routes', type(exc).__name__)
            state = 'Finished with failures' if failures else 'Finished'
    except (KeyboardInterrupt, RunCancelled):
        state = 'Interrupted'
        raise
    finally:
        try:
            records = bundle._dedup([*reused, *([r for r in ledger.read([path]) if r['run_id'] == run_id]
                                                   if Path(path).exists() else [])])
            if not report.has_measurements(records):
                # Failure/skip evidence is durable, but it is not a performance
                # result. Do not create or overwrite user-selected output paths.
                failures += 1
                logger.error('Benchmark produced no successful inference trials; '
                             'no performance report or archive written.')
                if records:
                    logger.info('Run {}: diagnostic records remain in {}. '
                                'Use `infer-stack benchmark export --run-id {} {}` to export them explicitly.',
                                run_id, path, run_id, shlex.quote(str(path)))
                else:
                    logger.warning('Run {}: no durable records were found in {}.', run_id, path)
            else:
                partial = state != 'Finished'
                final = publisher.finish(records, state=state)
                if final is not None:
                    print_artifact_path('Partial report' if partial else 'Report', final)
                    print_artifact_path('Report directory', Path(final).parent)
                else:
                    failures += 1
                    partial = True
                    if state == 'Finished':
                        state = 'Finished with failures'
                if archive is not None:
                    exported = bundle.write_archive(archive, records, plan=plan, state=state, run_id=run_id)
                    print_artifact_path('Partial archive' if partial else 'Archive', exported)
                if partial:
                    logger.error('Benchmark {}; partial measurements retained in {}.', state.lower(), path)
        except Exception as exc:
            failures += 1
            logger.error('Unable to finish benchmark export ({}); ledger remains at {}', type(exc).__name__, path)
    return 1 if failures else 0
