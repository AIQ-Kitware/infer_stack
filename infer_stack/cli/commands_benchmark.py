"""Benchmark managed endpoints using the ordinary local lease lifecycle."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import kwconf as kw

from ..paths import data_root
from .commands_leasing import (_LeasingCommonMixin, _collect_names, _descriptor_for,
                               _open_controller, _requests_catalog, _catalog_path,
                               _parse_gpus, _resolve_skip_display)
from .context import _apply_path_overrides
from .options import _PathOverridesMixin


def _default_results():
    return data_root() / 'benchmark' / 'observations.jsonl'



class BenchmarkRunCLI(_LeasingCommonMixin):
    """Lease, benchmark and release selected endpoints serially on this host.

    Run `infer-stack catalog endpoint list` to discover available endpoint names.
    """

    __command__ = 'run'
    __repeatable_list_options__ = ('fields', 'resume')
    names = kw.Value([], nargs='*', position=1, type=str,
                     help='Endpoint aliases, bundles, or quoted glob patterns. '
                          'See `infer-stack catalog endpoint list` for available endpoints.')
    endpoints = kw.Value(None, type=str,
                         help='Optional comma-separated endpoint aliases or glob patterns. '
                              'See `infer-stack catalog endpoint list`.')
    catalog = kw.Value(None, type=str, help='Path to catalog.yaml.')
    base_url = kw.Value('http://127.0.0.1:14042/v1', type=str)
    api_key_env = kw.Value('LITELLM_MASTER_KEY', type=str)
    contexts = kw.Value(None, type=str,
                        help='Comma-separated target prompt token counts (approximate).')
    generation_tokens = kw.Value(None, type=int, help='Maximum generated tokens per trial.')
    image = kw.Value(None, type=str, help='Use a local PNG, JPEG or WebP for image requests (also with --compare-vision).')
    vision = kw.Value(False, isflag=True, help='Benchmark with a reproducible synthetic image.')
    compare_vision = kw.Value(False, isflag=True,
                              help='Compare text-only and image workloads on the same leased endpoint. '
                                   'Uses a synthetic image unless --image is supplied.')
    vision_size = kw.Value(None, type=int, help='Synthetic --vision or --compare-vision square image side (32-2048 pixels).')
    repeats = kw.Value(None, type=int, help='Repetitions of each context and prefix workload.')
    timeout = kw.Value(None, type=float, help='Seconds to wait for endpoint readiness.')
    request_timeout = kw.Value(None, type=float, help='Seconds per inference request.')
    effort = kw.Value(None, type=str, help='Optional explicit reasoning_effort; otherwise the endpoint default.')
    results = kw.Value(None, type=str, help='Append-only JSONL path; defaults to the infer-stack data directory.')
    output = kw.Value(None, type=str, help='Performance report directory, created only after a successful trial; defaults to a unique per-run directory.')
    suite = kw.Value(None, type=str, help='Built-in long-context workload or a trusted YAML suite file.')
    fields = kw.Value([], nargs='+', type=str, alias=['set'],
                      help='Transient dotted KEY=VALUE overrides. Supply multiple assignments together or repeat --set.')
    plan_only = kw.Value(False, isflag=True, help='Print resolved cases and static placement preview; do not acquire.')
    resume = kw.Value([], nargs='+', type=str, help='Prior ZIP/JSONL results; reuse complete cases on the same identified host/GPU scope.')
    archive = kw.Value(None, type=str, help='ZIP output path (default: results.zip in the report directory).')
    export_archive = kw.Value(True, isflag=True, help='Write portable result ZIP when measurements exist; use --no-export-archive to disable.')
    final_report_only = kw.Value(False, isflag=True, help='Write the report only when the sweep ends; still log each result.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..benchmark import bundle, campaign, execution, hardware
        from ..leasing import Catalog, ComposeBackend
        from ..leasing.profile import CatalogUnion
        from .remote import server_url
        import os
        import yaml

        from .._log import configure_logging

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        _apply_path_overrides(config)
        if server_url(config):
            logger.error('Benchmark run: execute on the local Compose inference host, not a remote control client')
            raise SystemExit(1)
        try:
            if config.compare_vision and config.vision:
                raise ValueError('--compare-vision already includes a vision workload; omit --vision')
            if config.vision and config.image is not None:
                raise ValueError('choose --vision or --image, not both')
            names = _collect_names(config.names) + _collect_names(config.endpoints)
            changes = campaign.parse_edits(config.fields)
            cli_options = {k: getattr(config, k) for k in
                           ('generation_tokens', 'repeats', 'timeout', 'request_timeout', 'effort', 'image')
                           if getattr(config, k) is not None}
            if config.contexts is not None:
                cli_options['contexts'] = [int(x) for x in _collect_names(config.contexts)]
            if config.vision_size is not None:
                cli_options['image_size'] = config.vision_size
            if config.compare_vision:
                cli_options['modalities'] = ['text', 'image']
            elif config.vision or config.image is not None:
                cli_options['modalities'] = ['image']
            portable = bool(config.suite and config.suite != 'long-context')
            inline = None
            skip_incompatible = False
            if portable:
                if names or changes or cli_options:
                    raise ValueError('a YAML suite defines its endpoints and workload; pass only local execution/output flags')
                spec = campaign.read_suite(config.suite)
                entries, suite_name = spec['endpoints'], spec['name']
                execution_options = campaign.mapping(spec.get('execution', {}),
                    {'timeout', 'request_timeout', 'incompatible_hardware'}, 'execution')
                policy = execution_options.get('incompatible_hardware', 'skip')
                if policy not in ('skip', 'fail'):
                    raise ValueError('incompatible_hardware must be skip or fail')
                skip_incompatible = policy == 'skip'
                options = dict(campaign.mapping(spec.get('workload', {}), None, 'workload'))
                # The suite currently supports the existing synthetic code
                # review workload and all three prefix phases, not arbitrary code.
                if options.pop('type', 'synthetic-code-review-v1') != 'synthetic-code-review-v1':
                    raise ValueError('unsupported workload type')
                if options.pop('prefix_reuse', True) is not True:
                    raise ValueError('suite v1 requires the three prefix reuse phases')
                options.update({k: v for k, v in execution_options.items() if k != 'incompatible_hardware'})
                options = campaign.workload_options(options)
                image = campaign.make_image(options, Path(config.suite).expanduser().parent)
                inline = Catalog.from_dict(spec['catalog']) if 'catalog' in spec else None
                intent = spec
            else:
                if not names:
                    raise ValueError('give endpoint aliases, bundles, quoted globs, or --suite FILE')
                entries = [{'profile': n, 'set': changes} for n in names]
                suite_name = config.suite or 'ad-hoc'
                defaults = {'contexts': campaign.LONG_CONTEXTS, 'generation_tokens': 256,
                            'timeout': 7200, 'request_timeout': 3600} if config.suite else {}
                options = campaign.workload_options({**defaults, **cli_options})
                image = campaign.make_image(options)
                intent = {'schema': campaign.SCHEMA, 'name': suite_name, 'endpoints': entries}
            # Bind the actual image bytes and normalized workload to the
            # campaign identity, not the machine's local image path.
            public_options = {k: v for k, v in options.items() if k != 'image'}
            public_options['image'] = image.metadata() if image else None
            campaign_id = campaign.digest({'intent': intent, 'workload': public_options})
            controller = _open_controller(config)
            if not isinstance(controller.backend, ComposeBackend):
                raise ValueError('benchmark run currently requires a local Compose backend')
            if not controller.backend.litellm:
                raise ValueError('benchmark run currently requires the LiteLLM gateway')
            if inline is not None:
                catalog = inline
            elif _catalog_path(config).exists() or config.catalog or os.environ.get('INFER_STACK_CATALOG', '').strip():
                catalog = _requests_catalog(controller, config)
            else:
                # A clean host can benchmark bundled recipes without first
                # importing anything into a user catalog.
                catalog = controller.backend.catalog
                if not isinstance(catalog, (Catalog, CatalogUnion)):
                    catalog = None
            inventory = controller.backend.inventory
            allowed = _parse_gpus(config.allowed_gpus)
            skip_display = _resolve_skip_display(config)
            # Discovery must see only locally permitted GPUs, but preview and
            # telemetry continue to see the complete inventory.
            selected = dict(inventory)
            if allowed is not None:
                selected['gpus'] = [g for g in inventory.get('gpus', []) if g['index'] in allowed]
                selected['gpu_count'] = len(selected['gpus'])
            cases = campaign.compile_cases(catalog, selected, entries, campaign_id=campaign_id,
                                           portable=portable, reserve_display_gpu=skip_display)
            host = hardware.host_facts()
            scope_id, devices = campaign.scope(host, inventory, allowed, skip_display)
            previous = bundle.read_records(config.resume) if config.resume else []
            path = Path(config.results).expanduser() if config.results else _default_results()
            run_id = uuid.uuid4().hex
            destination = Path(config.output).expanduser() if config.output else path.parent / 'reports' / run_id
            archive = Path(config.archive).expanduser() if config.archive else destination / 'results.zip'
            if not config.export_archive:
                if config.archive:
                    raise ValueError('--archive conflicts with --no-export-archive')
                archive = None
            if archive is not None and (archive.suffix.lower() != '.zip' or archive.resolve() == path.resolve()):
                raise ValueError('archive must be a .zip path distinct from the ledger')
            if archive is not None and any(archive.resolve() == Path(p).expanduser().resolve() for p in config.resume):
                raise ValueError('archive must not overwrite a resume input')
        except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
            logger.error('Benchmark run: {}', exc)
            raise SystemExit(1) from None
        result = execution.execute(
            controller, config, cases, options, image, campaign_id=campaign_id, suite_name=suite_name,
            scope_id=scope_id, devices=devices, inventory=inventory, host=host, path=path,
            destination=destination, run_id=run_id, archive=archive, previous=previous,
            descriptor_for=_descriptor_for, allowed_gpus=allowed, skip_display=skip_display,
            skip_incompatible=skip_incompatible, plan_only=config.plan_only)
        # Explicitly terminate on operational failure, independent of modal
        # dispatch's return-value handling. Execution has logged diagnostics.
        if result:
            raise SystemExit(result)
        return 0


class BenchmarkReportCLI(_PathOverridesMixin):
    """Render a report offline from JSONL ledgers and/or result ZIPs."""

    __command__ = 'report'
    files = kw.Value([], nargs='*', position=1, type=str, help='JSONL ledgers or ZIP result archives; defaults to this host ledger.')
    output = kw.Value(None, type=str, help='Report directory; defaults to benchmark/reports/combined.')
    run_id = kw.Value(None, type=str, help='Optional run ID filter.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..benchmark import bundle, report
        from .._terminal import print_artifact_path
        from .._log import configure_logging

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        _apply_path_overrides(config)
        paths = [Path(p).expanduser() for p in config.files] or [_default_results()]
        destination = Path(config.output).expanduser() if config.output else _default_results().parent / 'reports' / 'combined'
        try:
            records = bundle.read_records(paths)
            if config.run_id:
                records = [r for r in records if r['run_id'] == config.run_id]
            result = report.write_report(records, destination)
            print_artifact_path('Report', result, suffix=f' ({len(records)} unique observations)')
            print_artifact_path('Report directory', Path(result).parent)
        except (OSError, ValueError, KeyError) as exc:
            logger.error('Benchmark report: {}', exc)
            raise SystemExit(1) from None
        return 0


class BenchmarkExportCLI(_PathOverridesMixin):
    """Package existing durable results, including interrupted/older runs."""
    __command__ = 'export'
    files = kw.Value([], nargs='*', position=1, type=str, help='JSONL or ZIP inputs; defaults to the local ledger.')
    run_id = kw.Value(None, type=str, help='Optional run ID filter.')
    output = kw.Value(None, type=str, help='Destination .zip file; default is a unique export path.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..benchmark import bundle
        from .._terminal import print_artifact_path
        from .._log import configure_logging

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        _apply_path_overrides(config)
        paths = [Path(p).expanduser() for p in config.files] or [_default_results()]
        destination = Path(config.output).expanduser() if config.output else _default_results().parent / 'exports' / (uuid.uuid4().hex + '.zip')
        try:
            if destination.suffix.lower() != '.zip' or any(destination.resolve() == p.resolve() for p in paths):
                raise ValueError('output must be a .zip distinct from all inputs')
            records = bundle.read_records(paths)
            if config.run_id:
                records = [r for r in records if r['run_id'] == config.run_id]
            if not records:
                raise ValueError('no matching observations')
            result = bundle.write_archive(destination, records, run_id=config.run_id)
            print_artifact_path('Archive', result)
        except (OSError, ValueError, KeyError) as exc:
            logger.error('Benchmark export: {}', exc)
            raise SystemExit(1) from None
        return 0


class BenchmarkCampaignStatusCLI(_PathOverridesMixin):
    """Inspect case coverage, attempts and missing work from collected results."""
    __command__ = 'status'
    files = kw.Value([], nargs='*', position=1, type=str, help='JSONL or ZIP inputs; defaults to the local ledger.')
    campaign_id = kw.Value(None, type=str, help='Optional campaign ID (or unique prefix).')
    json = kw.Value(False, isflag=True, help='Machine-readable coverage.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..benchmark import bundle, campaign
        from .._log import configure_logging

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        _apply_path_overrides(config)
        try:
            records = bundle.read_records(config.files or [_default_results()])
            rows = campaign.coverage(records)
            if config.campaign_id:
                rows = [r for r in rows if r['campaign_id'].startswith(config.campaign_id)]
                if len({r['campaign_id'] for r in rows}) > 1:
                    raise ValueError('ambiguous campaign ID prefix')
            if config.json:
                print(json.dumps(rows, sort_keys=True, indent=2))
            else:
                for row in rows:
                    print(f"{row['campaign_id'][:12]} {row['case_id'][:12]} {row['host']} "
                          f"{row['profile']} {row['status']} ({row['attempts']} attempts, "
                          f"{row['successful_attempts']} successful) "
                          + json.dumps(row['overrides'], sort_keys=True))
                print(f'{len(rows)} case/host/GPU-scope entries; hosts without submitted plans are not inferred.')
        except (OSError, ValueError, KeyError) as exc:
            logger.error('Benchmark campaign status: {}', exc)
            raise SystemExit(1) from None
        return 0


class BenchmarkCampaignCLI(kw.ModalCLI):
    """Inspect a distributed benchmark campaign without a coordinator."""
    __command__ = 'campaign'
    status = BenchmarkCampaignStatusCLI


class BenchmarkModalCLI(kw.ModalCLI):
    """Measure inference configurations and compare historical observations."""

    __command__ = 'benchmark'
    run = BenchmarkRunCLI
    report = BenchmarkReportCLI
    export = BenchmarkExportCLI
    campaign = BenchmarkCampaignCLI
