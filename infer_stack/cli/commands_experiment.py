"""Thin command registrations for opt-in research, not serving configuration.

Experiment implementations are imported only in the invoked command. Do not
use production path overrides, controller state, or benchmark export hooks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import kwconf as kw


def _authorization(env):
    if env:
        key = os.environ.get(env)
        if not key:
            raise ValueError('selected API key environment variable is unset or empty')
        return 'Bearer ' + key
    return None


class _TraceOutputOptions(kw.Config):
    output = kw.Value(None, type=str, help='Private trace root, separate from serving data.')
    max_storage_mib = kw.Value(2048, type=int, help='Maximum retained request/SSE MiB at this root; metadata is extra.')


class ReplayRecordCLI(_TraceOutputOptions):
    """Record private Chat Completions and Messages traces on a loopback-only endpoint."""
    __command__ = 'record'
    upstream = kw.Value(None, type=str, required=True, help='Explicit existing upstream /v1 base URL.')
    port = kw.Value(14043, type=int, help='Loopback listen port (0 selects a free port).')
    keep = kw.Value('interesting', type=str, choices=['interesting', 'all'],
                    help='Retain failures, length stops and flagged repetition, or all generation requests.')
    api_key_env = kw.Value(None, type=str, help='Override upstream Bearer auth; otherwise forward incoming Authorization or x-api-key.')
    timeout = kw.Value(3600, type=int, help='Upstream read timeout, seconds.')
    label = kw.Value(None, type=str, help='Optional private endpoint/build/experiment label.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from .._log import configure_logging
        from .._terminal import print_artifact_path
        from ..experimental.replay.recorder import make_recorder
        from ..experimental.replay.store import TraceStore, default_root
        from ..experimental.replay.transport import ChatEndpoint

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        root = Path(config.output).expanduser() if config.output else default_root() / 'captures'
        try:
            if not config.upstream:
                raise ValueError('provide --upstream explicitly')
            endpoint = ChatEndpoint(config.upstream, _authorization(config.api_key_env), config.timeout)
            with TraceStore(root, max_bytes=config.max_storage_mib * 2**20) as store:
                with make_recorder(endpoint, store, port=config.port,
                                   keep=config.keep, label=config.label) as server:
                    logger.warning('Private traces include complete prompts, tool results and model outputs. Use only on a trusted host.')
                    print_artifact_path('Private captures', root)
                    print(f'http://127.0.0.1:{server.server_port}/v1', flush=True)
                    try:
                        server.serve_forever()
                    except KeyboardInterrupt:
                        pass
        except (OSError, ValueError) as exc:
            logger.error('Replay recorder could not start ({})', type(exc).__name__)
            raise SystemExit(1) from None
        return 0


class ReplayInspectCLI(kw.Config):
    """Inspect content-free metrics for private captures or replay trials."""
    __command__ = 'inspect'
    path = kw.Value(None, position=1, type=str, help='Capture/trial directory or a parent directory.')
    json = kw.Value(False, isflag=True, help='Machine-readable metrics only; no prompts or outputs.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from .._log import configure_logging
        from ..experimental.replay.store import default_root, inspect_traces

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        root = Path(config.path).expanduser() if config.path else default_root() / 'captures'
        try:
            rows = inspect_traces(root)
            if config.json:
                print(json.dumps(rows, indent=2))
            else:
                for row in rows:
                    m = row.get('metrics', {})
                    r = m.get('reasoning_repetition', {})
                    print(f"{row['case']} {row['status']} capture={row.get('capture_status')} stop={m.get('finish_reason')} "
                          f"reasoning_tok={m.get('reasoning_tokens')} "
                          f"repeat={r.get('max_repeated_trigram_fraction')} "
                          f"flag={r.get('repetition_flag')} calls={m.get('well_formed_offered_tool_calls')}")
                print(f'{len(rows)} private traces')
        except (OSError, ValueError, KeyError) as exc:
            logger.error('Replay inspect failed ({})', type(exc).__name__)
            raise SystemExit(1) from None
        return 0


class ReplayPromptCLI(kw.Config):
    """Show actual captured system/developer instructions; private content."""
    __command__ = 'prompt'
    path = kw.Value(None, position=1, type=str, help='Raw request, case or capture root (latest request by default).')
    all_messages = kw.Value(False, isflag=True, help='Include all messages and their metadata, including private history.')
    tools = kw.Value(False, isflag=True, help='Include complete tool definitions.')
    summary = kw.Value(False, isflag=True, help='Show JSON request sizes and parameters rather than prompt text.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from .._log import configure_logging
        from ..experimental.replay import prompts
        from ..experimental.replay.store import default_root

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        try:
            path, raw, payload = prompts.read_request(config.path or default_root() / 'captures')
            logger.info('Reading private request {}', path)
            if config.summary:
                print(json.dumps(prompts.summary(raw, payload), indent=2, ensure_ascii=False))
            else:
                print(prompts.render_prompt(payload, all_messages=config.all_messages, tools=config.tools), end='')
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.error('Prompt inspection failed ({})', type(exc).__name__)
            raise SystemExit(1) from None
        return 0


class ReplayCompareCLI(kw.Config):
    """Compare captured request sizes, parameters and optionally prompt text."""
    __command__ = 'compare'
    left = kw.Value(None, position=1, type=str, required=True, help='Left request or capture directory.')
    right = kw.Value(None, position=2, type=str, required=True, help='Right request or capture directory.')
    diff = kw.Value(False, isflag=True, help='Print a unified diff of private system/developer instructions.')
    all_messages = kw.Value(False, isflag=True, help='Include all message history in the diff.')
    tools = kw.Value(False, isflag=True, help='Include complete tool definitions in the diff.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from .._log import configure_logging
        from ..experimental.replay import prompts

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        try:
            if not config.left or not config.right:
                raise ValueError('provide both requests')
            if (config.all_messages or config.tools) and not config.diff:
                raise ValueError('--all-messages and --tools require --diff')
            a, raw_a, pa = prompts.read_request(config.left)
            b, raw_b, pb = prompts.read_request(config.right)
            logger.info('Comparing private requests {} and {}', a, b)
            print(json.dumps({'left': prompts.summary(raw_a, pa), 'right': prompts.summary(raw_b, pb)},
                             indent=2, ensure_ascii=False))
            if config.diff:
                print(prompts.compare(pa, pb, all_messages=config.all_messages, tools=config.tools), end='')
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.error('Prompt comparison failed ({})', type(exc).__name__)
            raise SystemExit(1) from None
        return 0


class ReplayRunCLI(_TraceOutputOptions):
    """Replay captured requests against an explicitly selected running endpoint."""
    __command__ = 'run'
    cases = kw.Value([], nargs='+', position=1, type=str,
                     help='Capture directories or raw request JSON files.')
    protocol = kw.Value(None, type=str, choices=['chat', 'messages'],
                        help='Native protocol for raw JSON (default chat); recorded cases retain their route.')
    base_url = kw.Value(None, type=str,
                        help='Explicit target /v1 URL (required except for --plan-only).')
    model = kw.Value(None, type=str, help='Override model alias for every trial; defaults to recorded alias.')
    matrix = kw.Value(None, type=str, help='YAML/JSON sampler and prompt variant mapping; defaults to unchanged baseline.')
    plan_only = kw.Value(False, isflag=True, help='Validate and print per-trial request summaries without sending or storing anything.')
    seeds = kw.Value(None, type=str, help='Comma-separated paired sampler seeds. Default: retain recorded seed or omission.')
    max_tokens = kw.Value(None, type=int, help='Optional common output cap across all trials (not a loop mitigation).')
    expect_tool = kw.Value(None, type=str, help='Optional expected offered tool name (not argument/semantic validation).')
    api_key_env = kw.Value(None, type=str, help='Bearer key environment variable; default no auth.')
    timeout = kw.Value(3600, type=int, help='Upstream read timeout, seconds.')
    label = kw.Value(None, type=str, help='Optional private model revision, backend build or run label.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        import yaml

        from .._log import configure_logging
        from .._terminal import print_artifact_path
        from ..experimental.replay import runner
        from ..experimental.replay.store import TraceStore, default_root
        from ..experimental.replay.transport import ChatEndpoint

        config = cls.cli(argv=argv, data=kwargs)
        logger = configure_logging()
        try:
            if not config.cases or (not config.plan_only and not config.base_url):
                raise ValueError('provide cases and --base-url explicitly (unless --plan-only)')
            variants = runner.load_variants(yaml.safe_load(Path(config.matrix).expanduser().read_text())
                                            if config.matrix else {'variants': {'baseline': {}}})
            seeds = None if config.seeds is None else [int(x) for x in config.seeds.split(',')]
            if seeds is not None and (not seeds or len(set(seeds)) != len(seeds)):
                raise ValueError('paired seeds must be distinct')
            root = Path(config.output).expanduser() if config.output else default_root() / 'runs'
            sources = runner.load_sources(config.cases, protocol=config.protocol)
            def trials():
                return runner.plan_trials(sources, variants, seeds=seeds,
                                          model=config.model, max_tokens=config.max_tokens)
            if config.plan_only:
                from ..experimental.replay import prompts
                from ..experimental.replay.stream import payload_from_bytes
                rows = [{'source_request_sha256': t.source_sha256, 'variant': t.variant,
                         'seed_override': t.seed, 'request_route': t.route.path,
                         'request': prompts.summary(t.body, payload_from_bytes(t.body))} for t in trials()]
                print(json.dumps(rows, indent=2, ensure_ascii=False))
                return 0
            endpoint = ChatEndpoint(config.base_url, _authorization(config.api_key_env), config.timeout)
            # Validate before touching the endpoint; lazily generate one trial at a time.
            for _ in trials():
                pass
            with TraceStore(root, max_bytes=config.max_storage_mib * 2**20) as store:
                run, report = runner.run_trials(
                    endpoint, store, trials(), label=config.label,
                    expected_tool=config.expect_tool,
                    on_start=lambda path: print_artifact_path('Private replay run', path),
                    on_trial=lambda i, t: logger.info('Replay trial {} (case {})', i, t.source_sha256[:12]))
            print(json.dumps(report['summary'] if len(report['per_source']) <= 1 else
                             {'per_source': report['per_source'], 'pooled': report['summary']}, indent=2))
            print_artifact_path('Replay report', run / 'report.json')
            if report['status'] != 'complete':
                logger.error('Replay experiment incomplete ({})', report['stopped'] or 'failed observations')
                raise SystemExit(1)
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
            logger.error('Replay run failed ({})', type(exc).__name__)
            raise SystemExit(1) from None
        return 0


class ReplayModalCLI(kw.ModalCLI):
    """Capture and replay private agent generations; compare reasoning behavior."""
    __command__ = 'replay'
    record = ReplayRecordCLI
    inspect = ReplayInspectCLI
    prompt = ReplayPromptCLI
    compare = ReplayCompareCLI
    run = ReplayRunCLI


class ExperimentModalCLI(kw.ModalCLI):
    """Explicit opt-in research tools, separate from serving and benchmarks."""
    __command__ = 'experiment'
    replay = ReplayModalCLI
