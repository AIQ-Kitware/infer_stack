"""Paired trial planning and serial execution, independent of the CLI."""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .metrics import summarize
from .prompts import apply_edits, validate_edits
from .protocol import RequestRoute
from .store import SCHEMA, TraceStore, json_bytes, private_write, read_route
from .stream import payload_from_bytes
from .transport import ChatEndpoint, storage_error, stream_exchange

VARIANT_FIELDS = frozenset({
    'temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty',
    'frequency_penalty', 'repetition_penalty', 'repeat_penalty', 'repeat_last_n',
    'dry_multiplier', 'dry_base', 'dry_allowed_length', 'dry_penalty_last_n',
    'reasoning_effort', 'chat_template_kwargs', 'reasoning_budget',
    'thinking', 'output_config', 'system_append', 'system_replacements', 'tools_keep',
})


PROMPT_FIELDS = frozenset({'system_append', 'system_replacements', 'tools_keep'})
MESSAGES_FIELDS = PROMPT_FIELDS | {'temperature', 'top_p', 'top_k', 'thinking', 'output_config'}


def load_variants(doc):
    variants = doc.get('variants') if isinstance(doc, dict) else None
    if not isinstance(variants, dict) or not variants:
        raise ValueError('matrix must contain a nonempty variants mapping')
    for name, changes in variants.items():
        if not isinstance(name, str) or not name or not isinstance(changes, dict):
            raise ValueError('each variant requires a name and a mapping')
        if set(changes) - VARIANT_FIELDS:
            raise ValueError('matrix may only vary supported sampler, template and prompt fields')
        if 'chat_template_kwargs' in changes and not isinstance(changes['chat_template_kwargs'], dict):
            raise ValueError('chat_template_kwargs must be a mapping')
        validate_edits(changes)
        for field in ('thinking', 'output_config'):
            if field in changes and not isinstance(changes[field], dict):
                raise ValueError(f'{field} must be a mapping')
        json_bytes(changes)  # reject non-JSON/nonfinite YAML values
    return variants


def trial_payloads(original, variants, *, seeds=None, model=None, max_tokens=None, route=RequestRoute()):
    """Paired trials; preserve all fields not explicitly selected for changes."""
    variants = load_variants({'variants': variants})
    if original.get('stream') is not True:
        raise ValueError('replay requires a captured streaming request')
    if route.anthropic and seeds is not None:
        raise ValueError('native Messages does not expose a seed parameter; use engine-side Chat Completions captures')
    for changes in variants.values():
        if route.anthropic and set(changes) - MESSAGES_FIELDS:
            raise ValueError('selected variant contains fields outside the native Messages experiment allowlist')
        if not route.anthropic and set(changes) & {'thinking', 'output_config'}:
            raise ValueError('thinking/output_config variants require native Messages')
    if original.get('n', 1) != 1:
        raise ValueError('replay supports single-choice requests (n=1)')
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError('max_tokens must be positive')
    if 'max_tokens' in original and 'max_completion_tokens' in original and max_tokens is not None:
        raise ValueError('ambiguous captured output budget; remove ambiguity before overriding')
    # A baseline with no explicit seed keeps the original seed untouched.
    for seed in seeds if seeds is not None else [None]:
        for name, changes in variants.items():
            payload = copy.deepcopy(original)
            apply_edits(payload, changes, anthropic=route.anthropic)
            for field, value in changes.items():
                if field in PROMPT_FIELDS:
                    continue
                if field == 'chat_template_kwargs':
                    before = payload.get(field) or {}
                    if not isinstance(before, dict):
                        raise ValueError('captured chat_template_kwargs is not a mapping')
                    payload[field] = {**before, **value}
                else:
                    payload[field] = value
            if model is not None:
                payload['model'] = model
            if seed is not None:
                payload['seed'] = seed
            if max_tokens is not None:
                field = 'max_completion_tokens' if 'max_completion_tokens' in payload else 'max_tokens'
                payload[field] = max_tokens
            yield name, seed, payload


@dataclass(frozen=True)
class Trial:
    source_sha256: str
    variant: str
    seed: int | None
    body: bytes
    route: RequestRoute = field(default_factory=RequestRoute)


@dataclass(frozen=True)
class Source:
    body: bytes
    payload: dict
    route: RequestRoute


def plan_trials(sources, variants, *, seeds=None, model=None, max_tokens=None):
    """Yield paired requests. The unchanged baseline preserves original bytes."""
    for source in sources:
        # Existing Python callers may still supply (body, payload) pairs.
        if isinstance(source, Source):
            raw, original, route = source.body, source.payload, source.route
        else:
            raw, original = source
            route = RequestRoute()
        digest = hashlib.sha256(raw).hexdigest()
        for name, seed, payload in trial_payloads(original, variants, seeds=seeds,
                                                   model=model, max_tokens=max_tokens, route=route):
            body = raw if payload == original else json_bytes(payload)
            yield Trial(digest, name, seed, body, route)


def load_sources(paths, *, protocol=None):
    sources = []
    for case in paths:
        path = Path(case).expanduser()
        case_dir = path if path.is_dir() else (path.parent if path.name == 'request.json' else None)
        raw = (path / 'request.json' if path.is_dir() else path).read_bytes()
        payload = payload_from_bytes(raw)
        route = read_route(case_dir) if case_dir is not None else None
        if route is not None:
            if protocol is not None and route.anthropic != (protocol == 'messages'):
                raise ValueError('protocol conflicts with capture manifest; use original native protocol')
        elif protocol is not None:
            route = RequestRoute.for_protocol(protocol)
        else:
            if 'system' in payload or 'thinking' in payload or 'output_config' in payload or any(
                    isinstance(t, dict) and 'input_schema' in t for t in (payload.get('tools') or [])):
                raise ValueError('raw Messages request: select --protocol messages explicitly')
            route = RequestRoute()
        sources.append(Source(raw, payload, route))
    return sources


def run_trials(endpoint: ChatEndpoint, store: TraceStore, trials, *, label=None,
               expected_tool=None, on_start=None, on_trial=None):
    """Execute serially, stop on failed capture, and retain an honest report.

    No leases are acquired here. Do not execute generated tool calls. The
    caller explicitly chooses the running endpoint and owns its lifetime.
    """
    run = store.new_directory('run-')
    if on_start:
        on_start(run)
    rows = []
    stopped = None
    for trial in trials:
        try:
            trace = store.begin(trial.body, parent=run, prefix='trial-', route=trial.route)
        except OSError as exc:
            stopped = storage_error(exc)
            break
        if on_trial:
            on_trial(len(rows) + 1, trial)
        meta = stream_exchange(endpoint, trial.body, trace, route=trial.route, expected_tool=expected_tool,
                               metadata={'kind': 'replay', 'label': label,
                                         'source_request_sha256': trial.source_sha256,
                                         'variant': trial.variant, 'seed_override': trial.seed})
        rows.append(meta)
        if meta['capture_status'] != 'recorded':
            stopped = meta['capture_status']
            break
    ok = stopped is None and bool(rows) and all(r['status'] == 'complete' for r in rows)
    # Preserve per-case results: pooling unlike Pi/Claude inputs would
    # confound a prompt comparison even if the sampler variant is identical.
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[(row['source_request_sha256'], row['request_route'])].append(row)
    per_source = [{'source_request_sha256': digest, 'request_route': route,
                   'summary': summarize(group)} for (digest, route), group in groups.items()]
    report = {'schema': SCHEMA, 'status': 'complete' if ok else 'incomplete',
              'stopped': stopped, 'attempted_trials': len(rows), 'summary': summarize(rows),
              'per_source': per_source,
              'note': 'Requested settings only. Offered tool syntax is not semantic correctness. No tools executed.'}
    private_write(run / 'report.json', json_bytes(report))
    return run, report
