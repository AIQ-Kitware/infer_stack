"""Paired trial planning and serial execution, independent of the CLI."""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path

from .metrics import summarize
from .store import SCHEMA, TraceStore, json_bytes, private_write
from .stream import payload_from_bytes
from .transport import ChatEndpoint, storage_error, stream_exchange

VARIANT_FIELDS = frozenset({
    'temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty',
    'frequency_penalty', 'repetition_penalty', 'repeat_penalty', 'repeat_last_n',
    'dry_multiplier', 'dry_base', 'dry_allowed_length', 'dry_penalty_last_n',
    'reasoning_effort', 'chat_template_kwargs', 'reasoning_budget',
})


def load_variants(doc):
    variants = doc.get('variants') if isinstance(doc, dict) else None
    if not isinstance(variants, dict) or not variants:
        raise ValueError('matrix must contain a nonempty variants mapping')
    for name, changes in variants.items():
        if not isinstance(name, str) or not name or not isinstance(changes, dict):
            raise ValueError('each variant requires a name and a mapping')
        if set(changes) - VARIANT_FIELDS:
            raise ValueError('matrix may only vary supported sampler/template fields')
        if 'chat_template_kwargs' in changes and not isinstance(changes['chat_template_kwargs'], dict):
            raise ValueError('chat_template_kwargs must be a mapping')
        json_bytes(changes)  # reject non-JSON/nonfinite YAML values
    return variants


def trial_payloads(original, variants, *, seeds=None, model=None, max_tokens=None):
    """Paired seed/variant trials; preserve all non-experimental request fields."""
    variants = load_variants({'variants': variants})
    if original.get('stream') is not True:
        raise ValueError('replay requires a captured streaming chat request')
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
            for field, value in changes.items():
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


def plan_trials(sources, variants, *, seeds=None, model=None, max_tokens=None):
    """Yield paired requests. The unchanged baseline preserves original bytes."""
    for raw, original in sources:
        digest = hashlib.sha256(raw).hexdigest()
        for name, seed, payload in trial_payloads(original, variants, seeds=seeds,
                                                   model=model, max_tokens=max_tokens):
            body = raw if payload == original else json_bytes(payload)
            yield Trial(digest, name, seed, body)


def load_sources(paths):
    sources = []
    for case in paths:
        path = Path(case).expanduser()
        raw = (path / 'request.json' if path.is_dir() else path).read_bytes()
        sources.append((raw, payload_from_bytes(raw)))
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
            trace = store.begin(trial.body, parent=run, prefix='trial-')
        except OSError as exc:
            stopped = storage_error(exc)
            break
        if on_trial:
            on_trial(len(rows) + 1, trial)
        meta = stream_exchange(endpoint, trial.body, trace, expected_tool=expected_tool,
                               metadata={'kind': 'replay', 'label': label,
                                         'source_request_sha256': trial.source_sha256,
                                         'variant': trial.variant, 'seed_override': trial.seed})
        rows.append(meta)
        if meta['capture_status'] != 'recorded':
            stopped = meta['capture_status']
            break
    ok = stopped is None and bool(rows) and all(r['status'] == 'complete' for r in rows)
    report = {'schema': SCHEMA, 'status': 'complete' if ok else 'incomplete',
              'stopped': stopped, 'attempted_trials': len(rows), 'summary': summarize(rows),
              'note': 'Requested settings only. Offered tool syntax is not semantic correctness. No tools executed.'}
    private_write(run / 'report.json', json_bytes(report))
    return run, report
