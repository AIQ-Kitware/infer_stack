"""Reasoning capabilities reported by a running llama.cpp chat template.

Discovery is advisory route metadata, never a launcher setting or a catalog
mutation. A missing/invalid response is unknown; a valid empty list does not
establish any selectable effort. Only publish recognized client effort names.
"""
from __future__ import annotations

from typing import Any

EFFORT_LEVELS = frozenset(('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'))


def parse_efforts(value: Any) -> tuple[str, ...] | None:
    """Validate a JSON list without accepting strings or inventing levels."""
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        return None
    return tuple(dict.fromkeys(v for v in value if v in EFFORT_LEVELS))


def llama_cpp_efforts(props: Any) -> tuple[str, ...] | None:
    """Interpret /props, not the model name, chat template text or guesses.

    llama.cpp also treats ``none`` as a server-side disable-thinking switch,
    even when its template probe does not list it as a distinct rendering.
    Only add that switch when there is positive evidence of selectable effort.
    """
    if not isinstance(props, dict):
        return None
    caps = props.get('chat_template_caps')
    if not isinstance(caps, dict):
        return None
    raw = caps.get('reasoning_effort_levels')
    levels = parse_efforts(raw)
    if levels is None or (raw and not levels):
        return None
    rejected = caps.get('reasoning_effort_rejected', [])
    if not isinstance(rejected, list) or any(not isinstance(v, str) for v in rejected):
        return None
    positive = tuple(v for v in levels if v != 'none' and v not in rejected)
    return ('none', *positive) if positive else ()


def deployment_declared_efforts(deployment, endpoint: str, catalog=None) -> tuple[str, ...]:
    """The current catalog's declaration wins over the older served snapshot."""
    if catalog is not None and endpoint in (getattr(catalog, 'endpoints', None) or {}):
        try:
            return tuple(catalog.endpoints[endpoint].reasoning_efforts)
        except (AttributeError, KeyError):
            pass
    return tuple((deployment.served.get(endpoint) or {}).get('reasoning_efforts') or ())
