"""Canonical file mutation helpers for the serving catalog.

This module is deliberately small.  The catalog parser in :mod:`catalog`
defines what catalog data *means*; this module owns how editable YAML is loaded,
canonicalized, validated, and atomically persisted.  CLI and TUI editors use the
same functions so neither presentation layer becomes a second catalog writer.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

from .catalog import Catalog, CatalogError
from .launch import VLLM, catalog_engine

SECTIONS = ('models', 'endpoints', 'runtime_hosts', 'bundles')


def load_catalog_source(path: str | Path) -> dict[str, Any]:
    """Load editable catalog YAML and materialize the standard sections."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    data = data or {}
    if not isinstance(data, dict):
        raise SystemExit(f'{path} must contain a YAML mapping at the top level')
    for section in SECTIONS:
        value = data.setdefault(section, {})
        if not isinstance(value, dict):
            raise SystemExit(f'{path}: {section} must be a mapping')
    return data


def validate_catalog_source(data: dict[str, Any]) -> None:
    """Refuse data the runtime catalog parser would reject."""
    try:
        Catalog.from_dict(data)
    except CatalogError as ex:
        raise SystemExit(f'refusing to write an invalid catalog: {ex}') from ex


def canonicalize_catalog_source(data: dict[str, Any]) -> dict[str, Any]:
    """Return the canonical writable spelling of backwards-compatible input.

    Write the current served-name key and identify known llama.cpp launchers
    explicitly while accepting catalogs from before those spellings existed.
    """
    out = copy.deepcopy(data)
    for spec in (out.get('endpoints') or {}).values():
        if not isinstance(spec, dict):
            continue
        if 'public_name' in spec:
            if 'served_name' not in spec:
                spec['served_name'] = spec['public_name']
            spec.pop('public_name', None)
        if 'external' not in spec:
            engine = spec.get('engine', VLLM)
            runtime = spec.get('runtime')
            actual = catalog_engine(engine, runtime if isinstance(runtime, dict) else {})
            if actual != engine:
                spec['engine'] = actual
    return out


def dump_catalog_source(data: dict[str, Any]) -> str:
    """Validate and serialize editable catalog data in canonical form."""
    validate_catalog_source(data)
    canonical = canonicalize_catalog_source(data)
    # Validate the exact representation we will publish too.  Today this is
    # equivalent, but keeping the check here makes future migrations safe.
    validate_catalog_source(canonical)
    tidy = {k: v for k, v in canonical.items() if v or k == 'models'}
    return yaml.safe_dump(tidy, sort_keys=False, default_flow_style=False)


def write_catalog_source(path: str | Path, data: dict[str, Any]) -> None:
    """Validate and atomically replace an editable catalog file."""
    path = Path(path)
    text = dump_catalog_source(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)



def merge_catalog_fragment(existing: dict[str, Any], fragment: dict[str, Any]
                           ) -> tuple[dict[str, Any], list[str]]:
    """Merge without overwriting differing entries; validate the full result.

    Leave the input untouched, including on conflict. Both the preset import
    CLI and the TUI's exact profile import use this guard. An existing model
    with a different revision/quantization is not the same model.
    """
    if not isinstance(fragment, dict) or any(k not in SECTIONS for k in fragment):
        raise ValueError('invalid catalog fragment sections')
    updated = canonicalize_catalog_source(existing)
    fragment = canonicalize_catalog_source(fragment)
    added = []
    for section in SECTIONS:
        entries = fragment.get(section, {})
        if not isinstance(entries, dict):
            raise ValueError(f'invalid {section} in catalog fragment')
        current = updated.setdefault(section, {})
        for name, entry in entries.items():
            if name in current:
                if current[name] != entry:
                    raise ValueError(
                        f"{section[:-1]} '{name}' already exists and differs; "
                        'edit or rename the existing entry before importing'
                    )
            else:
                current[name] = copy.deepcopy(entry)
                added.append(f'{section}:{name}')
    validate_catalog_source(updated)
    return updated, added

def clone_endpoint(data: dict[str, Any], source: str, name: str,
                   changes: dict[str, Any] | None = None
                   ) -> tuple[dict[str, Any], list[str]]:
    """Copy raw endpoint configuration, then apply explicit dotted overrides.

    Preserve unknown-to-the-editor runtime fields and all shared model/cache
    references. Never mutate the source, and never redefine another alias.
    """
    if source not in data.get('endpoints', {}):
        raise ValueError(f"source endpoint '{source}' does not exist")
    if not name or name == source:
        raise ValueError('choose a distinct, nonempty destination alias')
    if name in data.get('bundles', {}):
        raise ValueError(f"destination '{name}' is already a bundle")
    entry = copy.deepcopy(data['endpoints'][source])
    for key, value in (changes or {}).items():
        parts = key.split('.')
        if not all(parts):
            raise ValueError(f'invalid field path {key!r}')
        target = entry
        for part in parts[:-1]:
            target = target.setdefault(part, {})
            if not isinstance(target, dict):
                raise ValueError(f'{key!r} crosses a field that is not a mapping')
        target[parts[-1]] = copy.deepcopy(value)
    return merge_catalog_fragment(data, {'endpoints': {name: entry}})


def next_indexed_name(existing: Any, base: str) -> str:
    """First free ``{base}-{N}`` (N starts at 1)."""
    n = 1
    while f'{base}-{n}' in existing:
        n += 1
    return f'{base}-{n}'


def slug_alias(text: str) -> str:
    """Make a model/tag string safe as an endpoint alias."""
    out = re.sub(r'[^A-Za-z0-9._-]+', '-', text).strip('-')
    return out or text
