"""`infer-stack catalog …` — edit the user serving catalog without raw YAML.

The catalog (``config_root()/catalog.yaml`` by default) is the durable list of
models / endpoints / runtime-hosts / bundles the leasing verbs (``acquire`` /
``run``) read. Hand-editing YAML is the current workflow; this
submodal adds a flag-driven editor with a validating writer, so a bad edit is
rejected before it can land (the same :class:`~infer_stack.leasing.catalog.Catalog`
parser the leasing path uses).

Grammar is noun-verb: ``catalog model add``, ``catalog endpoint rm``, etc.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import kwconf as kw
import yaml

from ..leasing import Catalog, CatalogError, breeze
from ..leasing.catalog_edit import (
    SECTIONS,
    canonicalize_catalog_source,
    dump_catalog_source,
    load_catalog_source,
    merge_catalog_fragment,
    next_indexed_name,
    slug_alias,
    validate_catalog_source,
    write_catalog_source,
)
from ..leasing.launch import LLAMA_CPP
from ..paths import config_root
from .context import _apply_path_overrides
from .options import (
    _AllowedGpusMixin,
    _DisplayGpuMixin,
    _PathOverridesMixin,
    _SimulateHardwareMixin,
)
from .remote import RemoteOptions


def _print_yaml(text: str) -> None:
    """Print YAML, syntax-highlighted when stdout is a terminal.

    Falls back to a plain ``print`` when piped/redirected so downstream
    parsers and tests get clean, color-free output.
    """
    if not sys.stdout.isatty():
        print(text, end='')
        return
    try:
        from rich.console import Console
        from rich.syntax import Syntax
    except ImportError:
        print(text, end='')
        return
    syntax = Syntax(
        text.rstrip('\n'), 'yaml', theme='ansi_dark', background_color='default'
    )
    Console().print(syntax)


# ---------------------------------------------------------------------------
# raw catalog load / mutate / save
# ---------------------------------------------------------------------------


def _catalog_path(config) -> Path:
    _apply_path_overrides(config)
    raw = getattr(config, 'catalog', None)
    if raw:
        return Path(raw).expanduser()
    return config_root() / 'catalog.yaml'


def _save_catalog(path: Path, data: dict[str, Any], *, dry_run: bool = False) -> None:
    """Publish through the canonical catalog writer; dry-run only presents it."""
    if dry_run:
        _print_yaml(dump_catalog_source(data))
    else:
        write_catalog_source(path, data)


def _exists_guard(data, section, name, force, entry, hint='') -> str:
    """Decide what an ``add`` should do, and return ``'added'``/``'unchanged'``.

    Adding the entry that is already there is a no-op, not a collision: these
    commands get driven from setup scripts that are re-run routinely, and
    demanding ``--force`` for a request that changes nothing trains people to
    pass ``--force`` habitually — which is exactly when it silently clobbers a
    row that had drifted.

    So only a *different* entry is an error, and the message says which keys
    differ rather than making the caller diff the YAML by hand.
    """
    if name not in data[section] or force:
        return 'added'
    existing = data[section][name]
    if existing == entry:
        return 'unchanged'

    if isinstance(existing, dict) and isinstance(entry, dict):
        # key=str: these are YAML mapping keys, so string in practice, but
        # the static type is `object` and sorting needs a total order.
        keys = sorted(set(existing) | set(entry), key=str)
        diff = [f'    {k}: {existing.get(k, "(absent)")!r} -> {entry.get(k, "(absent)")!r}'
                for k in keys if existing.get(k) != entry.get(k)]
        detail = '\n' + '\n'.join(diff)
    else:
        detail = f'\n    {existing!r} -> {entry!r}'
    raise SystemExit(
        f"{section[:-1]} '{name}' already exists and differs:{detail}\n"
        f'  pass --force to overwrite{hint}'
    )


def _rm(config, section, names) -> int:
    names = [names] if isinstance(names, str) else list(names or [])
    if not names:
        raise SystemExit(f'{section[:-1]} rm: give at least one name')
    path = _catalog_path(config)
    data = load_catalog_source(path)
    missing = [n for n in names if n not in data[section]]
    if missing:
        raise SystemExit(
            f'{section[:-1]}(s) not found in {path}: {", ".join(missing)}'
        )
    for name in names:
        del data[section][name]
    dry_run = getattr(config, 'dry_run', False)
    _save_catalog(path, data, dry_run=dry_run)
    if not dry_run:
        for name in names:
            print(f"removed {section[:-1]} '{name}'")
    return 0


def _list(config, section) -> int:
    data = load_catalog_source(_catalog_path(config))
    names = sorted(data[section])
    print('\n'.join(names) if names else f'(no {section})')
    return 0


def _show(config, section, name) -> int:
    data = canonicalize_catalog_source(load_catalog_source(_catalog_path(config)))
    entries = data.get(section) or {}
    # No name -> show every entry in the section (the whole `endpoints:` block),
    # rather than erroring on a `None` lookup.
    if name is None:
        if not entries:
            print(f'(no {section})')
            return 0
        _print_yaml(yaml.safe_dump({section: entries}, sort_keys=False))
        return 0
    if name not in entries:
        from ..leasing.catalog import near_misses

        close = near_misses(name, list(entries))
        if close:
            raise SystemExit(f"{section[:-1]} '{name}' not found. "
                             f"Did you mean: {', '.join(close)}?")
        have = f" (have: {', '.join(sorted(entries))})" if entries else ''
        raise SystemExit(f"{section[:-1]} '{name}' not found{have}")
    _print_yaml(yaml.safe_dump({name: entries[name]}, sort_keys=False))
    return 0


def _parse_kv(items) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` pairs; values are YAML-typed (ints/floats/bools)."""
    out: dict[str, Any] = {}
    for item in items or []:
        if '=' not in item:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        key, _, val = item.partition('=')
        out[key.strip()] = yaml.safe_load(val)
    return out


# ---------------------------------------------------------------------------
# catalog-level commands: init / path / show / validate / edit
# ---------------------------------------------------------------------------


class _CatalogCommon(_PathOverridesMixin):
    catalog = kw.Value(None, type=str, help='Catalog path (default: config dir).')
    dry_run = kw.Value(
        False, isflag=True, help='Print the resulting YAML, do not write.'
    )


class CatalogInitCLI(_CatalogCommon):
    """Write a starter catalog.yaml (empty sections) if none exists."""

    __command__ = 'init'
    force = kw.Value(False, isflag=True, help='Overwrite an existing catalog.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        path = _catalog_path(config)
        if path.exists() and not config.force:
            raise SystemExit(f'{path} already exists; pass --force to reset')
        _save_catalog(path, {s: {} for s in SECTIONS}, dry_run=config.dry_run)
        if not config.dry_run:
            print(f'wrote starter catalog -> {path}')
        return 0


class CatalogSuggestCLI(
    _PathOverridesMixin,
    _SimulateHardwareMixin,
    _AllowedGpusMixin,
    _DisplayGpuMixin,
):
    """Seed a catalog from server introspection (the suggestion pool).

    Introspects the GPU inventory and joins it against the curated suggestion
    pool (``templates/suggestion-pool.yaml``) to derive a concrete, fits-this-box
    set of models + endpoints — sized ``max_model_len`` / ``gpu_memory_utilization``,
    ``--dtype=half`` on pre-Ampere GPUs, and ``reclaim: stop`` for every
    endpoint by default. A curated frontier retains every size class that fits,
    plus smoke-test models. Hardware limits are the only reason a curated model
    disappears on a more capable machine. ``--all`` includes optional models;
    ``--include`` names individual opt-in models.

    Render then apply (a plan/apply split): by default it *renders* the
    suggestion as YAML to stdout and writes nothing — so you can review it, pipe
    it (``> catalog.yaml``), or trim it. Pass ``--apply`` to merge it into your
    catalog (additive: existing entries are kept unless ``--force``).

    Pure + offline: ``--simulate-hardware 2x80`` suggests for hardware you do not
    have in front of you; append ``@CC`` (for example ``48@7.5`` or
    ``4x96@12.0``) when a capability-gated profile matters.

    On the kubeai backend the hardware is the cluster's: GPU Feature
    Discovery's node labels (``nvidia.com/gpu.product`` / ``.memory``) and each
    node's allocatable GPUs. The catalog is sized to the largest GPU node, and
    a ``resourceProfiles`` block (one per GPU product, selecting its nodes) is
    printed for the helm values, so ``min_vram_gib`` can pick a profile by size.

        infer-stack catalog suggest                      # render only (no write)
        infer-stack catalog suggest --simulate-hardware 4x48
        infer-stack catalog suggest --simulate-hardware 4x96@12.0
        infer-stack catalog suggest --all                 # all fitting pool entries
        infer-stack catalog suggest --include mistral-7b-instruct
        infer-stack catalog suggest --apply              # merge into the catalog
    """

    __command__ = 'suggest'
    catalog = kw.Value(None, type=str, help='Catalog path (default: config dir).')
    apply = kw.Value(
        False, isflag=True,
        help='Merge the suggestion into the catalog (default: render only).',
    )
    force = kw.Value(
        False, isflag=True,
        help='With --apply, overwrite catalog entries that already exist.',
    )
    all = kw.Value(
        False, isflag=True,
        help='Include every hardware-compatible model and serving variant from '
        'the registry, including optional/legacy entries.',
    )
    include = kw.Value(
        [], nargs='*', type=str,
        help='Opt additional registered model name(s) into this suggestion. '
        'Hardware eligibility still applies.',
    )
    backend = kw.Value(
        None, type=str,
        help='Whose hardware (default: the configured `backend` setting): this '
        "host's GPUs, or on kubeai the cluster's.",
    )
    simulator = kw.Value(
        False, isflag=True,
        help='Suggest a simulator endpoint instead (`mock-smol`): it answers '
        "like vLLM with random text and needs no GPU, to try infer-stack's "
        'workflow on any host. Never for results.',
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..hardware import detect_inventory
        from ..leasing.suggest import (
            migrate_known_suggestion_aliases,
            suggest_catalog,
        )
        from ..paths import get_setting
        from .commands_leasing import _make_backend, _resolve_skip_display
        from .context import effective_inventory

        config = cls.cli(argv=argv, data=kwargs)
        if config.simulator:
            import copy

            from ..leasing.suggest import SIMULATOR_FRAGMENT

            return _merge_or_print(config, copy.deepcopy(SIMULATOR_FRAGMENT),
                                   'a simulator: no GPU needed, random text, never results')
        profiles: dict = {}
        cluster = (config.backend or get_setting('backend')) == 'kubeai'
        inventory = effective_inventory(config)
        if inventory is None and cluster:
            backend = _make_backend(config)
            inventory, profiles = backend.suggestion_inventory()
            if not inventory['gpus']:
                print(
                    'no cluster node reports GPUs: suggest needs each GPU node\'s '
                    'allocatable nvidia.com/gpu and GPU Feature Discovery\'s '
                    'nvidia.com/gpu.product / .memory labels (the NVIDIA device '
                    'plugin with gfd.enabled=true; see docs/cluster-setup.md). Pass '
                    '--simulate-hardware NxM to plan without them.',
                    file=sys.stderr,
                )
                return 1
        inventory = inventory or detect_inventory()
        gpus = inventory.get('gpus') or []
        skip_display = _resolve_skip_display(config) and not cluster
        try:
            frag = suggest_catalog(
                inventory,
                all_models=config.all,
                include=config.include,
                reserve_display_gpu='auto' if skip_display else False,
            )
        except ValueError as ex:
            raise SystemExit(f'catalog suggest: {ex}') from ex
        if cluster:
            # A cluster has no host GPU indices: the profile says where.
            for endpoint in frag['endpoints'].values():
                placement = endpoint.get('placement') or {}
                placement.pop('gpu_indices', None)
                if not placement:
                    endpoint.pop('placement', None)

        max_mem = max((g.get('memory_gib') or 0 for g in gpus), default=0)
        n_display = sum(1 for g in gpus if g.get('display_active'))
        usable = len(gpus) - (n_display if skip_display else 0)
        hw = (
            f'{len(gpus)} GPU(s), max {max_mem:g} GiB'
            + (f', skipping {n_display} display-attached' if skip_display and n_display else '')
        )

        if not frag['models']:
            print(
                f'no pooled model fits the detected hardware ({hw}). '
                'Pass --simulate-hardware NxM to plan for a bigger box, or add '
                'models by hand with `catalog model add`.'
                + ('' if gpus else ' With no GPU here, `infer-stack catalog suggest '
                   '--simulator --apply` adds an endpoint that answers like vLLM '
                   '(random text), to try the workflow.'),
                file=sys.stderr,
            )
            return 0

        text = yaml.safe_dump(frag, sort_keys=False, default_flow_style=False)

        if cluster:
            hw = f'the cluster\'s largest GPU node: {hw}'
        values = (yaml.safe_dump({'resourceProfiles': profiles}, sort_keys=False)
                  if profiles else '')
        if not config.apply:
            print(
                f'# suggested for: {hw}  ({usable} usable)\n'
                f'# {len(frag["models"])} model(s); review, then re-run with '
                f'--apply to merge (or redirect this to a catalog.yaml).',
                file=sys.stderr,
            )
            _print_yaml(text)
            if values:
                print('# discovered KubeAI resourceProfiles (the same shape reconciled by '
                      '`infer-stack kube install`; review with `infer-stack kube install`):\n' + values,
                      file=sys.stderr)
            return 0

        # --apply: additive merge into the catalog (keep existing entries).
        path = _catalog_path(config)
        data = load_catalog_source(path)
        migrated = migrate_known_suggestion_aliases(data)
        added: list[str] = []
        skipped: list[str] = []
        for section in ('models', 'endpoints'):
            for name, value in frag[section].items():
                if name in data[section] and not config.force:
                    skipped.append(f'{section[:-1]}:{name}')
                    continue
                data[section][name] = value
                added.append(f'{section[:-1]}:{name}')
        _save_catalog(path, data, dry_run=False)
        print(f'merged suggestion into {path}  ({hw})')
        if migrated:
            print(f'  renamed prior suggestion: {", ".join(migrated)}')
        if added:
            print(f'  added: {", ".join(added)}')
        if skipped:
            print(
                f'  kept existing (pass --force to overwrite): '
                f'{", ".join(skipped)}'
            )
        if values:
            print('discovered KubeAI resource profiles (normally reconciled by '
                  '`infer-stack kube install --apply`; review with `infer-stack kube install`):')
            print(values, end='')
        return 0


def _merge_or_print(config, frag: dict, what: str) -> int:
    """Print a suggested catalog fragment, or with ``--apply`` merge it."""
    text = yaml.safe_dump(frag, sort_keys=False, default_flow_style=False)
    if not config.apply:
        print(f'# suggested: {what}; re-run with --apply to merge', file=sys.stderr)
        _print_yaml(text)
        return 0
    path = _catalog_path(config)
    data = load_catalog_source(path)
    added, skipped = [], []
    for section in ('models', 'endpoints'):
        for name, value in frag[section].items():
            if name in data[section] and not config.force:
                skipped.append(f'{section[:-1]}:{name}')
                continue
            data[section][name] = value
            added.append(f'{section[:-1]}:{name}')
    _save_catalog(path, data, dry_run=False)
    print(f'merged suggestion into {path}  ({what})')
    if added:
        print(f'  added: {", ".join(added)}')
    if skipped:
        print(f'  kept existing (pass --force to overwrite): {", ".join(skipped)}')
    return 0


# The builtin catalog presets are packaged with infer-stack, so their names
# resolve regardless of the caller's CWD or the location of the source tree.
BUILTIN_CATALOGS = {
    'qwen38-flash-next-3090': 'catalog-qwen38-flash-next-3090.yaml',
}


class CatalogImportCLI(_CatalogCommon, _SimulateHardwareMixin,
                       _AllowedGpusMixin, _DisplayGpuMixin):
    """Import one known endpoint or a built-in catalog preset.

    Registry imports add exactly the named endpoint and its model dependency.
    Fitting profiles are sized to the selected hardware; other profiles retain
    their starting configuration and warn instead of refusing import. Presets
    retain their literal packaged configuration. Repeating an identical import
    is a no-op; conflicting entries are never overwritten.
    """

    __command__ = 'import'
    name = kw.Value(None, position=1, type=str, help='Known endpoint or bundled catalog preset.')
    backend = kw.Value(None, type=str, help='Backend for hardware discovery (default: configured backend).')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from importlib import resources
        from ..leasing.discovery import (
            profile_choices, registry_endpoint_names,
        )
        from ..leasing.suggest import builtin_pool

        config = cls.cli(argv=argv, data=kwargs)
        name = str(config.name or '').strip()
        path = _catalog_path(config)
        if name in BUILTIN_CATALOGS:
            preset = resources.files('infer_stack').joinpath(
                'templates').joinpath(BUILTIN_CATALOGS[name])
            fragment = yaml.safe_load(preset.read_text(encoding='utf-8')) or {}
        else:
            pool = builtin_pool()
            if name not in registry_endpoint_names(pool):
                known = ', '.join(sorted(BUILTIN_CATALOGS))
                raise SystemExit(f'Unknown catalog preset or profile {name!r}; '
                                 f'available: {known} (presets); '
                                 'see catalog suggest --all for fitting profiles')
            from ..hardware import detect_inventory
            from ..paths import get_setting
            from .commands_leasing import _make_backend, _resolve_skip_display
            from .context import effective_inventory

            import os
            cluster = (config.backend or os.environ.get('INFER_STACK_BACKEND')
                       or get_setting('backend')) == 'kubeai'
            inventory = effective_inventory(config)
            if inventory is None:
                try:
                    if cluster:
                        inventory, _ = _make_backend(config).suggestion_inventory()
                    else:
                        inventory = detect_inventory()
                except Exception as ex:
                    print(f'catalog import: warning: GPU discovery unavailable: {ex}',
                          file=sys.stderr)
                    inventory = {'gpus': []}
            row = next(row for row in profile_choices(
                inventory, pool=pool, kubeai=cluster,
                reserve_display_gpu='auto' if not cluster and _resolve_skip_display(config) else False,
            ) if row['name'] == name)
            for warning in row['warnings']:
                print(f'catalog import: warning: {warning}', file=sys.stderr)
            if row['note']:
                print(f'catalog import: {row["note"]}', file=sys.stderr)
            fragment = row['fragment']

        existing = load_catalog_source(path)
        try:
            updated, added = merge_catalog_fragment(existing, fragment)
        except ValueError as ex:
            raise SystemExit(f'catalog import: {ex}') from ex
        if config.dry_run:
            _save_catalog(path, updated, dry_run=True)
        elif updated != existing:
            _save_catalog(path, updated)
            if added:
                print(f'imported {name} into {path}: {", ".join(added)}')
            else:
                print(f'updated catalog entries in {path}')
        else:
            print(f'catalog profile {name} already present (unchanged)')
        return 0


class CatalogPathCLI(_PathOverridesMixin):
    """Print the catalog path."""

    __command__ = 'path'
    catalog = kw.Value(None, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        print(_catalog_path(cls.cli(argv=argv, data=kwargs)))
        return 0


def _not_found(name: str, data: dict) -> str:
    """"NAME not found", naming the entries that were probably meant."""
    from ..leasing.catalog import near_misses

    where: dict[str, list[str]] = {}
    for section in SECTIONS:
        for entry in data.get(section) or {}:
            where.setdefault(entry, []).append(
                section[:-1].replace('runtime_host', 'host'))
    close = near_misses(name, list(where))
    if not close:
        return (f"'{name}' not found in any section "
                '(`infer-stack catalog show` lists everything)')
    return f"'{name}' not found. Did you mean: " + ', '.join(
        f'{entry} ({", ".join(where[entry])})' for entry in close) + '?'


class CatalogShowCLI(_PathOverridesMixin):
    """Pretty-print the whole catalog (or one named entry across sections)."""

    __command__ = 'show'
    catalog = kw.Value(None, type=str)
    name = kw.Value(None, position=1, type=str, help='Optional entry name.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        data = canonicalize_catalog_source(load_catalog_source(_catalog_path(config)))
        if config.name:
            hits = {
                s: data[s][config.name]
                for s in SECTIONS
                if config.name in data[s]
            }
            if not hits:
                raise SystemExit(_not_found(config.name, data))
            _print_yaml(yaml.safe_dump(hits, sort_keys=False))
        else:
            _print_yaml(yaml.safe_dump(data, sort_keys=False))
        return 0


class CatalogValidateCLI(_PathOverridesMixin):
    """Parse + cross-reference check the catalog."""

    __command__ = 'validate'
    catalog = kw.Value(None, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        path = _catalog_path(config)
        if not path.exists():
            raise SystemExit(f'no catalog at {path}')
        try:
            cat = Catalog.load(path)
        except CatalogError as ex:
            raise SystemExit(f'invalid: {ex}')
        print(
            f'ok: {len(cat.models)} model(s), {len(cat.endpoints)} endpoint(s), '
            f'{len(cat.hosts)} host(s), {len(cat.bundles)} bundle(s)'
        )
        return 0


class CatalogEditCLI(_PathOverridesMixin):
    """Open the catalog in $EDITOR (escape hatch), then validate it."""

    __command__ = 'edit'
    catalog = kw.Value(None, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        import os
        import subprocess

        config = cls.cli(argv=argv, data=kwargs)
        path = _catalog_path(config)
        if not path.exists():
            _save_catalog(path, {s: {} for s in SECTIONS})
        editor = os.environ.get('EDITOR', 'vi')
        subprocess.run([*editor.split(), str(path)], check=False)
        try:
            Catalog.load(path)
        except CatalogError as ex:
            print(f'warning: catalog is invalid after edit: {ex}')
            return 1
        return 0


# ---------------------------------------------------------------------------
# model {add,list,show,rm}
# ---------------------------------------------------------------------------


class ModelAddCLI(_CatalogCommon):
    """Add (or --force overwrite) a model: a Hugging Face / local weight source."""

    __command__ = 'add'
    name = kw.Value(None, position=1, type=str)
    source = kw.Value(None, type=str, help='e.g. hf://org/Model or a path.')
    revision = kw.Value(None, type=str)
    quantization = kw.Value(None, type=str)
    dtype = kw.Value(None, type=str)
    force = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        if not config.name or not config.source:
            raise SystemExit('model add: NAME and --source are required')
        path = _catalog_path(config)
        data = load_catalog_source(path)
        entry: dict[str, Any] = {'source': config.source}
        for key in ('revision', 'quantization', 'dtype'):
            if getattr(config, key) is not None:
                entry[key] = getattr(config, key)
        action = _exists_guard(data, 'models', config.name, config.force, entry)
        if action == 'unchanged':
            if not config.dry_run:
                print(f"model '{config.name}' already up to date")
            return 0
        data['models'][config.name] = entry
        _save_catalog(path, data, dry_run=config.dry_run)
        if not config.dry_run:
            print(f"added model '{config.name}'")
        return 0


class ModelListCLI(_PathOverridesMixin):
    """List model names."""
    __command__ = 'list'
    catalog = kw.Value(None, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        return _list(cls.cli(argv=argv, data=kwargs), 'models')


class ModelShowCLI(_PathOverridesMixin):
    """Show a model entry, or all of them when no NAME is given."""
    __command__ = 'show'
    catalog = kw.Value(None, type=str)
    name = kw.Value(None, position=1, type=str,
                      help='Model name; omit to show every model.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        return _show(config, 'models', config.name)


class ModelRmCLI(_CatalogCommon):
    """Remove one or more models by name."""
    __command__ = 'rm'
    names = kw.Value([], nargs='+', position=1, type=str,
                       help='Model name(s) to remove.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        return _rm(config, 'models', config.names)


class CatalogModelCLI(kw.ModalCLI):
    """Manage catalog models."""
    __command__ = 'model'
    add = ModelAddCLI
    list = ModelListCLI
    show = ModelShowCLI
    rm = ModelRmCLI


# ---------------------------------------------------------------------------
# endpoint {add,list,show,rm}
# ---------------------------------------------------------------------------


class EndpointAddCLI(_CatalogCommon):
    """Add (or --force overwrite) an endpoint — the served API name.

    ``NAME`` is optional: when omitted it defaults to ``{model}-{N}`` (the vLLM
    model name, or the Ollama tag, slugified, with an auto-incrementing suffix —
    ``smol135-1``, ``smol135-2``, …). That keeps the served alias — what you ask
    for and what Open WebUI shows — tied to the model, and a repeated add for one
    model just gets the next index instead of colliding. Give an explicit
    ``NAME`` when you want a stable alias decoupled from the model (e.g. ``chat``
    you can re-point).

    ``--yaml`` accepts a complete endpoint mapping as text (``-`` reads
    stdin); ``--yaml-file`` reads the same format from a file. With no NAME,
    provide a single alias-to-endpoint mapping, as emitted by endpoint show.
    YAML input replaces the field-building flags, not the existing catalog.

    ``--external-api-base`` and ``--external-model`` instead register a server
    that already runs elsewhere (OpenAI-compatible): infer-stack routes the
    alias to it through the gateway and runs nothing, so none of the runtime
    options apply. ``--external-api-key-env`` names the variable holding its
    key (set it with ``infer-stack env NAME=...``); the key itself is never
    written to the catalog.
    """

    __command__ = 'add'
    name = kw.Value(
        None, position=1, type=str,
        help='Endpoint alias (default: {model}-N, auto-incrementing).',
    )
    yaml = kw.Value(
        None, parser=str,
        help='Complete endpoint YAML mapping, or - to read stdin. '
             'Omit NAME for a single alias-to-endpoint mapping.',
    )
    yaml_file = kw.Value(
        None, type=str, help='Read endpoint YAML from a file instead.',
    )
    engine = kw.Value(None, type=str, choices=['vllm', LLAMA_CPP, 'ollama', breeze.ENGINE],
                      help='How infer-stack runs it (default: vllm).')
    external_api_base = kw.Value(
        None, type=str,
        help='An OpenAI-compatible server that already runs, e.g. '
             'http://box:8000/v1 (with --external-model; runs nothing).',
    )
    external_model = kw.Value(
        None, type=str, help='The model name that external server expects.',
    )
    external_api_key_env = kw.Value(
        None, type=str,
        help="Variable holding the external server's key (its name, not the key).",
    )
    model = kw.Value(None, type=str, help='Catalog model name or Ollama tag.')
    host = kw.Value(None, type=str, help='Runtime host (ollama).')
    served_name = kw.Value(
        None, type=str, alias=['public-name'],
        help='Upstream model name the engine serves (--served-model-name; '
             'default: the alias). Endpoints with the same upstream name and '
             'model coalesce onto one deployment. Legacy --public-name is '
             'accepted but infer-stack writes served_name.',
    )
    reclaim = kw.Value(
        None, type=str, choices=['keep-warm', 'stop', 'scale-to-zero'],
        help='Reclaim policy when idle.',
    )
    protocol = kw.Value(
        None, type=str, choices=['chat', 'completions', breeze.PROTOCOL],
        help='Which OpenAI surface this endpoint serves. The readiness probe '
             'follows this: completions for base text models, speech for Breeze. '
             'Default (unset): chat.',
    )
    reasoning_efforts = kw.Value(
        [], nargs='*', parser=str,
        help='Supported per-request reasoning levels; enables gateway passthrough '
             'of reasoning_effort for a custom vLLM chat model.',
    )
    min_vram_gib = kw.Value(
        None, type=float,
        help='placement.min_vram_gib — the VRAM this endpoint needs, so the '
             'planner can pick any eligible free GPU. Declaring this is what '
             'lets one catalog be correct on every host.',
    )
    gpu = kw.Value(
        [], nargs='*', type=int,
        help='placement.gpu_indices — exact physical GPU index/indices. Omit '
             'for automatic VRAM-aware placement. This is a local operator '
             'override and is intentionally less portable than --min-vram-gib.',
    )
    max_output_tokens = kw.Value(
        None, type=int, help='Advertised client completion ceiling (metadata only).')
    supports_vision = kw.Value(
        None, type=str, choices=['true', 'false'],
        help='Declare image input support (metadata only).')
    # vLLM runtime conveniences
    max_model_len = kw.Value(None, type=int)
    gpu_mem = kw.Value(
        None, type=float, help='gpu_memory_utilization (0-1).'
    )
    tensor_parallel = kw.Value(None, type=int)
    extra_args = kw.Value(
        None, type=str,
        help="Raw vLLM flags as one string (shell-split), "
        "e.g. --extra-args='--dtype=half --enforce-eager'.",
    )
    runtime = kw.Value(
        [], nargs='*', type=str,
        help='Extra runtime KEY=VALUE pairs (YAML-typed).',
    )
    force = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        path = _catalog_path(config)
        data = load_catalog_source(path)
        if config.yaml is not None or config.yaml_file is not None:
            return cls._add_yaml(config, path, data)
        if config.external_api_base or config.external_model or config.external_api_key_env:
            return cls._add_external(config, path, data)
        if config.name:
            name = config.name
            # The guard moved below, after the entry exists to compare against.
        else:
            if not config.model:
                raise SystemExit(
                    'endpoint add: give a NAME, or --model to derive the name '
                    'from it'
                )
            # Default name = {model}-N, auto-incrementing so repeated adds for
            # one model accumulate (smol135-1, smol135-2, …) instead of colliding.
            name = next_indexed_name(
                data['endpoints'], slug_alias(config.model)
            )
        entry: dict[str, Any] = {'engine': config.engine or 'vllm'}
        if config.model:
            entry['model'] = config.model
        if config.host:
            entry['host'] = config.host
        if config.served_name:
            entry['served_name'] = config.served_name
        runtime: dict[str, Any] = _parse_kv(config.runtime)
        if config.max_model_len is not None:
            runtime['max_model_len'] = config.max_model_len
        if config.gpu_mem is not None:
            runtime['gpu_memory_utilization'] = config.gpu_mem
        if config.tensor_parallel is not None:
            runtime['tensor_parallel_size'] = config.tensor_parallel
        if config.extra_args:
            import shlex
            runtime['extra_args'] = shlex.split(config.extra_args)
        if runtime:
            entry['runtime'] = runtime
        if config.reclaim:
            entry['reclaim'] = {'policy': config.reclaim}
        if config.protocol:
            entry['protocol'] = config.protocol
        if config.max_output_tokens is not None:
            entry['max_output_tokens'] = config.max_output_tokens
        if config.supports_vision is not None:
            entry['supports_vision'] = config.supports_vision == 'true'
        if config.reasoning_efforts:
            entry['reasoning_efforts'] = list(config.reasoning_efforts)
        placement: dict[str, Any] = {}
        if config.min_vram_gib is not None:
            placement['min_vram_gib'] = config.min_vram_gib
        if config.gpu:
            placement['gpu_indices'] = list(config.gpu)
        if placement:
            entry['placement'] = placement
        # Only guarded for an explicit NAME: a derived name is picked by
        # next_indexed_name from the free slots, so it never collides.
        if config.name:
            action = _exists_guard(
                data, 'endpoints', name, config.force, entry)
            if action == 'unchanged':
                if not config.dry_run:
                    print(f"endpoint '{name}' already up to date")
                return 0
        data['endpoints'][name] = entry
        _save_catalog(path, data, dry_run=config.dry_run)
        if not config.dry_run:
            model_note = f' -> {config.model}' if config.model else ''
            print(f"added endpoint '{name}'{model_note}")
        return 0


    @classmethod
    def _add_yaml(cls, config, path, data) -> int:
        """Register a literal endpoint using the canonical catalog writer."""
        if config.yaml is not None and config.yaml_file is not None:
            raise SystemExit('endpoint add: choose --yaml or --yaml-file, not both')
        fields = (
            'engine', 'model', 'host', 'served_name', 'reclaim', 'protocol',
            'reasoning_efforts', 'min_vram_gib', 'gpu', 'max_model_len',
            'max_output_tokens', 'supports_vision',
            'gpu_mem', 'tensor_parallel', 'extra_args', 'runtime',
            'external_api_base', 'external_model', 'external_api_key_env',
        )
        given = [f'--{key.replace("_", "-")}' for key in fields
                 if getattr(config, key) is not None and getattr(config, key) != []]
        if given:
            raise SystemExit('endpoint add: YAML input cannot be combined with '
                             + ', '.join(given))
        try:
            if config.yaml_file is not None:
                text = Path(config.yaml_file).expanduser().read_text(encoding='utf-8')
            elif config.yaml == '-':
                text = sys.stdin.read()
            else:
                text = config.yaml
            entry = yaml.safe_load(text)
        except (OSError, UnicodeError, yaml.YAMLError) as ex:
            raise SystemExit(f'endpoint add: cannot read endpoint YAML: {ex}') from ex
        if not isinstance(entry, dict) or not entry:
            raise SystemExit('endpoint add: expected a nonempty YAML mapping')
        name = config.name
        if name is None:
            if len(entry) != 1:
                raise SystemExit('endpoint add: give NAME or a single '
                                 'alias-to-endpoint YAML mapping')
            name, entry = next(iter(entry.items()))
        if not isinstance(name, str) or not name.strip():
            raise SystemExit('endpoint add: expected a nonempty string alias')
        if not isinstance(entry, dict) or not entry:
            raise SystemExit('endpoint add: expected a nonempty endpoint mapping')

        # Validate before canonicalizing (e.g. conflicting legacy/current served
        # names must be rejected, not silently reconciled). Compare canonical
        # entries so a repeated import of legacy spellings is a true no-op.
        updated = {**data, 'endpoints': {**data['endpoints'], name: entry}}
        try:
            validate_catalog_source(updated)
            current = canonicalize_catalog_source(data)
            canonical = canonicalize_catalog_source(updated)
            action = _exists_guard(current, 'endpoints', name, config.force,
                                   canonical['endpoints'][name])
            if action == 'unchanged':
                if not config.dry_run:
                    print(f"endpoint '{name}' already up to date")
                return 0
            _save_catalog(path, updated, dry_run=config.dry_run)
        except (TypeError, ValueError, AttributeError, KeyError) as ex:
            raise SystemExit(f'endpoint add: invalid endpoint YAML: {ex}') from ex
        if not config.dry_run:
            print(f"added endpoint '{name}'")
        return 0

    @classmethod
    def _add_external(cls, config, path, data) -> int:
        """``endpoint add NAME --external-api-base URL --external-model M``."""
        from ..leasing.endpoints import external_errors

        if not config.name:
            raise SystemExit('endpoint add: an external endpoint needs a NAME '
                             '(the alias clients will request)')
        managed = {
            '--engine': config.engine, '--model': config.model, '--host': config.host,
            '--served-name': config.served_name, '--reclaim': config.reclaim,
            '--min-vram-gib': config.min_vram_gib, '--gpu': config.gpu or None,
            '--max-model-len': config.max_model_len, '--gpu-mem': config.gpu_mem,
            '--tensor-parallel': config.tensor_parallel,
            '--extra-args': config.extra_args, '--runtime': config.runtime or None,
            '--reasoning-efforts': config.reasoning_efforts or None,
            '--max-output-tokens': config.max_output_tokens,
        }
        given = [flag for flag, value in managed.items() if value is not None]
        if given:
            raise SystemExit(
                f'endpoint add: {", ".join(given)} '
                f'{"describe" if len(given) > 1 else "describes"} a runtime '
                'infer-stack runs; an external endpoint (--external-*) runs nothing')
        ext: dict[str, Any] = {'api_base': config.external_api_base,
                               'model': config.external_model}
        if config.external_api_key_env:
            ext['api_key_env'] = config.external_api_key_env
        entry: dict[str, Any] = {'external': ext}
        if config.supports_vision is not None:
            entry['supports_vision'] = config.supports_vision == 'true'
        if config.protocol:
            entry['protocol'] = config.protocol
        problems = external_errors(config.name, entry, ext)
        if problems:
            raise SystemExit('endpoint add: ' + '; '.join(problems))
        action = _exists_guard(data, 'endpoints', config.name, config.force, entry)
        if action == 'unchanged':
            if not config.dry_run:
                print(f"endpoint '{config.name}' already up to date")
            return 0
        data['endpoints'][config.name] = entry
        _save_catalog(path, data, dry_run=config.dry_run)
        if not config.dry_run:
            print(f"added external endpoint '{config.name}' -> "
                  f"{config.external_model} at {config.external_api_base}")
        return 0


class EndpointEditCLI(_CatalogCommon):
    """Update selected fields of an existing endpoint on the serving host.

    Example: ``infer-stack catalog endpoint edit chat --max-model-len 131072``.
    Use ``--set runtime.env.MODE=long`` to edit a nested field. Values are
    parsed as YAML, just like ``catalog endpoint add --runtime``.
    """

    __command__ = 'edit'
    __repeatable_list_options__ = ('fields',)
    name = kw.Value(None, position=1, type=str, required=True, help='Endpoint alias.')
    max_model_len = kw.Value(None, type=int, help='Context window in tokens.')
    max_output_tokens = kw.Value(
        None, type=int, help='Advertised client completion ceiling (metadata only).')
    supports_vision = kw.Value(
        None, type=str, choices=['true', 'false'],
        help='Declare image input support (metadata only).')
    vision_projector = kw.Value(None, type=str,
        help='Enable llama.cpp vision with a projector URL or container file path.')
    vision_cpu = kw.Value(False, isflag=True,
        help='With --vision-projector, keep the vision projector on CPU.')
    disable_vision = kw.Value(False, isflag=True,
        help='Disable llama.cpp vision and advertise supports_vision=false.')
    fields = kw.Value([], nargs='+', type=str, alias=['set'],
                      help='Dotted KEY=VALUE edits, e.g. runtime.max_model_len=131072.')
    ledger = kw.Value(None, type=str, help='Path to the lease ledger SQLite db.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from contextlib import ExitStack
        from copy import deepcopy
        import shlex

        from .commands_leasing import _open_ledger
        from .remote import server_url

        config = cls.cli(argv=argv, data=kwargs)
        path = _catalog_path(config)
        changes = _parse_kv(config.fields)
        if config.max_model_len is not None:
            changes['runtime.max_model_len'] = config.max_model_len
        if config.max_output_tokens is not None:
            changes['max_output_tokens'] = config.max_output_tokens
        if config.supports_vision is not None:
            changes['supports_vision'] = config.supports_vision == 'true'
        projector_change = config.vision_projector is not None or config.disable_vision
        if config.vision_projector is not None and config.disable_vision:
            raise SystemExit('endpoint edit: choose --vision-projector or --disable-vision')
        if config.vision_cpu and config.vision_projector is None:
            raise SystemExit('endpoint edit: --vision-cpu requires --vision-projector')
        if projector_change and 'supports_vision' in changes:
            raise SystemExit('endpoint edit: projector edits set supports_vision themselves')
        if not changes and not projector_change:
            raise SystemExit('endpoint edit: provide a field edit or projector option')

        with ExitStack() as stack:
            ledger = None
            if not config.dry_run:
                if server_url(config):
                    raise SystemExit(
                        'endpoint edit updates a local catalog. Run it with the serving host’s local configuration.'
                    )
                ledger = _open_ledger(config)
                stack.callback(ledger.store.close)
                # Serialize lease admission and the catalog write with the same
                # authority transaction used by acquire/release.
                stack.enter_context(ledger.store.transaction())
            data = load_catalog_source(path)
            if config.name not in data['endpoints']:
                raise SystemExit(_not_found(config.name, data))
            entry = data['endpoints'][config.name]
            before = deepcopy(entry)
            for key, value in changes.items():
                parts = key.split('.')
                if not all(parts):
                    raise SystemExit(f'endpoint edit: invalid field path {key!r}')
                target = entry
                for part in parts[:-1]:
                    target = target.setdefault(part, {})
                    if not isinstance(target, dict):
                        raise SystemExit(f'endpoint edit: {key!r} crosses a field that is not a mapping')
                target[parts[-1]] = value

            if projector_change:
                from ..vision import projector_edit
                try:
                    entry = projector_edit(entry, config.vision_projector, cpu=config.vision_cpu)
                except ValueError as ex:
                    raise SystemExit(f'endpoint edit: {ex}') from ex
                data['endpoints'][config.name] = entry

            if ledger is not None:
                if entry == before:
                    print(f"endpoint '{config.name}' already up to date")
                    return 0
                leases = ledger.active_endpoint_leases(config.name)
                if leases:
                    flags = []
                    for name in ('ledger', 'config_dir', 'data_dir'):
                        value = getattr(config, name)
                        if value:
                            flags.extend((f'--{name.replace("_", "-")}', value))
                    commands = [
                        shlex.join(['infer-stack', 'release', lease.id, '--evict', *flags])
                        for lease in leases
                    ]
                    raise SystemExit(
                        f"endpoint edit: '{config.name}' is in use. To release its leases "
                        "and evict their idle deployments, run:\n  " + '\n  '.join(commands)
                    )
            _save_catalog(path, data, dry_run=config.dry_run)

        if not config.dry_run:
            print(f"edited endpoint '{config.name}' in {path}")
        return 0


class EndpointCloneCLI(_CatalogCommon):
    """Copy an existing endpoint as a new alias, with optional placement/field edits.

    The source is never changed, even if it has a live lease. An existing
    destination must be identical; no force-overwrite path is provided.
    """
    __command__ = 'clone'
    __repeatable_list_options__ = ('fields',)
    source = kw.Value(None, position=1, type=str, required=True, help='Source endpoint alias.')
    name = kw.Value(None, position=2, type=str, required=True, help='New endpoint alias.')
    gpu = kw.Value([], nargs='*', type=int, help='Pin the new endpoint to these physical GPU indices.')
    fields = kw.Value([], nargs='+', type=str, alias=['set'], help='Dotted KEY=VALUE overrides (YAML values).')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.catalog_edit import clone_endpoint

        config = cls.cli(argv=argv, data=kwargs)
        path = _catalog_path(config)
        data = load_catalog_source(path)
        changes = _parse_kv(config.fields)
        if config.gpu:
            if 'placement.gpu_indices' in changes or 'placement' in changes:
                raise SystemExit('endpoint clone: choose --gpu or a placement override')
            changes['placement.gpu_indices'] = list(config.gpu)
        try:
            updated, added = clone_endpoint(data, config.source, config.name, changes)
            _save_catalog(path, updated, dry_run=config.dry_run)
        except (ValueError, TypeError) as ex:
            raise SystemExit(f'endpoint clone: {ex}') from ex
        if not config.dry_run:
            print(f"cloned '{config.source}' as '{config.name}'" if added else
                  f"endpoint '{config.name}' already up to date")
        return 0


class EndpointListCLI(_PathOverridesMixin):
    """List endpoint names."""
    __command__ = 'list'
    catalog = kw.Value(None, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        return _list(cls.cli(argv=argv, data=kwargs), 'endpoints')


class EndpointShowCLI(_PathOverridesMixin):
    """Show an endpoint entry, or all of them when no NAME is given."""
    __command__ = 'show'
    catalog = kw.Value(None, type=str)
    name = kw.Value(None, position=1, type=str,
                      help='Endpoint name; omit to show every endpoint.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        return _show(config, 'endpoints', config.name)


class EndpointRmCLI(_CatalogCommon):
    """Remove one or more endpoints by name."""
    __command__ = 'rm'
    names = kw.Value([], nargs='+', position=1, type=str,
                       help='Endpoint name(s) to remove.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        return _rm(config, 'endpoints', config.names)


class EndpointProvenanceCLI(_PathOverridesMixin):
    """Print configured serving identity as credential-free JSON."""
    __command__ = 'provenance'
    catalog = kw.Value(None, type=str)
    name = kw.Value(None, position=1, type=str, required=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        import json

        from ..leasing.provenance import endpoint_provenance
        from .commands_leasing import _load_catalog

        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        try:
            value = endpoint_provenance(_load_catalog(config).resolve_endpoint(config.name))
        except CatalogError as ex:
            raise SystemExit(str(ex)) from ex
        print(json.dumps(value, sort_keys=True, allow_nan=False))
        return 0


class CatalogEndpointCLI(kw.ModalCLI):
    """Manage catalog endpoints."""
    __command__ = 'endpoint'
    add = EndpointAddCLI
    clone = EndpointCloneCLI
    edit = EndpointEditCLI
    list = EndpointListCLI
    show = EndpointShowCLI
    rm = EndpointRmCLI
    provenance = EndpointProvenanceCLI


# ---------------------------------------------------------------------------
# host {add,list,rm}  (runtime_hosts — ollama daemons)
# ---------------------------------------------------------------------------


class HostAddCLI(_CatalogCommon):
    """Add (or --force overwrite) a runtime host (e.g. an Ollama daemon)."""

    __command__ = 'add'
    name = kw.Value(None, position=1, type=str)
    engine = kw.Value('ollama', type=str, choices=['ollama'])
    gpu = kw.Value([], nargs='*', type=int, help='GPU index/indices.')
    keep_alive = kw.Value(None, type=str, help='Ollama keep_alive, e.g. 5m.')
    num_parallel = kw.Value(None, type=int)
    max_loaded_models = kw.Value(None, type=int)
    context_length = kw.Value(None, type=int)
    image = kw.Value(None, type=str)
    force = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        if not config.name:
            raise SystemExit('host add: NAME is required')
        path = _catalog_path(config)
        data = load_catalog_source(path)
        entry: dict[str, Any] = {'engine': config.engine}
        if config.gpu:
            entry['placement'] = {'gpu_indices': list(config.gpu)}
        settings: dict[str, Any] = {}
        for flag, key in (
            ('keep_alive', 'keep_alive'),
            ('num_parallel', 'num_parallel'),
            ('max_loaded_models', 'max_loaded_models'),
            ('context_length', 'context_length'),
        ):
            if getattr(config, flag) is not None:
                settings[key] = getattr(config, flag)
        if settings:
            entry['settings'] = settings
        if config.image:
            entry['image'] = config.image
        action = _exists_guard(
            data, 'runtime_hosts', config.name, config.force, entry)
        if action == 'unchanged':
            if not config.dry_run:
                print(f"host '{config.name}' already up to date")
            return 0
        data['runtime_hosts'][config.name] = entry
        _save_catalog(path, data, dry_run=config.dry_run)
        if not config.dry_run:
            print(f"added host '{config.name}'")
        return 0


class HostListCLI(_PathOverridesMixin):
    """List runtime-host names."""
    __command__ = 'list'
    catalog = kw.Value(None, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        return _list(cls.cli(argv=argv, data=kwargs), 'runtime_hosts')


class HostRmCLI(_CatalogCommon):
    """Remove one or more runtime hosts by name."""
    __command__ = 'rm'
    names = kw.Value([], nargs='+', position=1, type=str,
                       help='Runtime-host name(s) to remove.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        return _rm(config, 'runtime_hosts', config.names)


class CatalogHostCLI(kw.ModalCLI):
    """Manage runtime hosts (Ollama daemons / placement)."""
    __command__ = 'host'
    add = HostAddCLI
    list = HostListCLI
    rm = HostRmCLI


# ---------------------------------------------------------------------------
# bundle {add,list,rm}
# ---------------------------------------------------------------------------


class BundleAddCLI(_CatalogCommon):
    """Add (or --force overwrite) a bundle: a named group of endpoints."""

    __command__ = 'add'
    name = kw.Value(None, position=1, type=str)
    members = kw.Value([], nargs='*', position=2, type=str)
    force = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        members = list(config.members or [])
        if not config.name or not members:
            raise SystemExit('bundle add: NAME and at least one endpoint required')
        path = _catalog_path(config)
        data = load_catalog_source(path)
        action = _exists_guard(
            data, 'bundles', config.name, config.force, members)
        if action == 'unchanged':
            if not config.dry_run:
                print(f"bundle '{config.name}' already up to date")
            return 0
        data['bundles'][config.name] = members
        _save_catalog(path, data, dry_run=config.dry_run)
        if not config.dry_run:
            print(f"added bundle '{config.name}' -> {', '.join(members)}")
        return 0


class BundleListCLI(_PathOverridesMixin):
    """List bundle names."""
    __command__ = 'list'
    catalog = kw.Value(None, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        return _list(cls.cli(argv=argv, data=kwargs), 'bundles')


class BundleRmCLI(_CatalogCommon):
    """Remove one or more bundles by name."""
    __command__ = 'rm'
    names = kw.Value([], nargs='+', position=1, type=str,
                       help='Bundle name(s) to remove.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        return _rm(config, 'bundles', config.names)


class CatalogBundleCLI(kw.ModalCLI):
    """Manage endpoint bundles."""
    __command__ = 'bundle'
    add = BundleAddCLI
    list = BundleListCLI
    rm = BundleRmCLI


# ---------------------------------------------------------------------------
# top-level catalog modal
# ---------------------------------------------------------------------------


class CatalogRevisionsCLI(RemoteOptions, _PathOverridesMixin):
    """List approved remote revisions, or retrieve one source for review."""

    __command__ = 'revisions'
    revision = kw.Value(None, position=1, type=str, help='Optional immutable revision SHA256 to retrieve.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        import json

        from . import remote

        config = cls.cli(argv=argv, data=kwargs)
        if not remote.server_url(config):
            raise SystemExit('catalog revisions requires a control server')
        resource = '/v1/catalog/revisions'
        if config.revision:
            if len(config.revision) != 64 or any(c not in '0123456789abcdef' for c in config.revision):
                raise SystemExit('revision must be a catalog SHA256')
            resource += '/' + config.revision
        print(json.dumps(remote.client(config).request('GET', resource), indent=2))
        return 0


class CatalogPublishCLI(RemoteOptions, _PathOverridesMixin):
    """Approve a reviewed YAML catalog for future remote requests."""

    __command__ = 'publish'
    source = kw.Value(None, position=1, type=str, help='Reviewed catalog YAML path.')
    base_revision = kw.Value(None, type=str, help='Required current approved SHA256; prevents overwriting another edit.')
    idempotency_key = kw.Value(None, type=str, help='Stable identity for retries of this exact approval.')
    timeout = kw.Value(60, type=float)
    dry_run = kw.Value(False, isflag=True, help='Validate locally and print the proposed revision.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        import json

        from ..control.catalog import validate_source
        from ..leasing.profile import canonical_digest
        from . import remote

        config = cls.cli(argv=argv, data=kwargs)
        if not config.source:
            raise SystemExit('catalog publish requires a reviewed YAML path')
        source = yaml.safe_load(Path(config.source).expanduser().read_text())
        validate_source(source)
        if config.dry_run:
            print(json.dumps({'catalog_revision': canonical_digest(source), 'endpoints': sorted(source.get('endpoints', {}))}, indent=2))
            return 0
        if not remote.server_url(config):
            raise SystemExit('catalog publish requires a control server; local catalog edits remain file-based')
        if not config.base_revision:
            raise SystemExit('catalog publish requires --base-revision from catalog revisions')
        client = remote.client(config)
        operation = client.request('POST', '/v1/catalog/revisions', key=config.idempotency_key,
                                   payload={'base_revision': config.base_revision, 'source': source})
        completed = client.wait(operation['id'], timeout=config.timeout)
        print(json.dumps({'operation_id': operation['id'], **completed['result']}, indent=2))
        return 0


class CatalogBreezeCLI(_CatalogCommon):
    """Register two pinned Breeze replicas and the named standing bundles."""
    __command__ = 'breeze'
    model_dir = kw.Value(None, type=str, required=True, help='Existing pinned Breeze model directory.')
    voices_dir = kw.Value(None, type=str, required=True, help='Existing authorized voice references directory.')
    qwen = kw.Value(None, type=str, help='Existing managed text endpoint for mixed and chat-only bundles.')
    gpus = kw.Value('0,1', type=str, help='Exactly two distinct local GPU indices; first is the retained Breeze replica.')
    fast = kw.Value(False, isflag=True, help='Enable the Breeze fast path.')
    pin_qwen = kw.Value(False, isflag=True, help='Explicitly pin an unpinned vLLM/llama.cpp Qwen endpoint to the second GPU.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing import breeze
        config = cls.cli(argv=argv, data=kwargs)
        path = _catalog_path(config)
        data = load_catalog_source(path)
        try:
            gpus = [int(s) for s in config.gpus.split(',')]
            if len(gpus) != 2 or len(set(gpus)) != 2 or min(gpus) < 0:
                raise ValueError('give two distinct nonnegative GPU indices')
            if config.qwen:
                ep = Catalog.from_dict(data).endpoints.get(config.qwen)
                if ep is None or ep.external is not None or ep.protocol not in ('chat', 'completions'):
                    raise ValueError('--qwen must name an existing managed text endpoint')
                if ep.engine in ('vllm', 'llama.cpp'):
                    current = ep.placement.get('gpu_indices')
                    if current is None and config.pin_qwen:
                        data['endpoints'][config.qwen].setdefault('placement', {})['gpu_indices'] = [gpus[1]]
                    elif current != [gpus[1]]:
                        raise ValueError(f'Qwen must be pinned to GPU {gpus[1]} for reversible switches; use --pin-qwen for an unpinned endpoint or adjust --gpus')
                elif ep.engine == 'ollama':
                    if Catalog.from_dict(data).hosts[ep.host].gpu_indices != [gpus[1]]:
                        raise ValueError(f'pin the Qwen Ollama host to GPU {gpus[1]} first')
                else:
                    raise ValueError('unsupported Qwen engine for these bundles')
            fragment = breeze.catalog_fragment(gpus, str(Path(config.model_dir).expanduser().resolve()),
                                               str(Path(config.voices_dir).expanduser().resolve()),
                                               qwen=config.qwen, fast=config.fast)
            updated, added = merge_catalog_fragment(data, fragment)
        except (ValueError, CatalogError) as ex:
            raise SystemExit(str(ex)) from ex
        _save_catalog(path, updated, dry_run=config.dry_run)
        if not config.dry_run:
            print('added: ' + (', '.join(added) or '(already registered)'))
        return 0


class CatalogModalCLI(kw.ModalCLI):
    """Edit the user serving catalog (models / endpoints / hosts / bundles)."""

    __command__ = 'catalog'

    init = CatalogInitCLI
    suggest = CatalogSuggestCLI
    import_preset = CatalogImportCLI
    breeze = CatalogBreezeCLI
    path = CatalogPathCLI
    show = CatalogShowCLI
    validate = CatalogValidateCLI
    edit = CatalogEditCLI
    model = CatalogModelCLI
    endpoint = CatalogEndpointCLI
    host = CatalogHostCLI
    bundle = CatalogBundleCLI
    revisions = CatalogRevisionsCLI
    publish = CatalogPublishCLI
