"""Meta / introspection subcommands.

Hosts commands that report on infer-stack itself rather than render or run a
deployment:

* ``infer-stack version``      — print the installed package version.
* ``infer-stack config paths`` — show the config / data / bind-mount paths
  infer-stack reads and writes, with an exists/missing status for each
  (analogous to ``aivm config paths``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import kwconf as kw

from .. import __version__
from ..paths import config_root, data_root, settings_path
from .context import _apply_path_overrides
from .options import _PathOverridesMixin


class VersionCLI(kw.Config):
    """Print the installed infer-stack version."""

    __command__ = 'version'

    @classmethod
    def main(cls, argv=True, **kwargs):
        cls.cli(argv=argv, data=kwargs)
        print(f'infer-stack {__version__}')
        return 0


# ---------------------------------------------------------------------------
# help tree — the whole command surface at a glance (cf. `aivm help tree`)
# ---------------------------------------------------------------------------


def _iter_subcommands(modal: Any):
    """(name, cls) for each registered subcommand of a ModalCLI class."""
    out: dict[str, Any] = {}
    for attr, val in vars(modal).items():
        if attr.startswith('_'):
            continue
        if isinstance(val, type) and issubclass(
            val, (kw.Config, kw.ModalCLI)
        ):
            name = getattr(val, '__command__', None) or attr.replace('_', '-')
            out[name] = val
    return sorted(out.items())


def _doc_one_line(cls: Any) -> str:
    doc = (getattr(cls, '__doc__', None) or '').strip()
    if not doc:
        doc = (getattr(cls, 'description', '') or '').strip()
    line = doc.splitlines()[0].strip() if doc else ''
    return line.replace('``', '').replace('`', '')  # drop rST backticks


def _is_group(sub: Any) -> bool:
    return isinstance(sub, type) and issubclass(sub, kw.ModalCLI)


def _build_tree(modal: Any, node: Any) -> None:
    """Attach each subcommand of ``modal`` to a rich Tree ``node``."""
    from rich.text import Text

    for name, sub in _iter_subcommands(modal):
        label = Text()
        # Groups (submodals) in bold cyan, runnable leaves in green; the
        # one-line description trails in dim. Built from Text segments (not
        # markup) so brackets/backticks in docstrings can't break rendering.
        label.append(name, style='bold cyan' if _is_group(sub) else 'green')
        desc = _doc_one_line(sub)
        if desc:
            label.append('  ')
            label.append(desc, style='dim')
        child = node.add(label)
        if _is_group(sub):
            _build_tree(sub, child)


class HelpTreeCLI(kw.Config):
    """Print the full nested command tree with one-line descriptions."""

    __command__ = 'tree'

    @classmethod
    def main(cls, argv=True, **kwargs):
        cls.cli(argv=argv, data=kwargs)
        from rich.console import Console
        from rich.text import Text
        from rich.tree import Tree

        from infer_stack.cli import ManageCLI

        tree = Tree(Text('infer-stack', style='bold'))
        _build_tree(ManageCLI, tree)
        Console().print(tree)
        return 0


class HelpModalCLI(kw.ModalCLI):
    """Help utilities (use ``infer-stack <command> --help`` for per-command help)."""

    __command__ = 'help'

    tree = HelpTreeCLI


def _path_status(path: Path) -> str:
    try:
        if path.exists():
            return 'exists'
    except PermissionError:
        return 'permission-denied'
    except OSError as ex:
        return f'error:{ex.__class__.__name__}'
    return 'missing'


def _entry(label: str, path: Path, *, kind: str) -> dict[str, str]:
    return {
        'label': label,
        'kind': kind,
        'status': _path_status(path),
        'path': str(path),
    }


def _foreign_owner(path: Path, *, limit: int = 5000) -> int | None:
    """The uid of the first file under ``path`` another user owns, or ``None``.

    Engines run as root in their containers (vLLM, Ollama), so the caches
    they fill are root's, and removing a data root then fails with
    "permission denied". Bounded: at most ``limit`` entries are looked at.

    >>> import tempfile
    >>> _foreign_owner(Path(tempfile.mkdtemp())) is None
    True
    """
    import os

    me = os.getuid()
    seen = 0
    try:
        for root, dirs, files in os.walk(path):
            for name in (*dirs, *files):
                seen += 1
                try:
                    owner = os.lstat(os.path.join(root, name)).st_uid
                except OSError:
                    continue
                if owner != me:
                    return owner
                if seen >= limit:
                    return None
    except OSError:
        return None
    return None


def _state_entry(label: str, path: Path) -> dict[str, str]:
    """A state directory, flagged when another user (root) owns files in it."""
    entry = _entry(label, path, kind='dir')
    if entry['status'] == 'exists':
        owner = _foreign_owner(path)
        if owner is not None:
            entry['status'] = 'foreign-owned'
            entry['owner'] = str(owner)
    return entry


def _status_style(status: str) -> str:
    if status == 'exists':
        return 'green'
    if status == 'missing':
        return 'yellow'
    if status == 'glob':
        return 'cyan'
    return 'red'  # error:* / permission-denied


def _render_plain(groups: dict) -> None:
    print('infer-stack paths')
    for group, entries in groups.items():
        print(f'{group}:')
        for e in entries:
            print(
                f'  {e["label"]} ({e["kind"]}, {e["status"]}): {e["path"]}'
            )


def _render_rich(groups: dict, console) -> None:
    from rich.table import Table
    from rich.text import Text

    console.print('[bold]infer-stack paths[/bold]')
    for group, entries in groups.items():
        table = Table(
            title=group,
            title_justify='left',
            title_style='bold magenta',
            box=None,
            header_style='dim',
            pad_edge=False,
            padding=(0, 2, 0, 0),
        )
        table.add_column('name', style='cyan', no_wrap=True)
        table.add_column('kind', style='dim')
        table.add_column('status', no_wrap=True)
        table.add_column('path', overflow='fold')
        for e in entries:
            status = e['status']
            if status == 'exists':
                path_text = Text(e['path'])
            elif status == 'missing':
                path_text = Text(e['path'], style='dim')
            else:
                path_text = Text(e['path'], style='red')
            table.add_row(
                e['label'],
                e['kind'],
                Text(status, style=_status_style(status)),
                path_text,
            )
        console.print(table)


class ConfigPathsCLI(_PathOverridesMixin):
    """Show the config, data, and bind-mount paths infer-stack uses.

    Reports the editable config files under ``config_root()`` plus the
    resolved rendered-artifact and bind-mount locations (``generated_dir``,
    ``runtime_dir``, and the ``state.*`` caches). A group selector preserves
    the readable status inventory. A *single path* selector (for example,
    ``infer-stack paths runtime_dir``) prints exactly one absolute pathname,
    without headings, status annotations or terminal formatting, so it is safe
    to use in command substitution. ``--json`` emits metadata for the entry.
    Honours ``--config-dir`` / ``--data-dir`` and their environment overrides.
    """

    __command__ = 'paths'

    target: Any = kw.Value(
        'all',
        position=1,
        help='Group (all/config/data/leasing) or one path (e.g. runtime_dir).',
    )
    json: Any = kw.Value(
        False,
        isflag=True,
        help='Emit the path groups as JSON instead of human-readable text.',
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)

        target = str(config.target or 'all').strip().lower()
        groups_only = {'all', 'config', 'data', 'leasing'}
        # Keep the group inventory stable, including its human-readable labels.
        # Aliases provide the more descriptive names in scripting contexts.
        aliases = {
            'runtime_dir': 'runtime',
            'catalog': 'catalog.yaml',
            'config_dir': 'config_root',
            'data_dir': 'data_root',
            'compose_file': 'docker-compose.yml',
        }
        if target not in groups_only:
            name = aliases.get(target, target)
            from ..config import default_state_paths

            known = {
                'config_root': (config_root(), 'dir'),
                'settings.yaml': (settings_path(), 'file'),
                'catalog.yaml': (config_root() / 'catalog.yaml', 'file'),
                'data_root': (data_root(), 'dir'),
                **{key: (Path(value), 'dir')
                   for key, value in default_state_paths().items()},
                'ledger': (data_root() / 'leasing' / 'ledger.db', 'file'),
                'compose_dir': (data_root() / 'leasing' / 'compose', 'dir'),
                'docker-compose.yml': (
                    data_root() / 'leasing' / 'compose' / 'docker-compose.yml', 'file'),
                'litellm_config.yaml': (
                    data_root() / 'leasing' / 'compose' / 'litellm_config.yaml', 'file'),
                'env (secrets)': (
                    data_root() / 'leasing' / 'compose' / '.env', 'file'),
                'compose_state': (
                    data_root() / 'leasing' / 'compose' / 'leasing-compose-state.json', 'file'),
            }
            if name not in known:
                raise SystemExit(
                    f'Unknown path group or entry {target!r}. '
                    'Run `infer-stack paths` to see available entries.'
                )
            # Do not recursively walk an entire model directory to answer a
            # scalar path query. The status inventory still checks ownership.
            path, kind = known[name]
            entry = _entry(name, path.expanduser().absolute(), kind=kind)
            print(json.dumps(entry, indent=2) if config.json else entry['path'])
            return 0

        groups: dict[str, list[dict[str, str]]] = {}
        if target in {'all', 'config'}:
            groups['config'] = [
                _entry('config_root', config_root(), kind='dir'),
                _entry('settings.yaml', settings_path(), kind='file'),
                _entry('catalog.yaml', config_root() / 'catalog.yaml',
                       kind='file'),
            ]
        if target in {'all', 'data'}:
            from ..config import default_state_paths

            groups['data'] = [
                _entry('data_root', data_root(), kind='dir'),
                *(_state_entry(name, Path(path))
                  for name, path in default_state_paths().items()),
            ]
        if target in {'all', 'leasing'}:
            compose_dir = data_root() / 'leasing' / 'compose'
            groups['leasing'] = [
                _entry(
                    'ledger', data_root() / 'leasing' / 'ledger.db', kind='file'
                ),
                _entry('compose_dir', compose_dir, kind='dir'),
                _entry(
                    'docker-compose.yml',
                    compose_dir / 'docker-compose.yml',
                    kind='file',
                ),
                _entry(
                    'litellm_config.yaml',
                    compose_dir / 'litellm_config.yaml',
                    kind='file',
                ),
                _entry('env (secrets)', compose_dir / '.env', kind='file'),
                _entry(
                    'compose_state',
                    compose_dir / 'leasing-compose-state.json',
                    kind='file',
                ),
            ]

        if config.json:
            print(json.dumps(groups, indent=2))
            return 0

        from rich.console import Console

        console = Console()
        if console.is_terminal:
            _render_rich(groups, console)
        else:
            _render_plain(groups)
        foreign = [e for entries in groups.values() for e in entries
                   if e['status'] == 'foreign-owned']
        if foreign:
            import os

            print('\nforeign-owned: an engine container (running as root) wrote '
                  'these, so deleting them as you fails; to take them back:')
            for e in foreign:
                print(f"  docker run --rm -v {e['path']}:/d busybox "
                      f"chown -R {os.getuid()}:{os.getgid()} /d")
        return 0


# ---------------------------------------------------------------------------
# config settings: durable defaults (backend, data_dir) in settings.yaml
# ---------------------------------------------------------------------------

# The settings the leasing world honors. One registry drives `config init`'s
# prompts, `config set`'s validation, and the help — so adding a setting here is
# enough for `config init` to ask about it (no separate prompt to wire up).
@dataclass(frozen=True)
class _Setting:
    key: str
    label: str          # short prompt label shown by `config init`
    help: str           # one-line description (config set / KNOWN_SETTINGS)
    kind: str           # 'path' | 'choice' | 'bool'
    default: object = None
    choices: tuple = ()


_SETTINGS: tuple[_Setting, ...] = (
    _Setting(
        'data_dir', 'Data dir (docker-mounted weight/state)',
        'Where docker-mounted state lives (overrides the XDG default).',
        'path',
    ),
    _Setting(
        'backend', 'Default backend',
        'Default serving backend (compose | kubeai | null).',
        'choice', 'compose', ('compose', 'kubeai', 'null'),
    ),
    _Setting(
        'litellm', 'Render the LiteLLM gateway (one OpenAI base_url for all aliases)',
        'Render the LiteLLM gateway with the compose stack (true | false). On by '
        'default; turn off for a lean stack where Open WebUI talks to the '
        'upstreams (e.g. an Ollama daemon) directly.',
        'bool', True,
    ),
    _Setting(
        'ui', 'Manage an Open WebUI alongside the stack',
        'Render a managed Open WebUI with the compose stack (true | false).',
        'bool', True,
    ),
    _Setting(
        'skip_display_gpus', 'Skip display-attached GPUs (leave the monitor GPU free)',
        'Skip display-attached GPUs during placement (true | false). Off by '
        'default — every GPU is used; turn on to leave a monitor GPU free.',
        'bool', False,
    ),
    _Setting(
        'reverse_proxy', 'Front the stack with a single-port HTTP reverse proxy',
        'Front the gateway + UI with one HTTP reverse proxy — UI at /, API at '
        '/v1 (true | false, or a {enabled, port, config_path} block via '
        '`config edit`). No TLS/auth — localhost / trusted networks only.',
        'bool', False,
    ),
    _Setting(
        'dynamic_routing', 'Manage gateway routes live via the admin API (+Postgres)',
        'Manage the LiteLLM gateway routes live via its admin API against a '
        'Postgres model store, instead of a static config file (true | false). '
        'Off by default. When on, each deployment gets its own upstream so '
        'same-model --dedicated deployments land on distinct GPUs, with no '
        'gateway recreation/blip.',
        'bool', False,
    ),
)

# Keys the leasing world actually honors (others are allowed but warned about).
# `config init` prompts for and persists exactly these.
KNOWN_SETTINGS = {s.key: s.help for s in _SETTINGS}
# Optional and backend-specific keys `config init` does not prompt for but
# `config set` recognizes without a warning (see docs/operations.md and
# docs/kubeai-backend.md).
BACKEND_SETTINGS = {
    'litellm_image': (
        'Override the managed LiteLLM gateway image (full image reference). '
        'Null restores the bundled pin. Use config apply, or acquire at quiescence.'
    ),
    'litellm_anthropic_transport': (
        'Messages translation transport: chat-completions (default) or auto '
        '(LiteLLM chooses). Null restores the default. Use config apply.'
    ),
    'postgres_dsn_file': 'Private PostgreSQL authority DSN file; install infer-stack[postgres]. Default is local SQLite.',
    'server_url': 'Canonical infer-stack control API URL for remote client verbs.',
    'server_token_file': 'Private client control credential file path.',
    'server_ca_file': 'Trusted CA PEM path for the control API TLS certificate.',
    'kubeconfig':
        'Private administrative kubeconfig path used by infer-stack Kubernetes '
        'and Helm commands. Explicit command kubeconfig flags take precedence.',
    'kubeai_namespace':
        'Kubernetes namespace the KubeAI chart is installed in '
        '(default: kubeai).',
    'kubeai_base_url':
        'KubeAI gateway OpenAI base URL (default: '
        'http://127.0.0.1:8000/openai/v1 — the '
        '`kubectl port-forward svc/kubeai 8000:80` shape).',
    'kubeai_resource_profile':
        'Fallback KubeAI resourceProfiles name for catalog endpoints whose '
        'runtime omits resource_profile.',
    'kubeai_gateway_upstream':
        'URL the LiteLLM gateway uses to reach KubeAI (default: the kubeai '
        "Service's cluster IP, reachable from a cluster node; set an ingress "
        'URL when the gateway runs off the cluster).',
    'kubeai_gateway':
        'Where the LiteLLM gateway runs: `host` (default; a Compose project on '
        'this host) or `cluster` (a Deployment + NodePort Service in the KubeAI '
        'namespace, reachable from every node).',
    'kubeai_gateway_node_port':
        'NodePort of the in-cluster gateway (default: 30442).',
    'kubeai_gateway_url':
        'Where clients reach the in-cluster gateway, e.g. an ingress URL '
        "(default: the first node's address on the NodePort).",
}


def _as_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


class ConfigInitCLI(_PathOverridesMixin):
    """Set up the durable settings (data dir + default backend).

    Prompts for each setting and shows them for confirmation before writing. Use
    ``--yes`` for non-interactive scripting (accepts the provided flags /
    current values / defaults without prompting); the same non-interactive path
    is taken automatically when stdin is not a TTY.

    Re-running edits the existing config in place — it keeps your other settings
    and just re-confirms the data dir and backend (or hand-edit the file with
    ``infer-stack config edit``). Pass ``--fresh`` to discard the existing config
    and start from defaults.
    """

    __command__ = 'init'
    yes = kw.Value(
        False, isflag=True, alias=['y'],
        help='Non-interactive: write without prompting/confirming.',
    )
    fresh = kw.Value(
        False, isflag=True,
        help='Start over: ignore any existing config and write a clean one from '
        'defaults (discards other persisted settings too).',
    )
    backend = kw.Value(
        None, type=str, choices=['compose', 'kubeai', 'null'],
        help='Preset the default backend (skips that prompt).',
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        import sys

        from ..paths import (
            data_root,
            load_settings,
            save_settings,
            settings_path,
        )

        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        path = settings_path()
        existing = load_settings()

        # Tell the user, every time, which mode this is (and how else to edit).
        if config.fresh and existing:
            print(f'config init: starting fresh — replacing the config at {path}')
        elif existing:
            print(f'config init: editing the existing config at {path} '
                  '(or hand-edit it with `infer-stack config edit`)')
        else:
            print(f'config init: initializing a new config from scratch ({path})')

        # On --fresh, ignore the old file entirely (clean slate); otherwise keep
        # other settings and seed the proposals from the current values.
        base: dict = {} if config.fresh else dict(existing)
        seed: dict = {} if config.fresh else existing
        # Flags `config init` exposes directly (the rest are prompt/default only).
        flags = {'data_dir': config.data_dir, 'backend': config.backend}

        def _proposed(s: _Setting):
            # explicit flag > current setting > sensible default.
            if flags.get(s.key) is not None:
                return flags[s.key]
            if s.key in seed:
                return seed[s.key]
            # data_root() resolves --data-dir override / $env / setting / XDG.
            return str(data_root()) if s.key == 'data_dir' else s.default

        values = {s.key: _proposed(s) for s in _SETTINGS}

        interactive = (
            not config.yes and sys.stdin.isatty() and sys.stdout.isatty()
        )
        if interactive:
            from rich.console import Console
            from rich.prompt import Confirm, Prompt
            from rich.table import Table

            console = Console()
            for s in _SETTINGS:
                cur = values[s.key]
                if s.kind == 'bool':
                    values[s.key] = Confirm.ask(s.label, default=_as_bool(cur))
                elif s.kind == 'choice':
                    values[s.key] = Prompt.ask(
                        s.label, choices=list(s.choices), default=str(cur)
                    )
                else:
                    values[s.key] = Prompt.ask(s.label, default=str(cur))
            table = Table(show_header=True, header_style='bold')
            table.add_column('setting')
            table.add_column('value', style='green')
            for s in _SETTINGS:
                table.add_row(s.key, str(values[s.key]))
            console.print(table)
            if not Confirm.ask(f'Write these to {path}?', default=True):
                console.print('[yellow]aborted — nothing written[/]')
                return 0

        # Normalize bools so they persist as YAML true/false (not strings).
        for s in _SETTINGS:
            if s.kind == 'bool':
                values[s.key] = _as_bool(values[s.key])
        base.update(values)
        save_settings(base)
        print(f'wrote settings -> {path}')
        print('next: `infer-stack catalog suggest --apply` (a catalog sized to this '
              "host's GPUs), then `infer-stack acquire <endpoint>`")
        return 0


class ConfigSetCLI(_PathOverridesMixin):
    """Persist a durable default, e.g. ``config set backend compose``."""

    __command__ = 'set'
    key = kw.Value(None, position=1, type=str)
    value = kw.Value(None, position=2, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        import yaml

        from ..paths import load_settings, save_settings

        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        if not config.key or config.value is None:
            raise SystemExit('config set: KEY and VALUE are required')
        if config.key not in KNOWN_SETTINGS and config.key not in BACKEND_SETTINGS:
            known = sorted({**KNOWN_SETTINGS, **BACKEND_SETTINGS})
            print(f"warning: '{config.key}' is not a recognized setting "
                  f'(known: {", ".join(known)})')
        settings = load_settings()
        value = yaml.safe_load(config.value)
        if config.key == 'litellm_anthropic_transport':
            from ..leasing.profile import ANTHROPIC_TRANSPORTS
            if value is not None and value not in ANTHROPIC_TRANSPORTS:
                raise SystemExit('litellm_anthropic_transport must be auto, chat-completions, or null')
        settings[config.key] = value
        path = save_settings(settings)
        print(f"set {config.key} = {settings[config.key]!r}  ({path})")
        if config.key in ('litellm_image', 'litellm_anthropic_transport'):
            print('Saved; use `infer-stack config status` to compare with effective gateway '
                  'settings, then `infer-stack config apply` to restart the gateway.')
        return 0


class ConfigGetCLI(_PathOverridesMixin):
    """Print one setting's value (or all settings)."""

    __command__ = 'get'
    key = kw.Value(None, position=1, type=str)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..paths import load_settings

        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        settings = load_settings()
        if config.key:
            if config.key not in settings:
                raise SystemExit(f"'{config.key}' is not set")
            print(settings[config.key])
        else:
            for k, v in settings.items():
                print(f'{k}={v}')
        return 0


class ConfigShowCLI(_PathOverridesMixin):
    """Show the persisted settings and where they live."""

    __command__ = 'show'

    @classmethod
    def main(cls, argv=True, **kwargs):
        import yaml

        from ..paths import load_settings, settings_path
        from .commands_catalog import _print_yaml

        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        settings = load_settings()
        print(f'# {settings_path()}')
        if settings:
            _print_yaml(yaml.safe_dump(settings, sort_keys=False))
        else:
            print('(no settings yet — `infer-stack config set …`)')
        return 0


class ConfigEditCLI(_PathOverridesMixin):
    """Open settings.yaml in $EDITOR."""

    __command__ = 'edit'

    @classmethod
    def main(cls, argv=True, **kwargs):
        import os
        import subprocess

        from ..paths import save_settings, settings_path

        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        path = settings_path()
        if not path.exists():
            save_settings({})
        subprocess.run([*os.environ.get('EDITOR', 'vi').split(), str(path)],
                       check=False)
        return 0


from .commands_leasing import ConfigApplyCLI, ConfigPublishCLI, ConfigStatusCLI  # noqa: E402


class ConfigModalCLI(kw.ModalCLI):
    """Inspect + manage infer-stack configuration (paths + durable settings)."""

    __command__ = 'config'

    init = ConfigInitCLI
    paths = ConfigPathsCLI
    show = ConfigShowCLI
    set = ConfigSetCLI
    get = ConfigGetCLI
    edit = ConfigEditCLI
    publish = ConfigPublishCLI
    status = ConfigStatusCLI
    apply = ConfigApplyCLI
