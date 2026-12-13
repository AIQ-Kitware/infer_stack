"""Optional Textual TUI to monitor and control the leasing stack.

A multi-pane dashboard built to be approachable for someone who has never
touched infer-stack. Each pane carries its own one-line description, its own
action buttons, and (for the heavy ones) collapses with a click so it isn't
polled while hidden:

* **Catalog** (left) — the models + endpoints you can run; Acquire the selected
  endpoint (double-click a row, press Enter, or the Acquire button — a lone
  click only highlights, so a stray click never brings one up), Suggest a set
  sized to your GPUs, Browse known profiles, or add one by hand. Ctrl+click a served endpoint to open
  it in Open WebUI.
* **Leases** + **Deployments** (center) — the live ledger (desired *state* vs what's
  actually *running*, and which GPUs), with Release / Evict / Clean-up.
* **runtime** — a collapsible pane with **Logs**, **Instances** (what
  ``infer-stack ps`` shows: containers or pods, status, what each serves,
  ports) and **Control** (Apply / Down) tabs, on either backend (collapsed by
  default; ``c`` toggles it).
* **system** — live ``nvidia-smi`` GPUs + host CPU/mem (collapsed by default).
* **API** — send a diagnostic prompt to a *ready* model.
* **Chat** — ephemeral multi-turn streaming conversations through LiteLLM.

Responsiveness: refresh runs on a worker thread, only the visible tab / expanded
pane's expensive data is polled, and docker's own ``up``/``down`` output is
captured into the logs pane instead of bleeding onto the terminal. The log
source (``proc_factory``) and HTTP client (``http``) are injectable, so the app
is fully exercisable headless via Textual's pilot.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast

from rich.markup import escape as escape_markup
from textual import events, work
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.coordinate import Coordinate
from textual.css.query import NoMatches
from textual.lazy import Lazy
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widget import Widget
from textual.widgets import (
    Button,
    Collapsible,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

if TYPE_CHECKING:
    from .tui_chat import ChatPane

from . import __version__
from . import cli_equivalent as cli
from .cli.commands_leasing import (
    _gpu_label,
    _lease_ttl,
    _placement_view,
    _running_label,
)
from .leasing import DeploymentState, LeaseState
from .log_filter import compact_litellm_tracebacks

ALL_SERVICES = ''  # the Select value meaning "every service"
# The Select value meaning "every service EXCEPT the gateway". This is the
# default view: LiteLLM emits a line per proxied request, so on a busy host it
# scrolls the engine output -- which is where errors actually appear -- off the
# pane before anyone can read it. The gateway's own logs are one selection away
# when they are what you want.
ENGINE_SERVICES = '\x00engines'
# What `_resolve_log_target` returns when a view has nothing to follow. Not
# None: None means "every instance".
NO_LOG_TARGET = object()


# Textual renamed the blank Select sentinel between API generations (``NULL``
# and ``BLANK``). Keep the TUI compatible with both instead of pinning the
# entire project to one Textual minor release. Identity comparison is required
# because the sentinel is not a user value.
#
# Presence alone is not enough: Textual 8.x keeps ``Select.BLANK`` as the
# deprecated *boolean* ``False`` while the real sentinel is ``Select.NULL``,
# and assigning ``False`` raises ``InvalidSelectValueError``. So take the first
# candidate that is an actual sentinel object rather than a bool.
#: Title of the tab that shows what the TUI itself did, and its errors.
APP_LOG_TAB_TITLE = 'TUI log'
# The top-level tabs, in order: keys 1-6 and the command palette reach them.
TOP_TABS = (('Dashboard', 'tab-dashboard'), ('API', 'tab-api'), ('TUI settings', 'tab-ui'),
            ('Settings', 'tab-settings'), (APP_LOG_TAB_TITLE, 'tab-applog'),
            ('Chat', 'tab-chat'))

#: The docker log pane shows at most this many lines (RichLog ``max_lines``).
LOG_PANE_LINES = 2000
#: How often streamed log lines are drawn: in one batch, not one UI message per
#: line (which capped a loading engine's log at ~1800 lines/s).
LOG_DRAIN_S = 0.1
#: At most this many lines per drain: RichLog costs ~0.1 ms a line, and 2000 in
#: one tick stalled the UI for 218 ms. The rest waits for the next tick.
LOG_DRAIN_LINES = 200
#: A UI-thread stall at least this long is reported, with what was running.
STALL_REPORT_S = 0.5

#: What a running background action is doing, shown in the activity line, by
#: worker method. A worker not listed here (the refresh, log streams) is
#: routine and shows nothing.
ACTIVITY_VERBS = {
    '_do_acquire': 'acquiring',
    '_do_release': 'releasing',
    '_do_release_all': 'releasing all leases',
    '_do_evict': 'evicting',
    '_do_evict_all': 'evicting idle deployments',
    '_do_cleanup': 'cleaning up the ledger',
    '_do_apply': 'applying',
    '_do_compose': 'docker compose',
    '_do_kube_doctor': 'checking Kubernetes readiness',
    '_prepare_node_action': 'inspecting node',
    '_do_node_action': 'updating node',
    '_save_endpoint': 'saving endpoint',
    '_prepare_workload': 'planning workload',
    '_apply_workload': 'switching workload',
    '_do_suggest': 'inspecting GPUs for a suggestion',
    '_prepare_profile_browser': 'discovering known profiles',
    '_import_profile': 'importing known profile',
    '_prepare_endpoint_editor': 'inspecting GPUs',
    '_do_api_send': 'waiting for the model',
    '_do_api_test_all': 'testing every model',
    '_do_api_list': 'listing models',
}
SPINNER = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'


def activity_label(description: str) -> str | None:
    """``'acquiring qwen'`` from a worker description like ``_do_acquire('qwen')``.

    Example:
        >>> # xdoctest: +REQUIRES(module:textual)
        >>> activity_label("_do_acquire('qwen')")
        'acquiring qwen'
        >>> activity_label('_do_apply()')
        'applying'
        >>> activity_label('_refresh_bg()') is None
        True
    """
    import re

    method, _, rest = str(description).partition('(')
    verb = ACTIVITY_VERBS.get(method.strip())
    if verb is None:
        return None
    first = re.match(r"\s*'([^']*)'", rest)
    return f'{verb} {first.group(1)}' if first else verb

SELECT_BLANK = next(
    (
        candidate
        for candidate in (getattr(Select, 'NULL', None), getattr(Select, 'BLANK', None))
        if candidate is not None and not isinstance(candidate, bool)
    ),
    None,
)


def _why(ex: BaseException) -> str:
    """A failure for the status line: a refused runtime command the way the
    CLI says it (its words, a hint), anything else as it reads."""
    import subprocess

    if isinstance(ex, subprocess.CalledProcessError):
        from .cli import runtime_failure

        return ' — '.join(line.strip() for line in runtime_failure(ex).splitlines())
    return str(ex)


def _select_is_blank(value: object) -> bool:
    return value is SELECT_BLANK


SELECT_MARK = '✓'  # multi-select marker in the leases/deployments tables
DEFAULT_THEME = 'textual-dark'


class _EndpointTable(DataTable):
    """Catalog table with deliberate endpoint activation gestures.

    Cell metadata gives us the exact row without screen-coordinate hit testing.
    Real terminal events normally carry Textual's click ``chain`` value, but the
    test Pilot intentionally bypasses the App click-chain upgrader.  Keep a tiny
    row-local timing fallback so two quick clicks on the same rendered row behave
    identically in tests and in terminals that don't report a native chain.
    """

    def _row_from_event(self, event: events.Click) -> int | None:
        try:
            row = event.style.meta.get('row', -1)
        except Exception:  # noqa: BLE001 - off-content clicks have no cell meta
            return None
        return row if isinstance(row, int) and row >= 0 else None

    def on_click(self, event: events.Click) -> None:
        row = self._row_from_event(event)
        if row is None or getattr(event, 'button', 1) != 1:
            return
        app = cast('InferStackTUI', self.app)
        if not (0 <= row < len(app._endpoint_names)):
            return
        name = app._endpoint_names[row]
        ctrl = getattr(event, 'ctrl', False) or getattr(event, 'meta', False)
        if ctrl:
            self._last_click_name = None
            self._last_click_at = 0.0
            event.prevent_default()
            app._open_endpoint_row(row)
            return

        now = time.monotonic()
        last_name = getattr(self, '_last_click_name', None)
        last_at = getattr(self, '_last_click_at', 0.0)
        threshold = float(getattr(app, 'CLICK_CHAIN_TIME_THRESHOLD', 0.5))
        native_double = getattr(event, 'chain', 1) >= 2
        timed_double = name == last_name and (now - last_at) <= threshold
        if native_double or timed_double:
            # Key the gesture on endpoint identity, not row index: a refresh may
            # reorder the table between clicks. Reset after activation so a
            # third click starts fresh; _start_acquire is a second fire guard.
            self._last_click_name = None
            self._last_click_at = 0.0
            event.prevent_default()
            app._activate_endpoint_row(row)
            return
        self._last_click_name = name
        self._last_click_at = now

    def on_key(self, event: events.Key) -> None:
        if event.key == 'enter':
            # Enter is activation in this table.  Prevent DataTable's own select
            # action from also posting RowSelected and double-firing the acquire.
            event.prevent_default()
            event.stop()
            app = cast('InferStackTUI', self.app)
            app._activate_endpoint_row(self.cursor_row)


# A warm alternative palette, kept registered (selectable from the command
# palette) even though the default is the stock dark theme.
INFER_THEME = Theme(
    name='infer-orange',
    primary='#ff8c1a',
    secondary='#ffb066',
    accent='#ff8c1a',
    foreground='#f2f2f2',
    background='#141414',
    surface='#1f1f1f',
    panel='#272727',
    success='#7bd88f',
    warning='#ffb454',
    error='#ff6b6b',
    dark=True,
)


class _Divider(Static):
    """A draggable splitter bar.

    Reports incremental drags to ``on_drag(delta)`` — ``delta`` is the pointer's
    movement along the bar's resize axis since the last event. The bar must span
    its full cross-axis (see CSS) or there is nothing to grab.
    """

    def __init__(self, axis: str, on_drag: Callable[[int], None], **kw: Any):
        super().__init__('', **kw)
        self._axis = axis  # 'x' -> drag horizontally, 'y' -> drag vertically
        self._on_drag = on_drag
        self._dragging = False

    def on_mouse_down(self, event: events.MouseDown) -> None:
        self._dragging = True
        self.capture_mouse()
        event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if not self._dragging:
            return
        delta = event.delta_x if self._axis == 'x' else event.delta_y
        if delta:
            self._on_drag(int(delta))
        event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        self._dragging = False
        self.release_mouse()
        event.stop()


class _ProfileBrowser(ModalScreen):
    """Choose a registered starting configuration, including mismatched hardware."""

    CSS = """
    _ProfileBrowser { align: center middle; }
    #profile-dialog {
        width: 95%; max-width: 128; height: 88%; padding: 1 2;
        border: round $accent; background: $surface;
    }
    #profile-table { height: 1fr; }
    #profile-detail-scroll { height: auto; min-height: 3; max-height: 8; }
    #profile-detail { height: auto; }
    #profile-actions { height: auto; align-horizontal: right; }
    #profile-actions Button { margin: 0 0 0 1; min-width: 10; }
    """
    BINDINGS = [Binding('escape', 'cancel', 'Cancel', show=False)]

    def __init__(self, choices: list[dict], existing: dict):
        super().__init__()
        from .leasing.catalog_edit import canonicalize_catalog_source

        self.choices = choices
        self.existing = canonicalize_catalog_source(existing)
        self.visible_rows: list[dict] = []
        self._ready = False

    def compose(self) -> ComposeResult:
        with Vertical(id='profile-dialog'):
            yield Label('Browse known model profiles')
            yield Static('All known profiles, including hardware mismatches. '
                         'Fit is advisory; imports do not start or download anything.')
            yield Input(placeholder='Search name, engine, source, tier, fit, or modality…',
                        id='profile-search')
            yield DataTable(id='profile-table', cursor_type='row', zebra_stripes=True)
            with VerticalScroll(id='profile-detail-scroll'):
                yield Static('', id='profile-detail', markup=False)
            with Horizontal(id='profile-actions'):
                yield Button('Cancel', id='profile-cancel')
                yield Button('Import', id='profile-import', variant='primary')
                yield Button('Import & edit', id='profile-edit', variant='primary')
                yield Button('Import & acquire', id='profile-acquire', variant='success')

    def on_mount(self) -> None:
        table = self.query_one('#profile-table', DataTable)
        table.add_columns('Endpoint', 'Tier', 'Context', 'GPU(s)', 'Fit', 'Catalog')
        self._ready = True
        self._filter('')
        self.query_one('#profile-search', Input).focus()

    def _state(self, row: dict) -> str:
        fragment = row['fragment']
        for section in ('models', 'endpoints'):
            current = self.existing.get(section) or {}
            for name, entry in fragment[section].items():
                if name in current and current[name] != entry:
                    return 'Conflict'
        if row['name'] in (self.existing.get('endpoints') or {}):
            return 'Imported'
        return 'Available'

    @staticmethod
    def _fit_label(row: dict) -> str:
        if not row['backend_compatible']:
            return 'Backend mismatch'
        if not row['hardware_fit']:
            return 'Hardware mismatch'
        return 'Suggested fit'

    def _filter(self, query: str) -> None:
        table = self.query_one('#profile-table', DataTable)
        table.clear()
        words = query.casefold().split()
        self.visible_rows = []
        for row in self.choices:
            state = self._state(row)
            haystack = ' '.join(str(row[k]) for k in (
                'name', 'source', 'tier', 'modalities', 'image')).casefold()
            haystack += ' ' + row.get('engine', '').casefold() + ' ' + state.casefold()
            fit = self._fit_label(row)
            haystack += ' ' + fit.casefold()
            if row['tier'] == 'frontier':
                haystack += ' recommended'
            if not all(w in haystack for w in words):
                continue
            self.visible_rows.append(row)
            ctx = f'{row["context"]:,}' if row['context'] else '—'
            vram = row['min_vram_gib']
            gpu = f'{row["gpu_count"]} × {vram:g} GiB' if vram else str(row['gpu_count'])
            tier = 'recommended' if row['tier'] == 'frontier' else row['tier']
            table.add_row(row['name'], tier, ctx, gpu, fit, state, key=row['name'])
        if self.visible_rows:
            table.move_cursor(row=0, column=0)
        self._update_detail()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == 'profile-search' and self._ready:
            self._filter(event.value)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == 'profile-table' and self._ready:
            self._update_detail()

    def _selected_row(self) -> dict | None:
        table = self.query_one('#profile-table', DataTable)
        i = table.cursor_row
        return self.visible_rows[i] if 0 <= i < len(self.visible_rows) else None

    def _update_detail(self) -> None:
        row = self._selected_row()
        state = self._state(row) if row else ''
        self.query_one('#profile-import', Button).disabled = state != 'Available'
        can_acquire = row is not None and state == 'Available' and row['backend_compatible']
        self.query_one('#profile-edit', Button).disabled = not can_acquire
        self.query_one('#profile-acquire', Button).disabled = not can_acquire
        if not row:
            detail = 'No matching profiles. Try another search.'
        else:
            import yaml

            detail = f'{row["source"]}  |  {row.get("engine", "vllm")}  |  {row["modalities"]}'
            detail += f'\nTarget: {row["requirements"]}'
            for warning in row['warnings']:
                detail += f'\nWARNING: {warning}'
            if row['note']:
                detail += f'\n{row["note"]}'
            if row['managed_build']:
                detail += '\nFirst acquire builds the pinned Docker image if missing; later acquires reuse it.'
            elif row['image']:
                detail += f'\nImage: {row["image"]}'
            if state == 'Conflict':
                detail += '\nAn existing entry differs; edit or rename it before importing.'
            elif state == 'Imported':
                detail += '\nAlready in your catalog; edit or acquire it from the endpoint table.'
            detail += '\nProposed catalog configuration:\n' + yaml.safe_dump(
                row['fragment'], sort_keys=False).rstrip()
        self.query_one('#profile-detail', Static).update(detail)
        self.query_one('#profile-detail-scroll', VerticalScroll).scroll_home(animate=False)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == 'profile-cancel':
            self.action_cancel()
            return
        row = self._selected_row()
        if row and self._state(row) == 'Available':
            action = {'profile-import': 'import', 'profile-edit': 'edit',
                      'profile-acquire': 'acquire'}.get(event.button.id or '')
            if action == 'import' or (action and row['backend_compatible']):
                self.dismiss((row, action))


class _AddModelScreen(ModalScreen):
    """Wizard: add a model (a weight source vLLM will serve)."""

    CSS = """
    _AddModelScreen { align: center middle; }
    #dialog {
        width: 70; height: auto; padding: 1 2;
        border: round $accent; background: $surface;
    }
    #dialog .hint { color: $text-muted; margin: 0 0 1 0; }
    #dialog Input { margin: 0 0 1 0; }
    #dialog Horizontal { height: auto; align-horizontal: right; }
    #dialog Button { margin: 0 0 0 2; }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id='dialog'):
            yield Label('Add a model', classes='title')
            yield Static(
                'A model is a set of weights (Hugging Face repo or local path). '
                'Endpoints point at it.',
                classes='hint',
            )
            yield Input(placeholder='name  (e.g. qwen-coder)', id='m-name')
            yield Input(
                placeholder='source  (hf://Qwen/Qwen2.5-Coder-7B-Instruct or /path)',
                id='m-source',
            )
            with Horizontal():
                yield Button('Cancel', id='cancel')
                yield Button('Add model', variant='primary', id='ok')

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == 'cancel':
            self.dismiss(None)
            return
        name = self.query_one('#m-name', Input).value.strip()
        source = self.query_one('#m-source', Input).value.strip()
        if not name or not source:
            self.query_one(Label).update('name and source are both required')
            return
        self.dismiss({'name': name, 'source': source})


class _AddEndpointScreen(ModalScreen):
    """Wizard: add or edit an endpoint (the served API name clients ask for).

    Exposes the runtime knobs that matter for serving, including exact GPU
    affinity.  ``auto`` keeps normal VRAM-aware placement; a comma-separated
    list is an explicit physical-GPU override.  Pass ``entry``/``name`` to edit
    an existing endpoint.  Fields this wizard does not own (``mounts``,
    ``protocol``, ...) are preserved when editing.  An entry still using the
    old ``serve_recipe`` is shown, and saved, as the generic fields it means.
    A lease-protected endpoint opens the same form in read-only mode, with
    its complete catalog entry available for inspecting long or hidden fields.
    """

    CSS = """
    _AddEndpointScreen { align: center middle; }
    #dialog {
        width: 78; height: 90%; max-height: 42; padding: 1 2;
        border: round $accent; background: $surface; overflow: hidden;
    }
    #endpoint-form { height: 1fr; padding: 0 1 0 0; }
    #dialog .hint { color: $text-muted; margin: 0 0 1 0; }
    #dialog Label { margin: 1 0 0 0; color: $text-muted; }
    #dialog Input, #dialog Select { margin: 0 0 1 0; }
    #dialog #buttons { height: auto; align-horizontal: right; margin: 1 0 0 0; }
    #dialog #buttons Button { margin: 0 0 0 2; }
    #vllm-opts, #ollama-opts, #breeze-opts { height: auto; }
    #endpoint-read-only { color: $warning; height: auto; margin: 0 0 1 0; }
    #endpoint-catalog-yaml { height: auto; }
    """

    def __init__(
        self,
        models: list[str],
        *,
        name: str | None = None,
        entry: dict | None = None,
        inventory: dict[str, Any] | None = None,
        kubeai: bool = False,
        read_only_reason: str | None = None,
    ):
        super().__init__()
        self._models = models
        self._edit_name = name
        self._read_only_reason = read_only_reason
        from .leasing.launch import VLLM, catalog_engine
        from .leasing import breeze

        self._entry = dict(entry or {})
        engine = self._entry.get('engine', VLLM)
        actual = catalog_engine(engine, self._entry.get('runtime') or {})
        if actual != engine:
            self._entry['engine'] = actual
        self._kubeai = kubeai
        if kubeai and actual == breeze.ENGINE and not self._read_only_reason:
            self._read_only_reason = 'Breeze requires the Compose backend; switch backends to edit or serve it.'
        self._gpus = sorted(
            (inventory or {}).get('gpus', []),
            key=lambda g: int(g.get('index', 0)),
        )

    def _rt(self, key):
        val = (self._entry.get('runtime') or {}).get(key)
        return '' if val is None else str(val)

    def _gpu_pin_value(self) -> str:
        indices = (self._entry.get('placement') or {}).get('gpu_indices') or []
        return ','.join(str(i) for i in indices) if indices else 'auto'

    def _gpu_hint(self) -> str:
        lead = (
            'auto lets infer-stack choose.  To pin, enter physical indices such '
            'as 1 or 0,2.'
        )
        if not self._gpus:
            return lead
        rows = []
        for gpu in self._gpus:
            idx = int(gpu.get('index', 0))
            name = str(gpu.get('name') or 'GPU')
            mem = gpu.get('memory_gib')
            mem_label = f' · {float(mem):g} GiB' if mem is not None else ''
            display = ' · display active' if gpu.get('display_active') else ''
            rows.append(f'GPU {idx}: {name}{mem_label}{display}')
        return lead + '\n' + '\n'.join(rows)

    def compose(self) -> ComposeResult:
        import shlex

        from .leasing.launch import LLAMA_CPP, env_string, translate_legacy
        from .leasing import breeze

        editing = self._edit_name is not None
        rt = translate_legacy(self._entry.get('runtime') or {})
        command_str = shlex.join(str(c) for c in rt.get('command') or [])
        env_str = shlex.join(f'{k}={env_string(v)}'
                             for k, v in (rt.get('env') or {}).items())
        extra = rt.get('extra_args') or []
        extra_str = shlex.join(str(arg) for arg in extra) if isinstance(extra, list) else str(extra)
        reclaim_spec = self._entry.get('reclaim')
        if isinstance(reclaim_spec, dict):
            reclaim = reclaim_spec.get('policy', '')
        else:
            reclaim = reclaim_spec or ''
        cur_model = self._entry.get('model')
        cur_engine = self._entry.get('engine', 'vllm')
        prefix_value = ''
        if 'enable_prefix_caching' in rt:
            prefix_value = 'on' if rt.get('enable_prefix_caching') else 'off'
        with Vertical(id='dialog'):
            yield Label('View endpoint (read-only)' if self._read_only_reason
                        else 'Edit endpoint' if editing else 'Add an endpoint',
                        classes='title')
            if self._read_only_reason:
                yield Static(self._read_only_reason, id='endpoint-read-only',
                             markup=False)
            else:
                yield Static(
                    'The served name clients / Open WebUI request. Pick a model and '
                    'engine; the runtime knobs size and place it on the GPU(s).',
                    classes='hint',
                )
            # Keep Save/Cancel permanently visible. The form itself scrolls on
            # short terminals; adding GPU placement made the old all-in-one
            # dialog taller than the viewport and left Save unreachable.
            with VerticalScroll(id='endpoint-form'):
                yield Label('name')
                yield Input(value=self._edit_name or '',
                            placeholder='optional — defaults to <model>-N',
                            id='e-name', disabled=editing)
                yield Label('model')
                model_opts = [(m, m) for m in self._models]
                if model_opts:
                    yield Select(model_opts, prompt='model…', id='e-model',
                                 value=cur_model if cur_model in self._models
                                 else SELECT_BLANK)
                else:
                    yield Input(value=cur_model or '', placeholder='model name',
                                id='e-model-text')
                yield Label('engine')
                engines = [('vLLM', 'vllm')]
                if not self._kubeai:
                    engines.extend([('llama.cpp', LLAMA_CPP), ('Ollama', 'ollama')])
                elif cur_engine == LLAMA_CPP:
                    engines.append(('llama.cpp (Compose only)', LLAMA_CPP))
                # A speech endpoint has a different protocol, asset schema and
                # reclaim policy. Create a new endpoint rather than converting
                # an existing text endpoint (or vice versa) in this form.
                if cur_engine == breeze.ENGINE:
                    engines = [('Breeze TTS 2' + (' (Compose only)' if self._kubeai else ''), breeze.ENGINE)]
                elif not editing and not self._kubeai:
                    engines.append(('Breeze TTS 2', breeze.ENGINE))
                yield Select(engines, value=cur_engine, allow_blank=False, id='e-engine')
                with Vertical(id='vllm-opts'):
                    yield Label('tensor-parallel size  (GPUs per replica)')
                    yield Input(value=self._rt('tensor_parallel_size'),
                                placeholder='int, e.g. 2', id='e-tp')
                    yield Label('vLLM data-parallel size  (within one serving deployment)' if self._kubeai
                                else 'data-parallel size  (replicas across GPUs)')
                    if self._kubeai:
                        yield Static('This consumes GPUs within a vLLM deployment; independent KubeAI pod replicas '
                                     'use runtime.min_replicas / max_replicas.', classes='hint')
                    yield Input(value=self._rt('data_parallel_size'),
                                placeholder='int, e.g. 2', id='e-dp')
                    yield Label('max model len  (context window, tokens)')
                    yield Input(value=self._rt('max_model_len'),
                                placeholder='int, e.g. 8192', id='e-mml')
                    yield Label('GPU memory utilization  (0-1, per GPU)')
                    yield Input(value=self._rt('gpu_memory_utilization'),
                                placeholder='float, e.g. 0.9', id='e-gpu')
                    if self._kubeai:
                        yield Label('KubeAI resource profile')
                        yield Static('Kubernetes chooses nodes/GPUs. Use an installed profile name '
                                     '(with optional :GPU-count), or leave blank for configured default.', classes='hint')
                        yield Input(value=self._rt('resource_profile'),
                                    placeholder='e.g. gpu-single-default:1', id='e-resource-profile')
                    else:
                        yield Label('GPU placement  (auto or exact physical indices)')
                        yield Static(self._gpu_hint(), classes='hint')
                        yield Input(value=self._gpu_pin_value(),
                                    placeholder='auto, 1, or 0,2', id='e-gpu-pin')
                    yield Label('minimum VRAM per GPU (GiB; blank = no declared floor)')
                    yield Static('Placement still checks the cached weight-size floor unless explicitly disabled.', classes='hint')
                    vram_floor = (self._entry.get('placement') or {}).get('min_vram_gib')
                    yield Input(value='' if vram_floor is None else str(vram_floor),
                                placeholder='e.g. 23.9', id='e-min-vram')
                    weight_floor = (self._entry.get('placement') or {}).get('weight_floor')
                    yield Label('weight-size placement floor (disable only for offload/experimental launchers)')
                    yield Select([('default (enabled)', ''), ('enabled', 'on'), ('disabled', 'off')],
                                 value='' if weight_floor is None else ('on' if weight_floor else 'off'),
                                 allow_blank=False, id='e-weight-floor')
                    yield Label('max concurrent sequences')
                    yield Input(value=self._rt('max_num_seqs'),
                                placeholder='int, optional', id='e-seqs')
                    yield Label('prefix caching')
                    yield Select([('default', ''), ('on', 'on'), ('off', 'off')],
                                 value=prefix_value, allow_blank=False, id='e-prefix')
                    yield Label('extra vLLM args  (raw flags — dtype etc. go here)', id='e-extra-label')
                    yield Input(value=extra_str,
                                placeholder='--dtype=half --enforce-eager',
                                id='e-extra')
                    if not self._kubeai:
                        yield Label('container image')
                        yield Input(value=str(rt.get('image') or ''),
                                    placeholder='e.g. vllm/vllm-openai:v0.25.1', id='e-image')
                        yield Label('container command  (arguments for the selected image)')
                        yield Input(value=command_str,
                                    placeholder="for an image with its own launcher, e.g. single",
                                    id='e-command')
                    else:
                        yield Static('Container image/launch are configured by KubeAI server/resource profiles, '
                                     'not arbitrary endpoint image/command overrides.', classes='hint')
                    yield Label('container environment  (KEY=VALUE, space-separated)')
                    yield Static(
                        '{max_model_len} {gpu_memory_utilization} '
                        '{served_model_name} {port} are filled in from this '
                        'endpoint, so a launcher stays in step with the fields above.',
                        classes='hint', markup=False)
                    yield Input(value=env_str,
                                placeholder="SPEC=mtp MAX_LEN='{max_model_len}'",
                                id='e-env')
                with Vertical(id='ollama-opts'):
                    yield Label('host  (runtime host name from the catalog)')
                    yield Input(value=self._entry.get('host', ''),
                                placeholder='e.g. ollama-local', id='e-host')
                    yield Label('extra runtime  (KEY=VALUE, space-separated)')
                    yield Input(value=self._kv_str(rt),
                                placeholder='num_ctx=8192 keep_alive=5m', id='e-orun')
                with Vertical(id='breeze-opts'):
                    yield Static('Speech API (not a LiteLLM chat route). One replica uses one GPU. '
                                 'The lease stops the worker on release; voice and model directories are mounted read-only.',
                                 classes='hint')
                    for key, label in (
                        ('model_dir', 'Model directory (absolute path)'),
                        ('voices_dir', 'Voice reference directory (absolute path)'),
                        ('bind_address', 'Speech bind address (loopback only)'),
                        ('port', 'Speech gateway port'),
                        ('model_alias', 'Speech API model alias'),
                        ('gateway_timeout', 'Gateway timeout (seconds)'),
                        ('start_timeout', 'Startup timeout (seconds)'),
                        ('longform_max_seconds', 'Long-form segment limit (seconds)'),
                    ):
                        yield Label(label)
                        yield Input(value=self._rt(key) if cur_engine == breeze.ENGINE else '',
                                    placeholder=str(breeze.DEFAULTS.get(key, '')),
                                    id=f'e-breeze-{key.replace("_", "-")}')
                    yield Label('Fast synthesis')
                    fast = rt.get('fast') if cur_engine == breeze.ENGINE else None
                    yield Select([('default', ''), ('on', 'on'), ('off', 'off')],
                                 value='' if fast is None else ('on' if fast else 'off'),
                                 allow_blank=False, id='e-breeze-fast')
                    yield Label('GPU placement (auto or one physical index)')
                    yield Static(self._gpu_hint(), classes='hint')
                    yield Input(value=self._gpu_pin_value() if cur_engine == breeze.ENGINE else 'auto',
                                placeholder='auto or 1', id='e-breeze-gpu-pin')
                    yield Label('Reclaim policy: stop')
                yield Label('reclaim policy  (when idle)', id='e-reclaim-label')
                yield Select(
                    [('default', ''), ('keep-warm', 'keep-warm'), ('stop', 'stop'),
                     ('scale-to-zero', 'scale-to-zero')],
                    value=reclaim or '', allow_blank=False, id='e-reclaim',
                )
                if self._read_only_reason:
                    # Disabled Inputs cannot be scrolled horizontally; show
                    # the whole entry too, including mounts and other fields
                    # that have no form control. Do not interpret YAML as markup.
                    import yaml

                    yield Label('Complete catalog settings (YAML)')
                    yield Static(yaml.safe_dump(self._entry, sort_keys=False).rstrip(),
                                 id='endpoint-catalog-yaml', markup=False)
            with Horizontal(id='buttons'):
                yield Button('Close' if self._read_only_reason else 'Cancel', id='cancel')
                yield Button('Save' if editing else 'Add endpoint',
                             variant='primary', id='ok',
                             disabled=bool(self._read_only_reason))

    def on_mount(self) -> None:
        self._show_engine(self._entry.get('engine', 'vllm') or 'vllm')
        if self._read_only_reason:
            for widget in self.query(Input):
                widget.disabled = True
            for widget in self.query(Select):
                widget.disabled = True
            self.query_one('#endpoint-form', VerticalScroll).focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == 'e-engine':
            engine = 'vllm' if _select_is_blank(event.value) else str(event.value)
            self._show_engine(engine)

    def _show_engine(self, engine: str) -> None:
        from .leasing.launch import OPENAI_SERVER_ENGINES
        from .leasing import breeze

        try:
            self.query_one('#vllm-opts').display = engine in OPENAI_SERVER_ENGINES
            self.query_one('#e-extra-label').display = engine == 'vllm'
            self.query_one('#e-extra').display = engine == 'vllm'
            self.query_one('#ollama-opts').display = engine == 'ollama'
            self.query_one('#breeze-opts').display = engine == breeze.ENGINE
            self.query_one('#e-reclaim-label').display = engine != breeze.ENGINE
            self.query_one('#e-reclaim').display = engine != breeze.ENGINE
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _kv_str(runtime: dict) -> str:
        return ' '.join(
            f'{k}={v}' for k, v in (runtime or {}).items() if k != 'extra_args'
        )

    @staticmethod
    def _num(raw: str, cast):
        raw = raw.strip()
        return cast(raw) if raw else None

    @staticmethod
    def _parse_gpu_indices(raw: str) -> list[int] | None:
        raw = raw.strip().lower()
        if not raw or raw == 'auto':
            return None
        parts = raw.replace(',', ' ').split()
        indices = [int(part) for part in parts]
        if any(i < 0 for i in indices):
            raise ValueError('GPU indices must be non-negative')
        if len(indices) != len(set(indices)):
            raise ValueError('GPU indices must be unique')
        return indices

    def _required_gpu_count(
        self, tensor_parallel: int | None, data_parallel: int | None
    ) -> int:
        old_rt = self._entry.get('runtime') or {}
        pipeline = int(old_rt.get('pipeline_parallel_size', 1) or 1)
        return (
            max(1, tensor_parallel or 1)
            * max(1, data_parallel or 1)
            * max(1, pipeline)
        )

    def _breeze_fields(self) -> dict[str, Any]:
        from .leasing import breeze

        if self._kubeai:
            raise ValueError('Breeze requires the Compose backend')
        runtime = {}
        for key in ('model_dir', 'voices_dir'):
            value = self._v(f'e-breeze-{key.replace("_", "-")}').strip()
            if not Path(value).is_absolute() or '$' in value or '\n' in value:
                raise ValueError(f'{key} must be an absolute local directory without interpolation')
            runtime[key] = value
        for key in ('bind_address', 'model_alias', 'port', 'gateway_timeout',
                    'start_timeout', 'longform_max_seconds'):
            value = self._v(f'e-breeze-{key.replace("_", "-")}').strip()
            if value:
                runtime[key] = int(value) if type(breeze.DEFAULTS[key]) is int else value
        fast = self.query_one('#e-breeze-fast', Select).value
        if fast in ('on', 'off'):
            runtime['fast'] = fast == 'on'
        problems = breeze.settings_errors(runtime)
        if problems:
            raise ValueError('; '.join(problems))
        placement = dict(self._entry.get('placement') or {})
        indices = self._parse_gpu_indices(self._v('e-breeze-gpu-pin'))
        if indices is None:
            placement.pop('gpu_indices', None)
        else:
            if len(indices) != 1:
                raise ValueError('Breeze requires exactly one GPU index per endpoint')
            detected = {int(g['index']) for g in self._gpus}
            if detected and indices[0] not in detected and indices != placement.get('gpu_indices'):
                raise ValueError(f'GPU(s) not detected on this host: {indices}')
            placement['gpu_indices'] = indices
        return {'breeze_runtime': runtime, 'placement': placement, 'reclaim': 'stop'}

    def _error(self, message: str) -> None:
        # The first label is the title; using a notification keeps validation
        # text visible without repurposing an unrelated field label.
        try:
            self.notify(message, severity='error')
        except Exception:  # noqa: BLE001 - compatibility fallback
            self.query_one(Label).update(message)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == 'cancel':
            self.dismiss(None)
            return
        if event.button.id != 'ok' or self._read_only_reason:
            return
        try:
            value = self.query_one('#e-model', Select).value
            model = '' if _select_is_blank(value) else str(value)
        except Exception:  # noqa: BLE001 - free-text fallback when no models yet
            model = self.query_one('#e-model-text', Input).value.strip()
        if not model:
            self._error('pick (or type) a model')
            return
        name = self.query_one('#e-name', Input).value.strip()
        engine = str(self.query_one('#e-engine', Select).value or 'vllm')
        reclaim = str(self.query_one('#e-reclaim', Select).value or '')
        result: dict[str, Any] = {
            'name': self._edit_name or name or None,
            'model': model,
            'engine': engine,
            'reclaim': reclaim,
            # Keep the raw entry so the writer can preserve fields this wizard
            # does not expose (mounts/protocol/sharing/etc.).
            'base_entry': dict(self._entry),
        }
        from .leasing.launch import OPENAI_SERVER_ENGINES
        from .leasing import breeze

        try:
            if engine == breeze.ENGINE:
                result.update(self._breeze_fields())
            elif engine in OPENAI_SERVER_ENGINES:
                tensor_parallel = self._num(self._v('e-tp'), int)
                data_parallel = self._num(self._v('e-dp'), int)
                placement = (
                    dict(self._entry.get('placement') or {})
                    if self._entry.get('engine', 'vllm') in OPENAI_SERVER_ENGINES else {}
                )
                indices = None if self._kubeai else self._parse_gpu_indices(self._v('e-gpu-pin'))
                required = self._required_gpu_count(tensor_parallel, data_parallel)
                if indices is not None and len(indices) != required:
                    raise ValueError(
                        f'GPU pin needs exactly {required} index/indices for '
                        'tp×pp×dp'
                    )
                detected = {int(g['index']) for g in self._gpus}
                current = (self._entry.get('placement') or {}).get('gpu_indices')
                missing = [
                    i for i in (indices or []) if detected and i not in detected
                ]
                if missing and indices != current:
                    raise ValueError(f'GPU(s) not detected on this host: {missing}')
                if indices is None:
                    placement.pop('gpu_indices', None)
                else:
                    placement['gpu_indices'] = indices
                min_vram = self._num(self._v('e-min-vram'), float)
                if min_vram is not None:
                    import math
                    if not math.isfinite(min_vram) or min_vram <= 0:
                        raise ValueError('minimum VRAM must be a positive finite number')
                    placement['min_vram_gib'] = min_vram
                else:
                    placement.pop('min_vram_gib', None)
                weight_floor = self.query_one('#e-weight-floor', Select).value
                if weight_floor in ('on', 'off'):
                    placement['weight_floor'] = weight_floor == 'on'
                else:
                    placement.pop('weight_floor', None)
                if self._kubeai:
                    result['resource_profile'] = self._v('e-resource-profile').strip()
                result.update({
                    'tensor_parallel': tensor_parallel,
                    'data_parallel': data_parallel,
                    'max_model_len': self._num(self._v('e-mml'), int),
                    'gpu_mem': self._num(self._v('e-gpu'), float),
                    'max_num_seqs': self._num(self._v('e-seqs'), int),
                    'prefix_caching': str(
                        self.query_one('#e-prefix', Select).value or ''),
                    'extra_args': self._v('e-extra') if engine == 'vllm' else '',
                    'env': self._parse_env(self._v('e-env')),
                    'placement': placement,
                })
                if not self._kubeai:
                    result.update(image=self._v('e-image').strip(), command=self._v('e-command'))
                else:
                    from .backends.kubeai import unsupported_runtime_fields
                    unsupported = unsupported_runtime_fields(self._entry.get('runtime') or {})
                    if unsupported:
                        raise ValueError(f'KubeAI does not support runtime.{unsupported[0]}; remove it in the catalog or use Compose.')
            else:
                result.update({
                    'host': self._v('e-host'),
                    'ollama_runtime': self._v('e-orun'),
                    'placement': {},
                })
        except ValueError as ex:
            self._error(str(ex) or (
                'parallel sizes / max-len / seqs must be ints, gpu-mem a float'
            ))
            return
        self.dismiss(result)

    def _v(self, wid: str) -> str:
        return self.query_one(f'#{wid}', Input).value

    @staticmethod
    def _parse_env(text: str) -> dict[str, str]:
        """``KEY=VALUE`` words (shell quoting) into a mapping; raises on a bad word."""
        import shlex

        env: dict[str, str] = {}
        for word in shlex.split(text):
            key, sep, value = word.partition('=')
            if not sep or not key:
                raise ValueError(f'container environment: expected KEY=VALUE, got {word!r}')
            env[key] = value
        return env


class _ConfirmScreen(ModalScreen):
    """A small yes/no confirmation for destructive actions."""

    CSS = """
    _ConfirmScreen { align: center middle; }
    #dialog {
        width: 64; height: auto; padding: 1 2;
        border: round $error; background: $surface;
    }
    #dialog Horizontal { height: auto; align-horizontal: right; }
    #dialog Button { margin: 0 0 0 2; }
    """

    def __init__(self, message: str, *, confirm_label: str = 'Remove'):
        super().__init__()
        self._message = message
        self._confirm_label = confirm_label

    def compose(self) -> ComposeResult:
        with Vertical(id='dialog'):
            yield Label(self._message)
            with Horizontal():
                yield Button('Cancel', id='cancel')
                yield Button(self._confirm_label, variant='error', id='ok')

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == 'ok')


class _WorkloadScreen(ModalScreen):
    """Choose a desired set for the same default slot as the CLI."""
    CSS = """
    _WorkloadScreen { align: center middle; }
    #workload-dialog { width: 76; max-width: 95%; height: auto; padding: 1 2;
                       border: round $accent; background: $surface; }
    #workload-dialog Horizontal { height: auto; align-horizontal: right; }
    #workload-dialog Button { margin: 0 0 0 1; }
    """

    def __init__(self, catalog):
        super().__init__()
        self._choices = [(f'{name}: {", ".join(catalog.bundles[name])}', name)
                         for name in sorted(catalog.bundles)
                         if catalog.bundles[name] and all(
                             catalog.endpoints[m].external is None for m in catalog.bundles[name])]
        self._choices.extend((name, name) for name in sorted(catalog.endpoints)
                             if catalog.endpoints[name].external is None
                             and name not in catalog.bundles)
        self._choices.append(('Clear standing workload', ''))

    def compose(self) -> ComposeResult:
        with Vertical(id='workload-dialog'):
            yield Label('Standing workload: default')
            yield Static('Only leases in this workload slot may be released. '
                         'Independent leases remain protected.')
            yield Select(self._choices, value=self._choices[0][1], allow_blank=False,
                         id='workload-target')
            with Horizontal():
                yield Button('Cancel', id='cancel')
                yield Button('Preview', variant='primary', id='preview')

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == 'cancel':
            self.dismiss(None)
        elif event.button.id == 'preview':
            value = self.query_one('#workload-target', Select).value
            if not _select_is_blank(value):
                self.dismiss(str(value))


class _Section(Widget):
    """A tab's content, built from ``compose_fn`` when it mounts.

    Wrapped in :class:`textual.lazy.Lazy` for tabs hidden at launch, so the
    first frame does not wait for widgets nobody can see yet (CSS and layout
    of the whole tree was most of the launch time). The app is told when the
    content exists, to fill anything it set before then.
    """

    DEFAULT_CSS = '_Section { height: 1fr; }'

    def __init__(self, compose_fn: Callable[[], ComposeResult], *, id: str):
        super().__init__(id=id)
        self._compose_fn = compose_fn

    def compose(self) -> ComposeResult:
        yield from self._compose_fn()

    def on_mount(self) -> None:
        on_section = getattr(self.app, '_on_section_mounted', None)
        if on_section is not None:
            on_section(self.id)


class InferStackTUI(App):
    """Monitor + control the leasing stack across panes."""

    TITLE = 'infer-stack'
    # The running version belongs in the header: a TUI is often the only thing
    # on screen when someone reports behaviour, and "which version is that?"
    # is the first question.
    SUB_TITLE = f'{__version__} · leasing dashboard'

    CSS = """
    Screen { layout: vertical; }

    #body { height: 1fr; padding: 0 1; }
    #sidebar { width: 38; min-width: 10; }
    #vsplit { width: 1; height: 1fr; background: $panel; }
    #vsplit:hover { background: $accent; }
    #main { width: 1fr; }
    #tables { height: 1fr; layout: vertical; }
    #hsplit, #csplit, #tsplit {
        width: 1fr; height: 1; background: $panel; margin: 0 0 1 0;
    }
    #hsplit:hover, #csplit:hover, #tsplit:hover { background: $accent; }

    /* one-line, per-pane descriptions (replaces the old global intro) */
    .desc { height: auto; color: $text-muted; padding: 0 1; }
    /* A short terminal (see on_resize): rows go to tables and logs. */
    .compact .desc { display: none; }
    .compact #logsvc { margin: 0; }
    #catalog-help { height: auto; color: $text-muted; padding: 0 1; }

    #endpoint-actions, #lease-actions, #deployment-actions, #model-actions,
    #suggest-actions, #workload-actions {
        height: auto; margin: 0 0 1 0;
    }
    /* width: 1fr + min-width: 0 so several buttons share a narrow sidebar row
       instead of overflowing it (Button's default min-width is 16). */
    #endpoint-actions Button, #model-actions Button,
    #suggest-actions Button, #workload-actions Button { width: 1fr; min-width: 0; }
    #lease-actions Button, #deployment-actions Button {
        margin: 0 1 0 0; min-width: 8;
    }
    /* compact buttons: 1 row, no border box, so action bars don't eat space.
       text-wrap: nowrap is load-bearing, not cosmetic: the endpoint/model
       buttons above are min-width: 0, so in a narrow sidebar their content box
       can shrink to ~2 cells. Textual's Button carries line-pad: 1, and its
       wrapping path folds the label at (width - line_pad*2). At width 2 that is
       0, and rich's chop_cells does range(0, n, 0) -> ValueError, crashing the
       render. nowrap skips that fold path entirely. (We can't just set
       line-pad: 0 -- Textual's integer CSS parser rejects 0.) */
    #endpoint-actions Button, #lease-actions Button, #deployment-actions Button,
    #model-actions Button, #api-controls Button, #suggest-actions Button,
    #workload-actions Button {
        height: 1; border: none; padding: 0 1; text-wrap: nowrap;
    }
    #api { padding: 1 2; }

    .cluster-actions { height: auto; }
    #cluster-nodes { height: 8; min-height: 4; }
    #cluster-pods { height: 10; min-height: 4; }
    #endpoints, #models, #leases-pane, #deployments-pane, #docker, #system, #api {
        border: round $surface;
        background: $boost;
        padding: 0 1;
        margin: 0 0 1 0;
        border-title-color: $text-muted;
        border-title-align: left;
        border-subtitle-color: $text-muted;
        border-subtitle-align: right;
    }
    #endpoints:focus, #models:focus, #leases-pane:focus-within,
    #deployments-pane:focus-within, #docker:focus-within, #system:focus-within,
    #api:focus-within {
        border: round $accent;
        border-title-color: $accent;
    }

    #endpoints { height: 1fr; min-height: 5; }
    #models { height: 8; min-height: 4; }   /* height set via _apply_sizes */
    /* leases/deployments are separate panes split by #tsplit: leases gets a
       resizable fixed height (_apply_sizes), deployments takes the rest. Their
       tables flex to fill each pane around the desc + action rows. */
    #leases-pane { height: 14; min-height: 6; }   /* height set via _apply_sizes */
    #deployments-pane { height: 1fr; min-height: 6; }
    #leases, #deployments { height: 1fr; min-height: 3; }
    /* tabbed pairs (_pair): the visible pane takes all the room */
    .pair, .pair ContentSwitcher, .pair TabPane { height: 1fr; }
    .pair TabPane { padding: 0; }
    .pair #models, .pair #leases-pane { height: 1fr; }
    #docker-tabs { height: 16; min-height: 8; }   /* capped by _log_height */
    #logsvc { margin: 0 0 1 0; }
    #logs, #ps { height: 1fr; background: $surface; }
    #gpus, #api-out { height: 8; background: $surface; }
    #sysinfo { height: auto; color: $text-muted; padding: 0 1; }
    .hint { height: auto; color: $text-muted; padding: 0 1; }
    #api-controls { height: auto; margin: 0 0 1 0; }
    #api-controls Select { width: 1fr; }
    #api-controls Button { margin: 0 0 0 1; min-width: 10; }
    #api-prompt { margin: 0 0 1 0; }
    #api-urls { height: auto; color: $text-muted; padding: 0 1; margin: 0 0 1 0; }
    #api-curl { height: auto; color: $text-muted; padding: 0 1; }
    #api-extra { height: auto; margin: 0 0 1 0; }
    #api-extra Button { margin: 0 1 0 0; min-width: 12; }

    #status { dock: bottom; height: 1; padding: 0 2; color: $text-muted; }
    #activity { dock: bottom; height: 1; padding: 0 2; color: $warning; display: none; }

    #settings, #ui-settings { padding: 1 2; }
    #settings Label, #ui-settings Label { margin: 1 0 0 0; color: $text-muted; }
    #settings Input, #settings Select,
    #ui-settings Input { margin: 0 0 1 0; width: 64; }
    #settings-actions, #ui-settings-actions { height: auto; margin: 1 0 0 0; }
    #compose-path { height: auto; color: $text-muted; padding: 0 1; margin: 0 0 1 0; }
    #compose-actions { height: auto; }
    #compose-actions Button { margin: 0 1 0 0; }
    """

    #: Endpoints|models and leases|deployments as tabs (True), or as two panes
    #: split by a draggable divider (False). Each is one switch to flip back.
    TABBED_CATALOG = True
    TABBED_TABLES = True

    BINDINGS = [
        # Truly global controls stay in the footer.
        ('r', 'refresh_now', 'Refresh'),
        # Global on purpose: an error can happen while any tab is in front.
        ('l', 'show_app_log', 'TUI log'),
        # Forgets finished history in both tables, so it belongs to neither pane.
        # Not "Clean up": `infer-stack clean` releases and tears everything
        # down, and this only forgets finished rows (`gc --forget`).
        ('x', 'cleanup', 'Clear finished'),
        ('tab', 'focus_next', 'Next pane'),
        ('q', 'quit', 'Quit'),
        # Pane-scoped actions: keys still work, but they live as buttons under
        # the pane they act on rather than in the global menu.
        Binding('s', 'acquire', 'Acquire', show=False),
        Binding('d', 'release', 'Release', show=False),
        Binding('e', 'evict', 'Evict', show=False),
        Binding('a', 'release_all', 'Release all', show=False),
        # Multi-select: space toggles the cursor row in the focused leases/
        # deployments table; release/evict then act on every checked row.
        Binding('space', 'toggle_select', 'Select row', show=False),
        Binding('g', 'suggest', 'Suggest', show=False),
        Binding('i', 'browse_profiles', 'Browse models', show=False),
        Binding('m', 'add_model', 'Add model', show=False),
        Binding('n', 'add_endpoint', 'Add endpoint', show=False),
        Binding('o', 'open', 'Open in browser', show=False),
        Binding('y', 'copy_status', 'Copy status', show=False),
        Binding('c', 'toggle_docker', 'Toggle runtime', show=False),
        Binding('left_square_bracket', 'sidebar_narrower', 'sidebar -', show=False),
        Binding('right_square_bracket', 'sidebar_wider', 'sidebar +', show=False),
        Binding('minus', 'logs_shorter', 'logs -', show=False),
        Binding('plus', 'logs_taller', 'logs +', show=False),
        Binding('equals_sign', 'logs_taller', 'logs +', show=False),
        # A focused Input takes digits first, so these never eat typing.
        *(Binding(str(i), f"show_tab('{pane}')", label, show=False)
          for i, (label, pane) in enumerate(TOP_TABS, 1)),
    ]

    def __init__(
        self,
        controller,
        catalog,
        *,
        interval: float = 3.0,
        proc_factory: Callable[[str | None], Any] | None = None,
        catalog_path: str | Path | None = None,
        http: Any = None,
        exit_after_paint: bool = False,
        kube_manager: Any = None,
        chat_transport: Any = None,
    ) -> None:
        super().__init__()
        #: Quit once the first frame is drawn (``tui --exit_after_paint``).
        self._exit_after_paint = exit_after_paint
        #: Seconds from process start to the first drawn frame, once known.
        self.first_frame_s: float | None = None
        self.controller = controller
        self.catalog = catalog
        self.interval = interval
        from .backends.kubeai import KubeaiBackend
        self._is_kube = isinstance(controller.backend, KubeaiBackend)
        self._kube_manager = kube_manager
        self._cluster_visible = False
        self._dashboard_visible = True
        self._logs_visible = False
        self._cluster_at: float | None = None
        self._cluster_snapshot: dict | None = None
        self._cluster_inflight = False
        self._node_names: list[str] = []
        self._node_rows_cache: list[tuple] = []
        self._cluster_pods_cache: list[tuple] = []
        self._instances_at: float | None = None
        self._instances_cache: list | None = None
        self._instance_warning = ''
        # Two cadences (see the TUI settings tab): the ledger is cheap in-memory state, so
        # it drives the visible refresh; ``observe()``/``plan()`` shell out to
        # docker, so they run on a slower beat and their result is cached between
        # ledger ticks. Persisted UI prefs (tui_settings.yaml) override the
        # CLI-supplied ``interval`` default; they are NOT the CLI's settings.yaml.
        from .paths import load_tui_settings
        ui_prefs = load_tui_settings()
        self.ledger_interval = float(ui_prefs.get('ledger_interval', interval))
        self.observe_interval = max(
            float(ui_prefs.get('observe_interval', interval * 2)),
            self.ledger_interval,
        )
        self._refresh_timer: Any = None
        # Cached observed/desired-placement view, refreshed every observe_interval.
        self._observed: set[str] = set()
        self._assignments: dict[str, list[int]] = {}
        self._observed_at: float | None = None
        # Last-rendered row tuples per table, so a poll that changed nothing skips
        # the widget entirely and a small change updates only the cells that moved
        # (instead of clear()+rebuild, which flickers and resets the cursor).
        self._leases_rows: list[tuple] = []
        self._deployments_rows: list[tuple] = []
        self._ps_rows_cache: list[tuple] = []
        self._gpus_rows_cache: list[tuple] = []
        self.catalog_path = Path(catalog_path).expanduser() if catalog_path else None
        self._catalog_seen = self._catalog_stamp()   # the catalog given is this one
        self._http = http
        self._chat_transport = chat_transport
        self._proc_factory = proc_factory or self._default_proc_factory()
        self._endpoint_names: list[str] = []
        self._model_names: list[str] = []
        self._lease_ids: list[str] = []
        self._deployment_ids: list[str] = []
        # Multi-select sets (by id) for the leases/deployments tables. Kept by id
        # so a selection survives a poll refresh; pruned to live rows on refill.
        # NOTE: this is a hand-rolled shim — Textual 8.x has no native row
        # multi-select (only text selection). If it gains one (see
        # github.com/Textualize/textual discussion #3606 / PR #6585), this whole
        # marker-column + sel-set + click machinery can be deleted in favour of
        # the native `selected_rows` / `selection_anchor` API.
        self._lease_sel: set[str] = set()
        self._dep_sel: set[str] = set()
        # Range anchor (row index, per table) for shift-click range selection.
        self._sel_anchor: dict[str, int] = {}
        self._last_leases: list[Any] = []   # row-aligned with the leases table
        self._last_deployments: list[Any] = []   # row-aligned with the deployments table
        self._service_options: list[str] = []
        self._log_service: str = ENGINE_SERVICES
        self._log_proc: Any = None
        # Monotonic stream identity. A terminated docker-compose process may
        # still yield buffered lines while a replacement stream is already
        # visible; only the current generation is allowed to append.
        self._log_generation = 0
        self._log_lines: list[str] = []  # mirror of the docker log pane, for tests
        # Lines streamed by the log worker, drawn by the UI every LOG_DRAIN_S.
        # (generation, line): a line from a replaced stream is dropped.
        import collections
        self._log_pending: collections.deque = collections.deque()
        # Lines taken from _log_pending, not yet drawn; only the newest
        # LOG_PANE_LINES are kept, since the pane shows no more.
        self._log_backlog: collections.deque = collections.deque(maxlen=LOG_PANE_LINES)
        self._log_dropped = 0
        # Parsed compose service names, keyed by the file's (mtime, size).
        self._last_instances: list = []
        # Running background actions: worker -> (label, started). Drawn by
        # _draw_activity, with the newest backend progress message.
        self._activity: dict[Any, tuple[str, float]] = {}
        self._activity_note = ''
        # The UI loop's heartbeat, read by the stall watchdog thread.
        self._beat = time.monotonic()
        self._watchdog_stop = None
        self._app_log_lines: list[str] = []  # mirror of the TUI log pane, for tests
        self._app_log_errors = 0
        self._api_lines: list[str] = []  # mirror of the API output, for tests
        self._sidebar_w = 38  # resizable via [ ] or dragging #vsplit
        # Follows the terminal's width (see _auto_sidebar) until resized by hand.
        self._sidebar_set = False
        self._log_h = 16      # resizable via - + or dragging #hsplit
        self._models_h = 8    # resizable by dragging #csplit
        self._leases_h = 14   # resizable by dragging #tsplit
        self._active_tab = 'tab-logs'   # which docker tab is visible
        # heavy panes start collapsed (and therefore unpolled)
        # Must match the Collapsible widgets' initial state, or the gate in
        # _collect polls for a pane that is shut until the first sync.
        self._collapsed = {'docker': True, 'system': True}
        self._kube_states: dict[str, dict] = {}
        self._kube_model_error = ''
        self._kube_tokens: dict[str, tuple] = {}
        self._kube_verified: dict[str, tuple[tuple, str]] = {}
        self._api_select_signature = None
        self._api_readiness_text = None
        self._ready_endpoints: list[str] = []
        # served endpoint name -> OpenAI surface ('chat' | 'completions'), read
        # from the live deployment payload so the API tab probes the surface a
        # completions-only model actually serves (see _protocol_for).
        self._ready_protocols: dict[str, str] = {}
        # Guard against duplicate activation while an acquire worker is already
        # publishing the selected endpoint (double-click + button, impatient re-click, etc.).
        self._acquire_inflight: set[str] = set()
        # Row-highlight messages are informational hints; don't let a refresh
        # immediately erase the result of a mutation the user just requested.
        self._status_sticky_until = 0.0

    # -- layout ------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with TabbedContent(id='top'):
            with TabPane('Dashboard', id='tab-dashboard'):
                yield from self._compose_dashboard()
            # Hidden at launch: built right after the first frame, not before.
            with TabPane('API', id='tab-api'):
                yield Lazy(_Section(self._compose_api, id='section-api'))
            with TabPane('TUI settings', id='tab-ui'):
                yield Lazy(_Section(self._compose_ui_settings, id='section-ui'))
            with TabPane('Settings', id='tab-settings'):
                yield Lazy(_Section(self._compose_settings, id='section-settings'))
            with TabPane(APP_LOG_TAB_TITLE, id='tab-applog'):
                yield from self._compose_app_log()
            with TabPane('Chat', id='tab-chat'):
                yield Lazy(_Section(self._compose_chat, id='chat-container'))
        yield Static('', id='status')
        yield Static('', id='activity')
        yield Footer()

    def _compose_app_log(self) -> ComposeResult:
        """The TUI's own event log: what it did, and every failure.

        Deliberately separate from the docker Logs pane (that one streams the
        containers' output, and lives inside a collapsed section). This tab is
        the place to look when a click seems to do nothing.
        """
        yield Static(
            f'What the TUI itself did, and every error. Also appended to '
            f'{self.error_log_path()}', classes='hint',
        )
        yield RichLog(id='applog', highlight=False, markup=True,
                      max_lines=4000, wrap=True)

    def _pair(self, tabbed: bool, tabs_id: str, split_id: str, drag,
              first: tuple[str, Any], second: tuple[str, Any]) -> ComposeResult:
        """Two panes, as tabs or stacked around a draggable divider.

        ``first``/``second`` are ``(tab label, compose function)``. Only the
        container differs between the layouts: the panes, and every id the
        rest of the app queries, are the same either way.
        """
        if tabbed:
            with TabbedContent(id=tabs_id, classes='pair'):
                for label, body in (first, second):
                    with TabPane(label, id=f'pane-{label.lower()}'):
                        yield from body()
        else:
            yield from first[1]()
            yield _Divider('y', drag, id=split_id)
            yield from second[1]()

    def _compose_endpoints(self) -> ComposeResult:
        yield Static('Endpoints: acquirable configurations', classes='desc')
        yield Static('', id='catalog-help')
        yield _EndpointTable(id='endpoints', cursor_type='row',
                             zebra_stripes=True)
        with Horizontal(id='endpoint-actions'):
            yield Button('Acquire', id='btn-acquire', variant='primary',
                         action='app.acquire')
            yield Button('Add', id='btn-add-endpoint')
            yield Button('Edit', id='btn-edit-endpoint')
            yield Button('Remove', id='btn-remove-endpoint')
        with Horizontal(id='suggest-actions'):
            yield Button('Suggest', id='btn-suggest')
            yield Button('Browse models', id='btn-browse-profiles')
        with Horizontal(id='workload-actions'):
            yield Button('Workloads', id='btn-workloads')

    def _compose_models(self) -> ComposeResult:
        yield Static('Models: servable weights', classes='desc')
        yield DataTable(id='models', cursor_type='row', zebra_stripes=True)
        with Horizontal(id='model-actions'):
            yield Button('Add', id='btn-add-model')
            yield Button('Remove', id='btn-remove-model')

    def _compose_leases(self) -> ComposeResult:
        with Vertical(id='leases-pane'):
            yield Static('Reservations that map to a deployment. '
                         '(space or ctrl/shift-click to multiselect).',
                         classes='desc')
            yield DataTable(id='leases', cursor_type='row', zebra_stripes=True)
            with Horizontal(id='lease-actions'):
                yield Button('Release', id='btn-release')
                yield Button('Release all', id='btn-release-all')

    def _compose_deployments(self) -> ComposeResult:
        with Vertical(id='deployments-pane'):
            yield Static('Models running.', classes='desc')
            yield DataTable(id='deployments', cursor_type='row',
                            zebra_stripes=True)
            with Horizontal(id='deployment-actions'):
                yield Button('Evict', id='btn-evict')
                yield Button('Evict all idle', id='btn-evict-all')

    def _compose_dashboard(self) -> ComposeResult:
        with Horizontal(id='body'):
            with Vertical(id='sidebar'):
                yield from self._pair(
                    self.TABBED_CATALOG, 'catalog-tabs', 'csplit', self._drag_models,
                    ('Endpoints', self._compose_endpoints),
                    ('Models', self._compose_models))
            yield _Divider('x', self._drag_sidebar, id='vsplit')
            with Vertical(id='main'):
                with Vertical(id='tables'):
                    yield from self._pair(
                        self.TABBED_TABLES, 'table-tabs', 'tsplit', self._drag_tables,
                        ('Leases', self._compose_leases),
                        ('Deployments', self._compose_deployments))
                yield _Divider('y', self._drag_logs, id='hsplit')
                with Collapsible(title='runtime', collapsed=True, id='docker'):
                    with TabbedContent(id='docker-tabs'):
                        with TabPane('Logs', id='tab-logs'):
                            yield Select(
                                [('(engines)', ENGINE_SERVICES),
                                 ('(everything)', ALL_SERVICES)],
                                value=ENGINE_SERVICES, allow_blank=False,
                                id='logsvc',
                            )
                            yield RichLog(id='logs', highlight=False,
                                          markup=False, max_lines=LOG_PANE_LINES,
                                          wrap=False)
                        with TabPane('Instances', id='tab-containers'):
                            yield DataTable(id='ps', cursor_type='row',
                                            zebra_stripes=True)
                        if self._is_kube:
                            with TabPane('Cluster', id='tab-cluster'):
                                with VerticalScroll():
                                    yield Static('Open this tab to inspect Kubernetes.', id='cluster-summary')
                                    with Horizontal(classes='cluster-actions'):
                                        yield Button('Refresh cluster', id='btn-cluster-refresh')
                                        yield Button('Doctor', id='btn-kube-doctor')
                                    yield DataTable(id='cluster-nodes', cursor_type='row', zebra_stripes=True)
                                    with Horizontal(classes='cluster-actions'):
                                        yield Button('Detach node', id='btn-node-detach')
                                        yield Button('Attach node', id='btn-node-attach')
                                    yield Static('Detach drains workloads and temporary data; attach restores scheduling. '
                                                 'Both preview and confirm. Cluster agents keep running.', classes='hint')
                                    yield DataTable(id='cluster-pods', cursor_type='row', zebra_stripes=True)
                                    yield Static('', id='cluster-doctor')
                        with TabPane('Control', id='tab-control'):
                            yield Static(
                                'Apply brings up what the ledger says should run. '
                                'Down stops everything and releases no lease. '
                                'Output appears in the Logs tab.', classes='hint',
                            )
                            yield Static('', id='compose-path')
                            with Horizontal(id='compose-actions'):
                                yield Button('Apply', id='btn-compose-up',
                                             variant='primary')
                                yield Button('Down',
                                             id='btn-compose-down')
                with Collapsible(title='system', collapsed=True, id='system'):
                    yield Static(
                        'Live GPU utilization (nvidia-smi) and host CPU/memory.',
                        classes='desc',
                    )
                    yield Static('', id='sysinfo')
                    yield DataTable(id='gpus', cursor_type='row',
                                    zebra_stripes=True)

    def _compose_chat(self) -> ComposeResult:
        from .tui_chat import ChatPane
        yield ChatPane(transport=self._chat_transport)

    def _compose_api(self) -> ComposeResult:
        with Vertical(id='api'):
            yield Static(
                'Talk to the LiteLLM gateway. Only ready text endpoints are listed. '
                'For speech, use infer-stack test ENDPOINT. Ctrl+click a URL to open '
                'it; buttons copy to your clipboard.', classes='desc',
            )
            yield Static('', id='api-urls', markup=False)
            if self._is_kube:
                yield Static('', id='api-readiness', markup=False)
            with Horizontal(id='api-controls'):
                yield Select([], prompt='model…', id='api-model')
                yield Button('Send', id='btn-api-send', variant='primary')
                yield Button('Test all', id='btn-api-test-all')
                yield Button('List models', id='btn-api-list')
            yield Input(placeholder='prompt (default: a short hello)',
                        id='api-prompt')
            yield Static('', id='api-curl')
            with Horizontal(id='api-extra'):
                yield Button('Copy curl', id='btn-api-copy-curl')
                yield Button('Open WebUI', id='btn-open-webui')
            yield RichLog(id='api-out', highlight=False, markup=False,
                          wrap=True, max_lines=500)

    def _compose_ui_settings(self) -> ComposeResult:
        from .paths import tui_settings_path

        with Vertical(id='ui-settings'):
            yield Static(
                'Dashboard-only preferences for this TUI — they tune how fast the '
                'panes poll and nothing else. Saved to the TUI’s own file, '
                'separate from the CLI settings on the Settings tab.',
                classes='desc',
            )
            yield Static(f'file: {tui_settings_path()}', classes='hint')
            yield Label('refresh interval (seconds) — leases/deployments + GPUs')
            yield Input(value=f'{self.ledger_interval:g}',
                        id='set-ledger-interval')
            yield Label(
                'runtime observe interval (seconds) — the "running" / GPU columns '
                'and the runtime pane; higher = fewer runtime queries'
            )
            yield Input(value=f'{self.observe_interval:g}',
                        id='set-observe-interval')
            with Horizontal(id='ui-settings-actions'):
                yield Button('Apply', variant='primary',
                             id='btn-apply-ui-settings')

    def _compose_settings(self) -> ComposeResult:
        from .cli.commands_leasing import _coerce_bool
        from .paths import data_root, get_setting, settings_path

        def onoff(key, default):
            return 'on' if _coerce_bool(get_setting(key), default) else 'off'

        with Vertical(id='settings'):
            yield Static(
                'Durable settings (settings.yaml). Save writes them; backend / '
                'data-dir / proxy take effect on the next acquire.', classes='desc',
            )
            yield Static(f'file: {settings_path()}', classes='hint')
            yield Label('backend')
            yield Select(
                [('null (dry-run)', 'null'), ('compose', 'compose'),
                 ('kubeai', 'kubeai')],
                value=str(get_setting('backend') or 'null'),
                allow_blank=False, id='set-backend',
            )
            yield Label('data dir  (where weights + state live)')
            yield Input(value=str(get_setting('data_dir') or data_root()),
                        id='set-data-dir')
            yield Label('Open WebUI')
            yield Select([('on', 'on'), ('off', 'off')], value=onoff('ui', True),
                         allow_blank=False, id='set-ui')
            yield Label('reverse proxy  (single-port front door)')
            yield Select([('off', 'off'), ('on', 'on')],
                         value=onoff('reverse_proxy', False),
                         allow_blank=False, id='set-rp')
            yield Label('skip display GPUs during placement')
            yield Select([('off', 'off'), ('on', 'on')],
                         value=onoff('skip_display_gpus', False),
                         allow_blank=False, id='set-skip')
            with Horizontal(id='settings-actions'):
                yield Button('Save settings', variant='primary',
                             id='btn-save-settings')

    def on_mount(self) -> None:
        try:
            self.register_theme(INFER_THEME)
            self.theme = DEFAULT_THEME
        except Exception:  # noqa: BLE001
            pass
        titles = {
            '#endpoints': 'catalog · endpoints', '#models': 'catalog · models',
            '#leases-pane': 'leases', '#deployments-pane': 'deployments',
        }
        for sel, title in titles.items():
            self.query_one(sel).border_title = title
        self.query_one('#endpoints', DataTable).add_columns(
            'endpoint', 'model', 'engine', 'gpu', 'reclaim'
        )
        self.query_one('#models', DataTable).add_columns(
            'model', 'source', 'quant', 'cached'
        )
        leases_tbl = self.query_one('#leases', DataTable)
        leases_tbl.add_column('', width=2, key='sel')  # multi-select marker
        leases_tbl.add_columns(
            'id', 'owner', 'state', 'ttl', 'endpoints', 'deployment'
        )
        deployments_tbl = self.query_one('#deployments', DataTable)
        deployments_tbl.add_column('', width=2, key='sel')  # multi-select marker
        deployments_tbl.add_columns(
            'id', 'engine', 'state', 'lifecycle' if self._is_kube else 'running', 'gpus', 'served',
            'leases', 'held by'
        )
        self.query_one('#ps', DataTable).add_columns(
            'name', 'status', 'serves', 'started', 'ports'
        )
        self.query_one('#gpus', DataTable).add_columns(
            'gpu', 'name', 'util%', 'mem (used/total)', 'temp'
        )
        # Loading notes: these panes are filled by subprocess observes (docker
        # compose ps / nvidia-smi) that run in workers on their own beat, so
        # between the pane becoming visible and the first poll landing they
        # would silently sit empty. Show '(loading…)' instead, and prime the
        # diff caches with a sentinel no real poll produces so the first real
        # fill (even an empty one) rebuilds over the placeholder.
        self.query_one('#ps', DataTable).add_row(
            '(loading…)', '-', '-', '-', '-'
        )
        self._ps_rows_cache = [('__loading__',) * 5]
        self.query_one('#gpus', DataTable).add_row(
            '…', '(loading…)', '-', '-', '-'
        )
        self._gpus_rows_cache = [('__loading__',) * 5]
        rendered = getattr(self.controller.backend, 'rendered_file', None)
        self.query_one('#compose-path', Static).update(
            f'rendered: {rendered or "(this backend renders no file)"}'
        )
        if self._is_kube:
            self.query_one('#cluster-nodes', DataTable).add_columns(
                'node', 'Ready', 'scheduling', 'GPUs allocatable', 'GPUs requested', 'product', 'GiB', 'GFD', 'runtime evidence')
            self.query_one('#cluster-pods', DataTable).add_columns(
                'pod', 'node', 'phase / reason', 'Ready', 'restarts', 'GPUs requested')
            self.query_one('#compose-path', Static).update(
                f'Backend: kubeai · recovery snapshot: {(self.controller.ledger.profile() or {}).get("backend", "none")} · '
                f'namespace: {self.controller.backend.namespace} · '
                f'API: {self.controller.backend.base_url} · Kubernetes schedules Models')
            self.query_one('#system', Collapsible).title = 'local host (not cluster metrics)'
        # Capture docker's own chatter (up/down progress on stderr) into the
        # logs pane instead of letting it bleed onto the full-screen terminal.
        self._install_quiet_docker()
        self._apply_sizes()
        self._fill_catalog()
        self._update_api_urls()
        self._update_api_curl()
        self._first_paint()           # instant paint from cheap ledger state
        # `docker compose logs -f` is a live subprocess, not a poll, so the
        # collapsed gate in _collect does not stop it. Starting it for a pane
        # nobody is looking at costs a process and a stream of lines from
        # startup onward. _sync_pane_state starts it when the pane opens.
        if not self.query_one('#docker', Collapsible).collapsed:
            self._restart_logs(self._log_service)
        self._refresh_timer = self.set_interval(
            self.ledger_interval, self.action_refresh
        )
        self.set_interval(LOG_DRAIN_S, self._drain_logs)
        # Held directly: query_one searches the active screen, which is a
        # dialog's while one is open.
        self._activity_widget = self.query_one('#activity', Static)
        self.set_interval(0.1, self._draw_activity)
        self._start_stall_watchdog()
        self.query_one('#endpoints', DataTable).focus()
        self.call_after_refresh(self._first_frame_drawn)

    def _first_frame_drawn(self) -> None:
        self.first_frame_s = _seconds_since_process_start()
        if self._exit_after_paint:
            self.exit()

    def on_unmount(self) -> None:
        self._terminate_logs()
        if self._watchdog_stop is not None:
            self._watchdog_stop.set()
        # Quit must not wait for the background refresh's `docker compose ps`:
        # Python joins worker threads at exit. Read-only queries only.
        from .leasing.compose import cancel_running_queries

        cancel_running_queries()

    # -- responsiveness ------------------------------------------------------

    def _start_stall_watchdog(self) -> None:
        """Report any UI-thread stall, with the stack that caused it.

        A 0.1 s timer on the UI loop moves a heartbeat; a watchdog thread notices
        when it stops, samples the UI thread's stack while it is stuck, and
        reports the stall once it ends: its length in the TUI log, the stack in
        the error log file. "The TUI froze" then comes with what it was doing.
        """
        import sys
        import threading

        ui_thread = threading.get_ident()
        stop = threading.Event()
        self._watchdog_stop = stop

        def beat() -> None:
            self._beat = time.monotonic()

        self.set_interval(0.1, beat)

        def watch() -> None:
            import traceback

            stalled_since = None
            stack: list[str] = []
            while not stop.wait(0.1):
                behind = time.monotonic() - self._beat
                if behind >= STALL_REPORT_S:
                    if stalled_since is None:
                        stalled_since = self._beat
                        # The first sample, half a second in, is inside whatever
                        # blocks; later ones can catch the loop catching up.
                        frame = sys._current_frames().get(ui_thread)
                        if frame is not None:
                            stack = traceback.format_stack(frame)
                elif stalled_since is not None:
                    length = self._beat - stalled_since
                    try:
                        self.call_from_thread(self._report_stall, length, stack)
                    except Exception:  # noqa: BLE001 - app shutting down
                        return
                    stalled_since, stack = None, []

        threading.Thread(target=watch, name='tui-stall-watchdog', daemon=True).start()

    def _report_stall(self, length: float, stack: list[str]) -> None:
        # The innermost frames in infer_stack say what to fix; the file keeps all.
        ours = [f for f in stack if 'infer_stack' in f] or stack
        where = ours[-1].strip().splitlines()[0] if ours else '(no stack)'
        path = self.error_log_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as handle:
                handle.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} '
                             f'UI stalled {length:.1f}s\n')
                handle.writelines(stack)
        except OSError:
            pass
        self.app_log(f'UI stalled {length:.1f}s in {where} (stack: {path})', level='warn')

    # -- theming for docker output bleed ----------------------------------

    def _install_quiet_docker(self) -> None:
        """Route ``docker`` output to the logs pane, not the terminal.

        Only where the backend runs Docker with the default runner: the kubeai
        backend runs ``kubectl`` through the same seam, and the Docker
        runner's allowlisted environment has no ``KUBECONFIG`` (every kubectl
        call from the TUI used to fail); an injected runner is the caller's
        and is left alone. The kubeai backend's gateway is a Compose project
        of its own, so it is wrapped too.
        """
        from .leasing.compose import _default_docker_run

        def quiet(target) -> None:
            original = getattr(target, 'run', None)
            if original is not _default_docker_run:
                return

            def quiet_run(args: list[str], **kwargs) -> str:
                # Same bounded, explicit-environment runner as the CLI; only
                # stderr is redirected to the logs pane, unless the caller
                # takes it.
                noisy = not any(a == 'ps' for a in args)
                sink = (
                    (lambda line: self.call_from_thread(self._append_log, line))
                    if noisy else (lambda line: None)
                )
                kwargs.setdefault('stderr_lines', sink)
                return _default_docker_run(args, **kwargs)

            target.run = quiet_run

        backend = self.controller.backend
        quiet(backend)
        quiet(getattr(backend, 'gateway', None))
        if hasattr(backend, 'progress'):
            backend.progress = self._backend_progress

    def _backend_progress(self, message: str) -> None:
        """A long backend step (an image pull) reporting from a worker thread."""
        try:
            self.call_from_thread(self._show_progress, message)
        except RuntimeError:           # already on the UI thread
            self._show_progress(message)

    def _on_section_mounted(self, section_id: str | None) -> None:
        """A deferred tab now exists: fill what was set before it did."""
        if section_id == 'section-api':
            self._update_api_urls()
            self._update_api_curl()
            self._sync_api_models(list(getattr(self, '_api_models_wanted', [])))

    def _show_progress(self, message: str) -> None:
        self._status(message)          # also recorded in the TUI log
        self._activity_note = message  # and beside the running action

    def _draw_activity(self) -> None:
        """The activity line: what is running, for how long, and its progress."""
        widget = getattr(self, '_activity_widget', None)
        if widget is None:
            return
        if not self._activity:
            if widget.display:
                widget.display = False
                self._activity_note = ''
            return
        now = time.monotonic()
        spin = SPINNER[int(now * 10) % len(SPINNER)]
        parts = [f'{label} · {now - started:.0f}s'
                 for label, started in sorted(self._activity.values(), key=lambda v: v[1])]
        note = f'  —  {self._activity_note}' if self._activity_note else ''
        widget.update(f'{spin} ' + '  |  '.join(parts) + note)
        widget.display = True

    # -- resizable panes ---------------------------------------------------

    def _log_height(self, rows: int | None = None) -> int:
        """The runtime pane's log height: the chosen one, capped near half the
        screen, so on a small terminal the lease and deployment tables keep
        rows when the pane opens (its tabs and picker take ~9 rows already)."""
        # The tabbed area holds the tab strip (2) and the source picker (3)
        # before any log line: 8 is those and three lines.
        rows = rows or self.size.height or 50
        return max(8, min(self._log_h, rows // 2 - 4))

    #: Below this many rows the pane descriptions give way to tables and logs.
    COMPACT_ROWS = 32

    @staticmethod
    def _auto_sidebar(columns: int) -> int:
        """The catalog sidebar's width before anyone drags it.

        38 fits an 80-column terminal beside the tables; a wide terminal gives
        the catalog's columns room instead of truncating them next to empty
        space.

        >>> [InferStackTUI._auto_sidebar(c) for c in (80, 120, 160, 200, 300)]
        [38, 40, 53, 64, 64]
        """
        return max(38, min(64, columns // 3))

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.height < self.COMPACT_ROWS, 'compact')
        if not self._sidebar_set:
            self._sidebar_w = self._auto_sidebar(event.size.width)
        try:
            # The event's size: the app's own still reads the old one here.
            self._apply_sizes(event.size.height)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def _apply_sizes(self, rows: int | None = None) -> None:
        self.query_one('#sidebar').styles.width = self._sidebar_w
        self.query_one('#docker-tabs').styles.height = self._log_height(rows)
        # Fixed heights only matter beside a divider; a tab fills its pane.
        if not self.TABBED_CATALOG:
            self.query_one('#models').styles.height = self._models_h
        if not self.TABBED_TABLES:
            self.query_one('#leases-pane').styles.height = self._leases_h

    def _drag_sidebar(self, delta: int) -> None:
        # Allow the full width range (down to a sliver, up to nearly all of it),
        # not just the middle — clamp against the actual terminal width.
        hi = max(20, self.size.width - 12)
        self._sidebar_set = True
        self._sidebar_w = max(10, min(hi, self._sidebar_w + delta))
        self._apply_sizes()

    def _drag_logs(self, delta: int) -> None:
        # Dragging the divider down (delta > 0) makes the runtime pane shorter.
        self._log_h = max(6, min(60, self._log_h - delta))
        self._apply_sizes()

    def _drag_models(self, delta: int) -> None:
        # Divider above the models table (models fixed-height, endpoints flexes):
        # drag down = bar follows the cursor down = models shorter.
        self._models_h = max(3, min(40, self._models_h - delta))
        self._apply_sizes()

    def _drag_tables(self, delta: int) -> None:
        # Divider between the leases pane (fixed-height) and deployments pane
        # (flexes): drag down = bar follows the cursor down = leases taller.
        hi = max(8, self.size.height - 10)
        self._leases_h = max(6, min(hi, self._leases_h + delta))
        self._apply_sizes()

    def action_sidebar_narrower(self) -> None:
        self._drag_sidebar(-4)

    def action_sidebar_wider(self) -> None:
        self._drag_sidebar(4)

    def action_logs_shorter(self) -> None:
        self._drag_logs(2)

    def action_logs_taller(self) -> None:
        self._drag_logs(-2)

    def action_toggle_docker(self) -> None:
        col = self.query_one('#docker', Collapsible)
        col.collapsed = not col.collapsed

    def action_copy_status(self) -> None:
        """Copy the status line (often a URL/command) to the clipboard."""
        text = str(self.query_one('#status', Static).render())
        if not self._copy(text):
            self._status('copy failed — install wl-copy/xclip, or enable OSC 52')

    # -- catalog -----------------------------------------------------------

    def _fill_catalog(self) -> None:
        eps = self.query_one('#endpoints', DataTable)
        eps.clear()
        self._endpoint_names = []
        for name in sorted(self.catalog.endpoints):
            ep = self.catalog.endpoints[name]
            external = getattr(ep, 'external', None)
            if external is not None:
                # A server that runs elsewhere: no model entry, GPU or reclaim.
                eps.add_row(name, external.model, 'external', '-', '-')
                self._endpoint_names.append(name)
                continue
            indices = (getattr(ep, 'placement', {}) or {}).get('gpu_indices')
            gpu = ','.join(str(i) for i in indices) if indices else 'auto'
            eps.add_row(
                name, getattr(ep, 'model', '') or '-',
                getattr(ep, 'engine', '') or '-',
                gpu,
                str(getattr(ep, 'reclaim', '') or '-'),
            )
            self._endpoint_names.append(name)
        models = self.query_one('#models', DataTable)
        models.clear()
        self._model_names = []
        hub = self._hf_hub_dir()
        for name in sorted(self.catalog.models):
            m = self.catalog.models[name]
            source = getattr(m, 'source', '') or ''
            quant = getattr(m, 'quantization', None) or '-'
            models.add_row(name, source, quant, self._cached_label(source, hub))
            self._model_names.append(name)
        self._update_catalog_help()

    @staticmethod
    def _hf_hub_dir() -> Path | None:
        """Host Hugging Face hub cache dir (best-effort) for a 'cached?' check."""
        try:
            from .config import default_state_paths
            hf = default_state_paths().get('hf_cache')
            return Path(hf).expanduser() / 'hub' if hf else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _cached_label(source: str, hub: Path | None) -> str:
        """'yes'/'no'/'-' whether a model's weights look present (no slow du)."""
        if not source:
            return '-'
        if not source.startswith('hf://'):
            try:
                return 'yes' if Path(source).expanduser().exists() else 'no'
            except Exception:  # noqa: BLE001
                return '-'
        if hub is None:
            return '?'
        repo = source[len('hf://'):].split('@', 1)[0]
        try:
            return 'yes' if (hub / f'models--{repo.replace("/", "--")}').exists() \
                else 'no'
        except Exception:  # noqa: BLE001
            return '-'

    def _sync_api_models(self, names: list[str]) -> None:
        """Select running text endpoints for the LiteLLM-only API and Chat tabs."""
        names = [n for n in names if self._protocol_for(n) in ('chat', 'completions')]
        self._api_models_wanted = names
        self._ready_endpoints = names
        try:
            chat = cast('ChatPane', self.query_one('#section-chat'))
        except NoMatches:
            pass
        else:
            if chat.is_mounted:
                chat.sync_models(names)
        if self._is_kube:
            self._update_kube_api_readiness(names)
        signature = (tuple(names), tuple(n in self._kube_verified for n in names) if self._is_kube else ())
        if signature == self._api_select_signature:
            return
        try:
            select = self.query_one('#api-model', Select)
        except NoMatches:
            return          # the API tab is not built yet; filled when it is
        self._api_select_signature = signature
        current = None if _select_is_blank(select.value) else select.value
        select.set_options([((n + (' (generation verified)' if n in self._kube_verified else
                                    ' (replica ready; generation unverified)')) if self._is_kube else n, n)
                            for n in names])
        if current in names:
            select.value = current
        elif names:
            select.value = names[0]

    def _update_kube_api_readiness(self, names):
        text = ('Only replica-ready endpoints are offered. Send/Test all verifies generation on demand; '
                'passive monitoring makes no generation requests.')
        if self._kube_verified:
            text += '\nLast successful generation: ' + ', '.join(
                f'{ep} at {proof[1]}' for ep, proof in sorted(self._kube_verified.items()))
        if self._kube_model_error:
            text += '\nModel readiness unknown: ' + self._kube_model_error
        if text == self._api_readiness_text:
            return
        try:
            self.query_one('#api-readiness', Static).update(text)
            self._api_readiness_text = text
        except NoMatches:
            pass

    def _record_kube_generation(self, model, token, success):
        if not self._is_kube:
            return
        if success and token and self._kube_tokens.get(model) == token:
            self._kube_verified[model] = (token, time.strftime('%H:%M:%S'))
        elif not success:
            existing = self._kube_verified.get(model)
            if existing and existing[0] == token:
                self._kube_verified.pop(model, None)
        self._sync_api_models(list(self._api_models_wanted))

    def _update_catalog_help(self) -> None:
        help_ = self.query_one('#catalog-help', Static)
        if not self._endpoint_names:
            help_.update(
                'No endpoints yet. Press [b]g[/b] to suggest a set sized to '
                'your GPUs, [b]i[/b] to browse known profiles, or [b]m[/b]/[b]n[/b] '
                'to add a custom model/endpoint.'
            )
        else:
            help_.update(
                'Select an endpoint and Acquire it, or browse known models ([b]i[/b]). '
                'Ctrl+click a served one to open it in Open WebUI.'
            )

    def _catalog_stamp(self):
        """The catalog file's (mtime, size), or None when there is none."""
        try:
            st = self.catalog_path.stat() if self.catalog_path else None
        except OSError:
            return None
        return None if st is None else (st.st_mtime_ns, st.st_size)

    def _reload_catalog_if_changed(self) -> None:
        """Pick up an edit made outside the TUI (checked on each refresh)."""
        stamp = self._catalog_stamp()
        if stamp is not None and stamp != getattr(self, '_catalog_seen', None):
            self._reload_catalog()

    def _reload_catalog(self) -> None:
        if not self.catalog_path or not self.catalog_path.exists():
            return
        # Remember this version even if it fails to load: a half-saved edit is
        # reported once, not on every refresh until it is fixed.
        self._catalog_seen = self._catalog_stamp()
        try:
            from .leasing import Catalog
            self.catalog = Catalog.load(self.catalog_path)
            update_catalog = getattr(
                self.controller, 'set_invocation_catalog', None
            )
            if update_catalog is not None:
                update_catalog(self.catalog)
        except Exception as ex:  # noqa: BLE001
            self._refuse(f'catalog reload failed: {ex}', level='error')
            return
        self._fill_catalog()

    # -- monitor -----------------------------------------------------------

    def _collect(self) -> dict[str, Any]:
        """Gather ledger + observed state. Safe to call off the UI thread.

        Only data for a *visible* (expanded, active) pane is polled — collapse
        the docker / system panes (or sit on another docker tab) and the
        expensive ``ps`` / nvidia-smi calls stop.
        """
        try:
            leases, deployments = self.controller.ledger.status(virtual_expiry=True)
            # The always-on expense was re-running observe()/plan() (a
            # `docker compose ps` + placement compute) on *every* tick. The
            # ledger above is cheap and drives the visible refresh; the docker
            # view only needs to refresh every observe_interval, so cache it and
            # reuse the last result between those beats.
            now = time.monotonic()
            if (self._observed_at is None
                    or (now - self._observed_at) >= self.observe_interval):
                if self._is_kube:
                    from .kube.monitor import model_states, snapshot
                    report = self._cluster_snapshot
                    if (report is None or report['models'] is None or self._cluster_at is None
                            or now - self._cluster_at >= self.observe_interval):
                        # The global ledger/API observation costs one Model list;
                        # full node/pod monitoring remains gated by the Cluster tab.
                        report = snapshot(self._cluster_manager(), namespace=self.controller.backend.namespace,
                                          resources=('models',))
                    self._kube_states = model_states(report, self._kube_states)
                    self._kube_model_error = report['errors'].get('models', '')
                    self._observed = set(self._kube_states)
                    self._assignments = {}
                else:
                    self._observed, self._assignments = _placement_view(self.controller)
                self._observed_at = now
            data: dict[str, Any] = {
                'leases': leases, 'deployments': deployments,
                'observed': self._observed, 'assignments': self._assignments,
            }
            if self._dashboard_visible and not self._collapsed['docker']:
                if self._instances_at is None or now - self._instances_at >= self.observe_interval:
                    self._instances_cache = self._instance_list()
                    self._instances_at = now
                data['instances'] = self._instances_cache
            if self._dashboard_visible and not self._collapsed['system']:
                data['gpus'] = self._gpu_rows()
                data['sysinfo'] = self._system_line()
            return data
        except Exception as ex:  # noqa: BLE001 - a monitor must never crash
            return {'error': str(ex)}

    def _render(self, data: dict[str, Any]) -> None:
        if 'error' in data:
            self._status(f'refresh error: {data["error"]}')
            return
        self._last_leases = data['leases']
        self._last_deployments = data['deployments']
        self._fill_leases(data['leases'])
        self._fill_deployments(
            data['deployments'], data['observed'], data['assignments'], data['leases']
        )
        if 'instances' in data:
            if data['instances'] is not None:
                self._last_instances = data['instances']
            if self._active_tab == 'tab-containers':
                self._fill_ps(self._ps_rows(data['instances']))
        if 'gpus' in data:
            self._fill_gpus(data['gpus'])
            self.query_one('#sysinfo', Static).update(data.get('sysinfo', ''))
        # Compose observes running services. KubeAI eligibility instead needs
        # replica evidence; a declared Model is not a ready endpoint.
        ready: set[str] = set()
        protocols: dict[str, str] = {}
        for g in data['deployments']:
            if (self._kube_states.get(g.id, {}).get('replica_ready') if self._is_kube
                    else g.id in data['observed']):
                ready.update(g.served)
                for name, payload in g.served.items():
                    proto = payload.get('protocol') if isinstance(payload, dict) \
                        else None
                    if proto:
                        protocols[name] = proto
        if self._is_kube:
            self._kube_tokens = {ep: tuple(sorted(
                (g.id, self._kube_states[g.id]['identity']) for g in data['deployments']
                if ep in g.served and self._kube_states.get(g.id, {}).get('replica_ready')))
                for ep in ready}
            self._kube_verified = {ep: proof for ep, proof in self._kube_verified.items()
                                   if self._kube_tokens.get(ep) == proof[0]}
        self._ready_protocols = protocols
        self._sync_api_models(sorted(ready))
        self._update_summary(data['leases'], data['deployments'], data['observed'])
        self._sync_log_services()

    def _sync_pane_state(self) -> None:
        """Read live collapse + active-tab state (UI thread) so the polling gate
        in ``_collect`` reflects reality — Collapsible.Toggled doesn't fire on
        every path, so don't depend on it alone."""
        try:
            was_logs_visible = self._logs_visible
            self._collapsed['docker'] = \
                self.query_one('#docker', Collapsible).collapsed
            self._collapsed['system'] = \
                self.query_one('#system', Collapsible).collapsed
            self._active_tab = self.query_one('#docker-tabs', TabbedContent).active
            dashboard = len(self.screen_stack) == 1 and self.query_one('#top', TabbedContent).active == 'tab-dashboard'
            self._dashboard_visible = dashboard
            self._cluster_visible = (self._is_kube and dashboard and
                                     not self._collapsed['docker'] and self._active_tab == 'tab-cluster')
            # Follow logs only while somebody can see them.
            self._logs_visible = dashboard and not self._collapsed['docker'] and self._active_tab == 'tab-logs'
            if self._logs_visible and not was_logs_visible:
                self._resume_visible_logs()
            elif was_logs_visible and not self._logs_visible:
                self._terminate_logs()
        except Exception:  # noqa: BLE001
            pass

    def _refresh_now(self) -> None:
        """Synchronous collect + render (also what tests rely on)."""
        self._sync_pane_state()
        self._render(self._collect())

    def _refresh_ledger_snapshot(self) -> None:
        """Refresh cheap ledger-backed tables without polling Docker.

        Mutation completion runs on the UI thread.  Repaint the new lease /
        deployment rows before publishing the mutation status, so DataTable's
        RowHighlighted messages cannot immediately overwrite a useful
        ``acquired … lease …`` result with a relationship hint.  The normal
        background refresh still follows to update observed/running state.
        """
        try:
            leases, deployments = self.controller.ledger.status(
                virtual_expiry=True
            )
        except Exception:  # noqa: BLE001 - mutation result is still useful
            return
        self._last_leases = leases
        self._last_deployments = deployments
        self._fill_leases(leases)
        self._fill_deployments(
            deployments, self._observed, self._assignments, leases
        )
        self._update_summary(leases, deployments, self._observed)

    def _first_paint(self) -> None:
        """Paint immediately from cheap in-memory ledger state, then kick the
        docker observe to the worker — so mount never blocks on `docker
        compose ps` (which used to freeze the very first frame)."""
        self._sync_pane_state()
        try:
            leases, deployments = self.controller.ledger.status(virtual_expiry=True)
        except Exception as ex:  # noqa: BLE001 - first paint must not crash mount
            self._status(f'refresh error: {ex}')
            return
        self._render({
            'leases': leases, 'deployments': deployments,
            'observed': self._observed, 'assignments': self._assignments,
        })
        self._refresh_bg()

    def _apply_poll_settings(self) -> None:
        """Restart the refresh timer at the current ledger cadence and force the
        next observe to run, so changes from the TUI settings tab take effect at once."""
        if self._refresh_timer is not None:
            self._refresh_timer.stop()
        self._refresh_timer = self.set_interval(
            self.ledger_interval, self.action_refresh
        )
        self._observed_at = None

    @work(thread=True, exclusive=True, group='refresh')
    def _refresh_bg(self) -> None:
        data = self._collect()
        self.call_from_thread(self._render, data)

    def action_refresh_now(self) -> None:
        """The `r` key: a refresh the user asked for (the timer calls
        ``action_refresh`` directly, and must not fill the TUI log). It also
        rereads the catalog, edited or not."""
        self._cli(cli.command('status'))
        self._reload_catalog()
        self._observed_at = self._instances_at = self._cluster_at = None
        self.action_refresh()

    def action_refresh(self) -> None:
        self._sync_pane_state()   # capture pane state on the UI thread first
        self._reload_catalog_if_changed()
        # Textual exclusive workers cancel delivery, not an in-flight subprocess.
        # Never spawn overlapping refreshes when Kubernetes is slow/unreachable.
        if not any(w.group == 'refresh' and not w.is_finished for w in self.workers):
            self._refresh_bg()
        if self._cluster_visible:
            self._request_cluster_refresh()

    def _update_summary(self, leases, deployments, observed) -> None:
        active = sum(1 for le in leases if str(le.state) == 'active')
        running = sum(1 for g in deployments if g.id in observed)
        # Until the first docker observe lands (it runs in a worker; the first
        # paint is ledger-only), the running counts would read as a confident
        # "0 running" — say we're still observing instead of silently lying.
        observing = self._observed_at is None
        running_label = 'observing…' if observing else f'{running} declared' if self._is_kube else f'{running} running'
        # Assign only on change: Textual repaints a pane whenever its border
        # title is set, even to the same text, and these two panes hold the
        # lease and deployment tables -- most of the screen, every tick
        # (~7 KB/s of terminal output while nothing changed).
        try:
            docker = self.query_one('#docker', Collapsible)
            title = f'runtime — {running_label}'
            if docker.title != title:
                docker.title = title
            for pane, text in (
                ('#leases-pane', f'leases — {active} active / {len(leases)}'),
                ('#deployments-pane',
                 f'deployments — {running_label} / {len(deployments)}'),
            ):
                widget = self.query_one(pane)
                if widget.border_title != text:
                    widget.border_title = text
            if self.TABBED_TABLES:
                # A hidden tab's counts show on its label.
                tabs = self.query_one('#table-tabs', TabbedContent)
                for pane_id, text in (
                    ('pane-leases', f'Leases {active}/{len(leases)}'),
                    ('pane-deployments', f'Deployments {"…" if observing else running}'
                                        f'/{len(deployments)}'),
                ):
                    tab = tabs.get_tab(pane_id)
                    if str(tab.label) != text:
                        tab.label = text
        except Exception:  # noqa: BLE001
            pass

    def _diff_fill(
        self, table: DataTable, new_rows: list[tuple], cache_attr: str,
        *, id_index: int | None,
    ) -> None:
        """Reconcile ``table`` to ``new_rows`` with the least churn.

        Idle poll (rows identical to last time) → do nothing. Same set of rows
        with a few cells changed → ``update_cell_at`` only those cells, which
        leaves the cursor/scroll untouched and doesn't flicker. Rows added,
        removed or reordered → fall back to clear()+rebuild, restoring the
        cursor *and* scroll offset afterwards (see ``_restore_view``) so the
        viewport doesn't jump to the top. ``id_index`` is the column whose value
        identifies a row across polls (None = always rebuild).
        """
        cached: list[tuple] = getattr(self, cache_attr)
        if new_rows == cached:
            return
        same_shape = (
            id_index is not None
            and len(new_rows) == len(cached)
            and all(n[id_index] == c[id_index]
                    for n, c in zip(new_rows, cached))
        )
        if cached and same_shape:
            for r, (new, old) in enumerate(zip(new_rows, cached)):
                for col, (nv, ov) in enumerate(zip(new, old)):
                    if nv != ov:
                        table.update_cell_at(Coordinate(r, col), nv)
        else:
            cursor = table.cursor_row
            scroll_x, scroll_y = table.scroll_offset
            table.clear()
            for row in new_rows:
                table.add_row(*row)
            self._restore_view(table, cursor, scroll_x, scroll_y)
        setattr(self, cache_attr, new_rows)

    def _fill_leases(self, leases) -> None:
        table = self.query_one('#leases', DataTable)
        self._lease_sel &= {le.id for le in leases}  # drop selections for gone rows
        self._lease_ids = [le.id for le in leases]
        # The 'deployment' column is the join key: it lists the same deployment
        # id(s) shown in the deployments pane, so lease -> deployment is visible.
        new_rows = [
            (
                SELECT_MARK if le.id in self._lease_sel else '',
                le.id, le.owner, str(le.state), _lease_ttl(le),
                ','.join(le.endpoints) or '-',
                ','.join(le.deployment_ids) or '-',
            )
            for le in leases
        ]
        self._diff_fill(table, new_rows, '_leases_rows', id_index=1)

    def _fill_deployments(self, deployments, observed, assignments, leases) -> None:
        table = self.query_one('#deployments', DataTable)
        self._dep_sel &= {g.id for g in deployments}  # drop selections for gone rows
        self._deployment_ids = [g.id for g in deployments]
        # owners of the active leases holding each deployment (the "many" side)
        owners: dict[str, list[str]] = {}
        for le in leases:
            if le.state == LeaseState.ACTIVE:
                for gid in le.deployment_ids:
                    owners.setdefault(gid, []).append(le.owner)
        new_rows = [
            (
                SELECT_MARK if g.id in self._dep_sel else '',
                g.id, g.engine, str(g.state),
                (self._kube_states.get(g.id, {}).get('stage', 'unknown' if self._kube_model_error else 'absent')
                 if self._is_kube else _running_label(g.id, observed)),
                _gpu_label(g.id, observed, assignments),
                ','.join(sorted(g.served)) or '-',
                str(g.demand), ','.join(owners.get(g.id, [])) or '-',
            )
            for g in deployments
        ]
        self._diff_fill(table, new_rows, '_deployments_rows', id_index=1)

    def _fill_ps(self, rows) -> None:
        table = self.query_one('#ps', DataTable)
        if rows is None:
            new_rows = [('(cannot read the runtime)', '-', '-', '-', '-')]
        else:
            new_rows = [
                (row['name'], row['status'], row['serves'] or '-',
                 row['started'] or '-', row['ports'] or '-')
                for row in rows
            ]
        if rows is not None and not rows:
            new_rows = [('(nothing running)', '-', '-', '-', '-')]
        self._diff_fill(table, new_rows, '_ps_rows_cache', id_index=0)

    def _fill_gpus(self, rows) -> None:
        table = self.query_one('#gpus', DataTable)
        if rows is None:
            new_rows = [('—', 'nvidia-smi not found on this host', '-', '-', '-')]
        elif not rows:
            new_rows = [('—', '(no GPUs reported)', '-', '-', '-')]
        else:
            new_rows = [
                (idx, name, f'{util}%', f'{used}/{total} MiB', f'{temp}°C')
                for idx, name, util, used, total, temp in rows
            ]
        self._diff_fill(table, new_rows, '_gpus_rows_cache', id_index=0)

    @staticmethod
    def _restore_view(
        table: DataTable, row: int, scroll_x: int, scroll_y: int
    ) -> None:
        """Put the cursor *and* scroll offset back after a clear()+rebuild.

        ``DataTable.clear()`` snaps both the cursor and the scroll offset to
        the top, so a rebuilt table would otherwise jump to row 0 on every poll
        that adds / removes / reorders a row. Restoring only the cursor isn't
        enough: ``move_cursor`` (and the cursor-coordinate watcher) scroll the
        cursor *into view*, which still yanks the viewport whenever the user has
        scrolled away from the cursor row. So restore the user's exact scroll
        offset, and make sure that restore is what lands last.

        Timing: both the cursor's scroll-into-view and our ``scroll_to`` are
        deferred via ``call_after_refresh`` because the post-``add_row`` virtual
        height is only recomputed on the next idle — scrolling sooner clamps
        against a stale (usually zero) height. This is exactly why
        ``DataTable.move_cursor`` defers too. ``call_after_refresh`` runs FIFO,
        and the cursor's scroll is queued (by ``move_cursor`` below) before
        ours, so our offset wins.
        """
        if table.row_count:
            # scroll=False: don't let the cursor drag the viewport — we restore
            # the user's own scroll offset just below, and it must win.
            table.move_cursor(
                row=min(max(row, 0), table.row_count - 1), scroll=False
            )
        table.call_after_refresh(
            table.scroll_to, x=scroll_x, y=scroll_y, animate=False
        )

    # -- system info -------------------------------------------------------

    def _gpu_rows(self) -> list[list[str]] | None:
        """nvidia-smi rows, or ``None`` when nvidia-smi is unavailable."""
        import shutil

        if not shutil.which('nvidia-smi'):
            return None
        try:
            out = subprocess.run(
                ['nvidia-smi',
                 '--query-gpu=index,name,utilization.gpu,memory.used,'
                 'memory.total,temperature.gpu',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5,
            )
        except Exception:  # noqa: BLE001
            return []
        rows = []
        for line in out.stdout.splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 6:
                rows.append(parts[:6])
        return rows

    def _system_line(self) -> str:
        """A compact host CPU/mem/load line from /proc (best-effort)."""
        import os

        bits = []
        try:
            la = Path('/proc/loadavg').read_text().split()[:3]
            bits.append('load ' + ' '.join(la))
        except Exception:  # noqa: BLE001
            pass
        try:
            mem = {}
            for line in Path('/proc/meminfo').read_text().splitlines():
                key, _, val = line.partition(':')
                mem[key] = val.strip()
            total = int(mem['MemTotal'].split()[0])      # kB
            avail = int(mem['MemAvailable'].split()[0])
            used_g = (total - avail) / 1024 / 1024
            total_g = total / 1024 / 1024
            bits.append(f'mem {used_g:.1f}/{total_g:.1f} GiB')
        except Exception:  # noqa: BLE001
            pass
        bits.append(f'cpus {os.cpu_count()}')
        return '   ·   '.join(bits)

    # -- docker ps ---------------------------------------------------------

    def _instance_list(self):
        """What the backend runs (worker thread), or ``None`` if unreadable."""
        try:
            backend = self.controller.backend
            report = self._cluster_snapshot
            self._instance_warning = ''
            if (self._is_kube and report is not None and report['pods'] is not None
                    and self._cluster_at is not None
                    and time.monotonic() - self._cluster_at < max(15, self.observe_interval)):
                import json

                from .leasing.instances import KUBERNETES, from_residency
                from .leasing.residency import residency_from_pods
                pods = [p for p in report['pods']
                        if p.get('metadata', {}).get('namespace') == backend.namespace
                        and p.get('metadata', {}).get('labels', {}).get('infer-stack/managed') == 'true']
                instances = from_residency(residency_from_pods(json.dumps({'items': pods})),
                                           runtime=KUBERNETES, namespace=backend.namespace)
                if backend.gateway is not None:
                    try:
                        instances += list(backend.gateway.instances())
                    except Exception as ex:
                        self._instance_warning = f'Gateway instances unavailable: {ex}'
                return instances
            return list(backend.instances())
        except Exception:  # noqa: BLE001 - a monitor must never crash
            return None

    def _ps_rows(self, instances) -> list[dict[str, str]] | None:
        """Rows for the Instances table (same shape as ``infer-stack ps``)."""
        from .leasing.instances import local_time

        if instances is None:
            return None
        served = {g.id: sorted(g.served) for g in (self._last_deployments or [])}
        return [{
            'name': i.name,
            'status': i.status,
            'serves': (', '.join(served.get(i.deployment_id, []))
                       if i.deployment_id else '(front door)'),
            'started': local_time(i.started),
            'ports': i.ports,
        } for i in instances]

    def _service_names(self) -> list[str]:
        """Names of the instances last seen (refreshed by the worker)."""
        return sorted({i.name for i in self._last_instances})

    def _engine_names(self) -> list[str]:
        """Names of the last-seen instances that serve a deployment."""
        return sorted({i.name for i in self._last_instances if i.is_engine})

    def _sync_log_services(self) -> None:
        names = self._service_names()
        if names == self._service_options:
            return
        self._service_options = names
        select = self.query_one('#logsvc', Select)
        options = [
            ('(engines)', ENGINE_SERVICES),
            ('(everything)', ALL_SERVICES),
        ] + [(n, n) for n in names]
        # Keep whatever is selected. The two sentinels are not service names,
        # so they have to be allowed through explicitly or refreshing the
        # service list would silently knock the view back to a default.
        keep = (
            self._log_service
            if self._log_service in names
            or self._log_service in (ENGINE_SERVICES, ALL_SERVICES)
            else ENGINE_SERVICES
        )
        # Not a user choice, so it must not reach on_select_changed:
        # set_options posts a Changed carrying '' -- which is ALL_SERVICES --
        # and that switched the engines view to every service, gateway
        # included, on each refresh that saw the service list change.
        with select.prevent(Select.Changed):
            select.set_options(options)
            select.value = keep
        self._log_service = keep
        # The engines view names its services when the stream starts, so a
        # stream begun before an engine existed would never show it, and one
        # begun with an engine that has since left would miss its successor.
        # The selection did not change, so no Select.Changed will restart it.
        if (self._log_service == ENGINE_SERVICES
                and not self._collapsed['docker']
                and self._dashboard_visible and self._active_tab == 'tab-logs'):
            self._restart_logs(ENGINE_SERVICES)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == 'api-model':
            self._update_api_curl()
            return
        if event.select.id != 'logsvc':
            return
        service = '' if _select_is_blank(event.value) else str(event.value)
        if service != self._log_service:
            self._log_service = service
            self._restart_logs(service)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == 'api-prompt':
            self._update_api_curl()

    def _default_proc_factory(self) -> Callable[[str | None], Any]:
        def factory(service):
            from .leasing.instances import LogFollower

            backend = self.controller.backend
            if isinstance(service, (list, tuple)):
                wanted: set[str] | None = {str(s) for s in service}
            else:
                wanted = {str(service)} if service else None

            def listing():
                found = backend.instances()
                return [i for i in found if wanted is None or i.name in wanted]

            return LogFollower(listing, prefix='auto')

        return factory

    def _restart_logs(self, service: str) -> None:
        # Invalidate the old worker *before* terminating its subprocess. Docker
        # may have buffered output ready even after SIGTERM; without a stream
        # generation those stale lines can appear under the newly selected
        # service (the observed LiteLLM-in-vLLM-pane failure).
        self._log_generation += 1
        generation = self._log_generation
        self._stop_log_proc()
        log = self.query_one('#logs', RichLog)
        log.clear()
        self._log_lines = []
        self._log_backlog.clear()
        self._log_dropped = 0
        target, label = self._resolve_log_target(service)
        if target is NO_LOG_TARGET:
            log.write(f'— {label} —')
            return
        log.write(f'— following logs: {label} —')
        self._stream_logs(target, generation)

    def _resume_visible_logs(self):
        # A source change deliberately clears the pane; reopening the same
        # pane retains backend action output captured while its stream paused.
        previous = list(self._log_lines[-LOG_PANE_LINES:])
        self._restart_logs(self._log_service)
        if previous:
            self.query_one('#logs', RichLog).write('— earlier runtime output —')
            self._write_log_lines(previous)
            self.query_one('#logs', RichLog).write('— live stream resumed —')

    def _resolve_log_target(self, service: str):
        """(what to hand `docker compose logs`, what to show the user).

        ENGINE_SERVICES expands to the concrete non-gateway service names. If
        there are none -- nothing deployed yet, or a compose file that could
        not be read -- there is nothing to follow. Never fall back to every
        service: that is the gateway's request spam under a label promising
        its absence, and it stays that way once engines do appear.
        """
        if service == ENGINE_SERVICES:
            names = self._engine_names()
            if not names:
                return NO_LOG_TARGET, (
                    'no engines running; choose (everything) '
                    'for the gateway')
            return names, f'engines: {", ".join(names)}'
        if not service:
            return None, 'everything'
        return service, service

    def _stop_log_proc(self) -> None:
        proc, self._log_proc = self._log_proc, None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass

    def _terminate_logs(self) -> None:
        # Collapse/unmount also invalidates any worker whose proc has not even
        # finished spawning yet.  It will self-terminate when it notices the
        # stale generation below.
        self._log_generation += 1
        self._stop_log_proc()

    @work(thread=True, exclusive=True, group='logs')
    def _stream_logs(self, service, generation: int) -> None:
        proc = self._proc_factory(service)
        if proc is None:
            self.call_from_thread(
                self._append_log_if_current, generation,
                '(nothing to follow — acquire a model)'
            )
            return
        if generation != self._log_generation:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            return
        self._log_proc = proc
        try:
            for line in compact_litellm_tracebacks(proc.stdout):
                if generation != self._log_generation:
                    break
                # Drawn in batches by _drain_logs; deque.append is thread-safe.
                self._log_pending.append((generation, line.rstrip('\n')))
        except Exception:  # noqa: BLE001 - stream ends when the proc dies
            pass
        finally:
            if generation == self._log_generation and self._log_proc is proc:
                self._log_proc = None

    def _append_log_if_current(self, generation: int, line: str) -> None:
        if generation != self._log_generation:
            return
        self._append_log(line)

    def _append_log(self, line: str) -> None:
        self._write_log_lines([line])

    def _write_log_lines(self, lines: list[str]) -> None:
        self._log_lines.extend(lines)
        if len(self._log_lines) > 2 * LOG_PANE_LINES:
            del self._log_lines[:-LOG_PANE_LINES]
        # Engines color their output (vLLM's "(APIServer pid=1)" prefix): as
        # a plain string the escape codes garbled the line; as ANSI they are
        # colors, and _log_lines keeps the raw text for search and copy.
        from rich.text import Text

        self.query_one('#logs', RichLog).write(Text.from_ansi('\n'.join(lines)))

    def _drain_logs(self) -> None:
        """Draw streamed lines: a bounded batch per tick, newest lines kept."""
        pending, backlog = self._log_pending, self._log_backlog
        while pending:
            generation, line = pending.popleft()
            if generation != self._log_generation:
                continue
            if len(backlog) == backlog.maxlen:
                self._log_dropped += 1          # the oldest undrawn line falls off
            backlog.append(line)
        if not backlog:
            return
        batch = [backlog.popleft() for _ in range(min(LOG_DRAIN_LINES, len(backlog)))]
        if self._log_dropped:
            batch.insert(0, f'… {self._log_dropped} earlier line(s) not shown')
            self._log_dropped = 0
        self._write_log_lines(batch)

    # -- the TUI's own log -------------------------------------------------

    def app_log(self, message: str, *, level: str = 'info') -> None:
        """Record what the TUI did. Errors also colour the tab and raise a toast.

        Everything the user triggers goes here, so an action that decided to do
        nothing says why instead of looking broken.
        """
        stamp = time.strftime('%H:%M:%S')
        self._app_log_lines.append(f'{stamp} {level}: {message}')
        colour = {'error': 'red', 'warn': 'yellow'}.get(level)
        body = f'[{colour}]{message}[/{colour}]' if colour else message
        try:
            self.query_one('#applog', RichLog).write(f'[dim]{stamp}[/dim] {body}')
        except Exception:  # noqa: BLE001 - before mount, or during teardown
            pass
        if level == 'error':
            self._app_log_errors += 1
            self._mark_app_log_tab()
            try:
                self.notify(f'{message}\n\nPress `l` for the {APP_LOG_TAB_TITLE} tab.',
                            title='infer-stack error', severity='error', timeout=15.0)
            except Exception:  # noqa: BLE001 - notifications are a bonus
                pass

    def _cli(self, *commands: str) -> None:
        """Log the shell command(s) that do what the user just did here."""
        for text in commands:
            self.app_log(f'CLI: {escape_markup(text)}')

    def _refuse(self, message: str, *, level: str = 'warn') -> None:
        """Report an action the TUI declined to perform, or that failed.

        A refusal is a result, not silence: it raises a popup, keeps the status
        line (which the refresh tick would otherwise wipe), and is recorded in
        the TUI log. Before this, "nothing happened" was indistinguishable from
        "the button is broken".
        """
        self._status(message, sticky_for=15.0)
        self.app_log(message, level=level)
        if level != 'error':                      # errors already notify
            try:
                self.notify(message, title='infer-stack',
                            severity='warning', timeout=10.0)
            except Exception:  # noqa: BLE001 - notifications are a bonus
                pass

    def _mark_app_log_tab(self) -> None:
        """Turn the tab red with a count, so an error is visible from any tab."""
        try:
            tab = self.query_one('#top', TabbedContent).get_tab('tab-applog')
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        tab.label = (
            f'[b red]⚠ {APP_LOG_TAB_TITLE} ({self._app_log_errors})[/b red]'
            if self._app_log_errors else APP_LOG_TAB_TITLE
        )

    def action_show_tab(self, pane: str) -> None:
        """Bring a top-level tab to the front (keys 1-5, the palette)."""
        if pane == 'tab-applog':
            self.action_show_app_log()
            return
        from textual.widgets._tabbed_content import ContentTabs

        top = self.query_one('#top', TabbedContent)
        top.active = pane
        # Focus the tab bar, as action_show_app_log focuses its log: a table
        # still focused on the dashboard would pull the dashboard back.
        top.query_one(ContentTabs).focus()

    def get_system_commands(self, screen):
        yield from super().get_system_commands(screen)
        for i, (label, pane) in enumerate(TOP_TABS, 1):
            yield SystemCommand(f'Go to {label}', f'Show the {label} tab (key {i})',
                                lambda pane=pane: self.action_show_tab(pane))

    def action_show_app_log(self) -> None:
        """Jump to the TUI log (what the status line and the toast point at)."""
        self.query_one('#top', TabbedContent).active = 'tab-applog'
        # Focus follows the tab: otherwise the still-focused dashboard table
        # pulls the active tab straight back to the dashboard.
        self.query_one('#applog', RichLog).focus()

    def action_clear_app_log_errors(self) -> None:
        self._app_log_errors = 0
        self._mark_app_log_tab()

    # -- error reporting ---------------------------------------------------
    #
    # Textual runs actions and background workers on its own message pump: an
    # exception there does not reach a terminal, so without this the UI just
    # does nothing and says nothing. Every failure goes to three places: the
    # status bar (seen), the Logs pane (kept), and a file (post-mortem).

    def error_log_path(self) -> Path:
        from .paths import data_root

        return data_root() / 'tui-errors.log'

    def _report_error(self, what: str, ex: BaseException) -> None:
        import traceback

        detail = f'{type(ex).__name__}: {ex}'
        path = self.error_log_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as handle:
                handle.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} {what}\n')
                traceback.print_exception(type(ex), ex, ex.__traceback__, file=handle)
            where = f' (traceback: {path})'
        except OSError:
            where = ''
        self._status(f'{what}: {detail} — see the {APP_LOG_TAB_TITLE} tab', sticky_for=30.0)
        self.app_log(f'{what}: {detail}{where}', level='error')
        for line in traceback.format_exception(type(ex), ex, ex.__traceback__):
            for part in line.rstrip().splitlines():
                self.app_log(f'    {part}')

    def on_worker_state_changed(self, event) -> None:
        """Surface background-worker failures and cancellations.

        Without this, an exception inside any `@work(thread=True)` handler --
        the catalog editor, acquire, release, the API probes -- leaves the UI
        silent: the click appears to do nothing at all.
        """
        from textual.worker import WorkerState

        worker = event.worker
        name = worker.name or worker.group or 'worker'
        if event.state is WorkerState.RUNNING:
            label = activity_label(worker.description)
            if label is not None:
                self._activity[worker] = (label, time.monotonic())
                self._draw_activity()
        elif event.state in (WorkerState.SUCCESS, WorkerState.ERROR,
                             WorkerState.CANCELLED):
            self._activity.pop(worker, None)
        if event.state is WorkerState.ERROR:
            error = getattr(worker, 'error', None)
            if error is not None:
                self._report_error(f'{name} failed', error)
            else:
                self._status(f'{name} failed (no exception recorded)', sticky_for=20.0)
        elif event.state is WorkerState.CANCELLED and worker.group == 'catalog-editor':
            # Exclusive workers cancel each other; say so rather than looking dead.
            self._status(f'{name} was cancelled (another {worker.group} action started)')

    # -- docker tab / collapse plumbing ------------------------------------

    def on_tabbed_content_tab_activated(
        self, event: TabbedContent.TabActivated
    ) -> None:
        # Only the docker sub-tabs gate polling; the top-level Dashboard/Settings
        # tabs fire this too — ignore those.
        if getattr(event.tabbed_content, 'id', None) == 'top':
            if event.tabbed_content.active == 'tab-chat':
                try:
                    chat = cast('ChatPane', self.query_one('#section-chat'))
                except NoMatches:
                    pass  # lazy mount will initialize capabilities
                else:
                    if chat.is_mounted:
                        chat.refresh_metadata()
            self.action_refresh()
            return
        if getattr(event.tabbed_content, 'id', None) != 'docker-tabs':
            return
        self._active_tab = self.query_one('#docker-tabs', TabbedContent).active
        self.action_refresh()   # fill the newly-shown tab right away

    def on_collapsible_toggled(self, event: Collapsible.Toggled) -> None:
        self._sync_pane_state()
        self.action_refresh()

    def on_collapsible_expanded(self, event: Collapsible.Expanded) -> None:
        self.on_collapsible_toggled(event)

    def on_collapsible_collapsed(self, event: Collapsible.Collapsed) -> None:
        self.on_collapsible_toggled(event)

    # -- helpers + actions -------------------------------------------------

    #: Passive cursor/relationship hints; not worth logging as events.
    _HINT_PREFIXES = ('lease ', 'deployment ', 'endpoint ', 'model ', 'select ')

    def _status(self, message: str, *, sticky_for: float = 0.0) -> None:
        # Status text is transient and easy to miss; keep a copy in the TUI log.
        if not message.startswith(tuple(self._HINT_PREFIXES)):
            self._app_log_lines.append(f'{time.strftime("%H:%M:%S")} status: {message}')
            try:
                self.query_one('#applog', RichLog).write(
                    f'[dim]{time.strftime("%H:%M:%S")} status:[/dim] {message}')
            except Exception:  # noqa: BLE001 - before mount
                pass
        # A sticky message (an error) owns the bar until it expires: the refresh
        # loop and passive hints would otherwise wipe it within a second, which
        # is how failures came to look like nothing had happened at all.
        if sticky_for <= 0 and time.monotonic() < self._status_sticky_until:
            return
        if sticky_for > 0:
            self._status_sticky_until = max(
                self._status_sticky_until, time.monotonic() + sticky_for
            )
        self.query_one('#status', Static).update(message)

    def _status_hint(self, message: str) -> None:
        """Publish passive cursor/relationship help unless a result is fresh."""
        if time.monotonic() >= self._status_sticky_until:
            self._status(message)

    def _copy(self, text: str) -> bool:
        """Copy to the system clipboard. Prefer OS tools (reliable on a desktop:
        wl-copy / xclip / xsel / pbcopy) since many terminals don't honor the
        OSC 52 escape Textual uses; fall back to OSC 52."""
        import shutil
        import subprocess

        for cmd in (['wl-copy'], ['xclip', '-selection', 'clipboard'],
                    ['xsel', '--clipboard', '--input'], ['pbcopy']):
            if shutil.which(cmd[0]):
                try:
                    subprocess.run(cmd, input=text.encode(), check=True,
                                   timeout=5)
                    return True
                except Exception:  # noqa: BLE001
                    continue
        try:
            self.copy_to_clipboard(text)   # OSC 52 (terminal must allow it)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _selected(self, table_id: str, ids: list[str]) -> str | None:
        row = self.query_one(f'#{table_id}', DataTable).cursor_row
        return ids[row] if 0 <= row < len(ids) else None

    def _target_ids(
        self, table_id: str, ids: list[str], sel: set[str]
    ) -> list[str]:
        """Ids an action should act on: every checked row, else the cursor row.

        Returned in table order. Multi-select (space) wins when anything is
        checked; otherwise we fall back to the single cursor row so the buttons
        behave exactly as before when nothing is checked.
        """
        if sel:
            return [i for i in ids if i in sel]
        one = self._selected(table_id, ids)
        return [one] if one else []

    def _table_sel(self, tid: str | None) -> tuple[list[str], set[str]] | None:
        """(ids, selection-set) for the leases/deployments table, else None."""
        if tid == 'leases':
            return self._lease_ids, self._lease_sel
        if tid == 'deployments':
            return self._deployment_ids, self._dep_sel
        return None

    def _repaint_marks(self, tid: str) -> None:
        """Redraw the marker column of a table from its current selection set."""
        res = self._table_sel(tid)
        if res is None:
            return
        ids, sel = res
        table = self.query_one(f'#{tid}', DataTable)
        for r, gid in enumerate(ids):
            if r < table.row_count:
                mark = SELECT_MARK if gid in sel else ''
                table.update_cell_at(Coordinate(r, 0), mark)

    def _click_select(self, tid: str, row: int, *, shift: bool, ctrl: bool) -> None:
        """Apply a (possibly modified) click on row ``row`` to the selection.

        Desktop semantics: ctrl/cmd toggles one row (discontiguous); shift
        extends a contiguous range from the anchor; a plain click collapses the
        multi-selection back to the single cursor row. Pure over (tid, row,
        modifiers) so it's unit-testable without synthesizing mouse events.
        """
        res = self._table_sel(tid)
        if res is None:
            return
        ids, sel = res
        if not (0 <= row < len(ids)):
            return
        if shift:
            anchor = self._sel_anchor.get(tid, row)
            lo, hi = sorted((anchor, min(row, len(ids) - 1)))
            sel.update(ids[lo:hi + 1])
        elif ctrl:
            gid = ids[row]
            sel.discard(gid) if gid in sel else sel.add(gid)
            self._sel_anchor[tid] = row
        else:  # plain click -> collapse selection to the cursor row
            sel.clear()
            self._sel_anchor[tid] = row
        self._repaint_marks(tid)
        if sel:
            self._status(f'{len(sel)} checked in {tid}')

    def action_toggle_select(self) -> None:
        """Space: toggle the cursor row of the focused leases/deployments table."""
        focused = self.focused
        if not isinstance(focused, DataTable):
            return
        tid = focused.id
        if tid is None:
            return
        res = self._table_sel(tid)
        if res is None:
            return
        ids, sel = res
        row = focused.cursor_row
        if not (0 <= row < len(ids)):
            return
        gid = ids[row]
        sel.discard(gid) if gid in sel else sel.add(gid)
        self._sel_anchor[tid] = row
        self._repaint_marks(tid)
        self._status(f'{len(sel)} checked in {tid} (space/ctrl-click toggles)')

    def _start_acquire(self, name: str) -> None:
        if name in self._acquire_inflight:
            self._refuse(f'{name} is already being acquired')
            return
        self._acquire_inflight.add(name)
        self._status(
            f'acquiring {name}… (the lease should appear immediately; '
            'engine output appears in the logs pane)'
        )
        self._cli(cli.command('acquire', name, '--owner', 'manual', '--no-wait', '--yes'))
        self._do_acquire(name)

    def action_acquire(self) -> None:
        name = self._selected('endpoints', self._endpoint_names)
        if not name:
            self._refuse('select an endpoint in the catalog to acquire')
            return
        self._start_acquire(name)

    def _activate_endpoint_row(self, row: int) -> None:
        """Activate the endpoint under a keyboard/double-click gesture."""
        if not (0 <= row < len(self._endpoint_names)):
            return
        table = self.query_one('#endpoints', DataTable)
        table.move_cursor(row=row)
        self._start_acquire(self._endpoint_names[row])

    def _open_endpoint_row(self, row: int) -> None:
        """Ctrl/Cmd+click target from :class:`_EndpointTable`."""
        if 0 <= row < len(self._endpoint_names):
            self.query_one('#endpoints', DataTable).move_cursor(row=row)
            self._open_endpoint(self._endpoint_names[row])

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        # Endpoint activation is handled by _EndpointTable (Enter and click
        # chain == 2).  DataTable's ordinary single-click RowSelected remains a
        # pure selection gesture and only explains the available activation.
        if event.data_table.id == 'endpoints':
            row = event.cursor_row
            if 0 <= row < len(self._endpoint_names):
                self._status_hint(
                    f'{self._endpoint_names[row]} selected — '
                    'double-click, press Enter, or click Acquire to start'
                )
            return

    def on_data_table_row_highlighted(
        self, event: DataTable.RowHighlighted
    ) -> None:
        # Spell out the many-to-one link in the status bar as you move the
        # cursor: a lease points at one deployment; a deployment is held by many.
        tid = event.data_table.id
        row = event.cursor_row
        if tid == 'leases' and 0 <= row < len(self._last_leases):
            le = self._last_leases[row]
            deps = ', '.join(le.deployment_ids) or '—'
            held = {g.id: g.demand for g in self._last_deployments}
            n = max((held.get(gid, 0) for gid in le.deployment_ids), default=0)
            others = f' (1 of {n} lease(s) on it)' if n > 1 else ''
            self._status_hint(f'lease {le.id} → deployment {deps}{others}')
        elif tid == 'deployments' and 0 <= row < len(self._last_deployments):
            g = self._last_deployments[row]
            owners = [
                le.owner for le in self._last_leases
                if g.id in le.deployment_ids and le.state == LeaseState.ACTIVE
            ]
            who = ', '.join(owners) or '—'
            self._status_hint(
                f'deployment {g.id} ← held by {g.demand} lease(s): {who}'
            )

    def _zone_at(self, screen_x: int, screen_y: int) -> str | None:
        """Which dashboard element is at this screen point (walk up to a known id)."""
        try:
            node, _ = self.screen.get_widget_at(screen_x, screen_y)
        except Exception:  # noqa: BLE001
            return None
        while node is not None:
            nid = getattr(node, 'id', None)
            if nid in ('leases', 'deployments', 'endpoints', 'api-urls'):
                return nid
            node = getattr(node, 'parent', None)
        return None

    def on_click(self, event: events.Click) -> None:
        # A Click on a DataTable cell is stopped by the table, so this only fires
        # for the leases/deployments multi-select shim and the api-urls zone.
        zone = self._zone_at(event.screen_x, event.screen_y)
        ctrl = getattr(event, 'ctrl', False) or getattr(event, 'meta', False)
        shift = getattr(event, 'shift', False)

        # Multi-select on the leases/deployments tables via ctrl/shift-click (the
        # DataTable moved its cursor to the clicked row first, so cursor_row is
        # the click target). A plain click collapses any multi-selection.
        if zone in ('leases', 'deployments'):
            table = self.query_one(f'#{zone}', DataTable)
            self._click_select(zone, table.cursor_row, shift=shift, ctrl=ctrl)
            return

        # Ctrl+click the API URLs -> open Open WebUI. Endpoint ctrl+click is
        # handled by _EndpointTable before DataTable's default click action.
        if ctrl and zone == 'api-urls':
            self.action_open_webui()
            event.stop()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {
            'btn-release': self.action_release,
            'btn-release-all': self.action_release_all,
            'btn-evict': self.action_evict,
            'btn-evict-all': self.action_evict_all,
            'btn-suggest': self.action_suggest,
            'btn-browse-profiles': self.action_browse_profiles,
            'btn-workloads': self.action_workloads,
            'btn-add-model': self.action_add_model,
            'btn-add-endpoint': self.action_add_endpoint,
            'btn-edit-endpoint': self.action_edit_endpoint,
            'btn-remove-endpoint': self.action_remove_endpoint,
            'btn-remove-model': self.action_remove_model,
            'btn-api-send': self.action_api_send,
            'btn-api-test-all': self.action_api_test_all,
            'btn-api-list': self.action_api_list_models,
            'btn-api-copy-curl': self.action_api_copy_curl,
            'btn-open-webui': self.action_open_webui,
            'btn-save-settings': self._on_save_settings,
            'btn-apply-ui-settings': self._on_apply_ui_settings,
            'btn-compose-up': self.action_compose_up,
            'btn-compose-down': self.action_compose_down,
            'btn-cluster-refresh': self.action_cluster_refresh,
            'btn-kube-doctor': self.action_kube_doctor,
            'btn-node-detach': lambda: self.action_node_control('detach'),
            'btn-node-attach': lambda: self.action_node_control('attach'),
        }
        button = event.button.id or 'button'
        handler = handlers.get(button)
        if handler is None:
            return
        self.app_log(f'{button} pressed')
        try:
            handler()
        except Exception as ex:  # noqa: BLE001 - a button must never fail in silence
            self._report_error(f'{button} failed', ex)

    def _on_apply_ui_settings(self) -> None:
        from .paths import load_tui_settings, save_tui_settings

        try:
            ledger = float(self.query_one('#set-ledger-interval', Input).value)
            observe = float(self.query_one('#set-observe-interval', Input).value)
        except ValueError:
            self._refuse('poll intervals must be numbers')
            return
        if ledger <= 0 or observe <= 0:
            self._refuse('poll intervals must be positive')
            return
        self.ledger_interval = ledger
        self.observe_interval = max(observe, ledger)  # observe never beats ledger
        self.app_log('CLI: none; poll intervals are a TUI-only preference')
        self._apply_poll_settings()
        prefs = load_tui_settings()
        prefs['ledger_interval'] = self.ledger_interval
        prefs['observe_interval'] = self.observe_interval
        try:
            path = save_tui_settings(prefs)
            self._status(
                f'poll: refresh {self.ledger_interval:g}s / observe '
                f'{self.observe_interval:g}s → {path}'
            )
        except Exception as ex:  # noqa: BLE001
            self._status(f'save TUI settings failed: {ex}')

    def _on_save_settings(self) -> None:
        from .paths import load_settings, save_settings

        try:
            s = load_settings()
            s['backend'] = str(self.query_one('#set-backend', Select).value)
            data_dir = self.query_one('#set-data-dir', Input).value.strip()
            if data_dir:
                s['data_dir'] = data_dir
            s['ui'] = self.query_one('#set-ui', Select).value == 'on'
            s['reverse_proxy'] = self.query_one('#set-rp', Select).value == 'on'
            s['skip_display_gpus'] = (
                self.query_one('#set-skip', Select).value == 'on'
            )
            path = save_settings(s)
            self._status(f'saved settings → {path}')
            self._cli(*(cli.command('config', 'set', key, str(s[key]).lower()
                                    if isinstance(s[key], bool) else s[key])
                        for key in ('backend', 'data_dir', 'ui', 'reverse_proxy',
                                    'skip_display_gpus') if key in s))
        except Exception as ex:  # noqa: BLE001
            self._status(f'save settings failed: {ex}')

    def action_release(self) -> None:
        ids = self._target_ids('leases', self._lease_ids, self._lease_sel)
        if not ids:
            self._refuse('select a lease row (or check rows with space) to release')
            return
        self._status(f'releasing {len(ids)} lease(s)…')
        self._cli(*(cli.command('release', lease, '--yes') for lease in ids))
        self._do_release(ids)

    def action_release_all(self) -> None:
        self._status('releasing all active leases…')
        self._cli(cli.command('release', '--all', '--yes'))
        self._do_release_all()

    def action_evict(self) -> None:
        ids = self._target_ids(
            'deployments', self._deployment_ids, self._dep_sel
        )
        if not ids:
            self._status(
                'select a deployment row (or check rows with space) to evict'
            )
            return
        self._status(f'evicting {len(ids)} deployment(s)…')
        self._cli(cli.command('evict', *ids, '--yes'))
        self._do_evict(ids)

    def action_evict_all(self) -> None:
        self._status('evicting all idle deployments…')
        self._cli(cli.command('evict', '--all', '--yes'))
        self._do_evict_all()

    def action_cleanup(self) -> None:
        self._status('clearing finished rows: released/expired leases, stopped deployments…')
        self._cli(cli.command('gc', '--forget'))
        self._do_cleanup()

    # -- Kubernetes dashboard ---------------------------------------------

    def _cluster_manager(self):
        if self._kube_manager is None:
            from .backends.kubeai import _default_kubectl_run
            from .kube.manage import KubeManager, default_run
            backend = self.controller.backend
            # Default dashboard reads have a short bounded deadline. Tests and
            # embedding applications retain the backend's injectable runner.
            if backend.run is _default_kubectl_run:
                def run(args, **kw):
                    if args[0] == 'kubectl':
                        args = [args[0], '--request-timeout=5s', *args[1:]]
                    return default_run(args, **kw)
            else:
                run = backend.run
            self._kube_manager = KubeManager(run=run)
        return self._kube_manager

    def _request_cluster_refresh(self, *, force=False):
        if not self._is_kube or self._cluster_inflight or any(w.group == 'kube-doctor' and not w.is_finished for w in self.workers):
            return
        if not force and self._cluster_at is not None and time.monotonic() - self._cluster_at < max(15, self.observe_interval):
            if self._cluster_snapshot is not None:
                self._render_cluster(self._cluster_snapshot)
            return
        self._cluster_inflight = True
        self._collect_cluster()

    @work(thread=True, group='cluster', exit_on_error=False)
    def _collect_cluster(self):
        from .kube.monitor import snapshot
        try:
            report = snapshot(self._cluster_manager(), namespace=self.controller.backend.namespace)
            self.call_from_thread(self._receive_cluster, report)
        finally:
            self._cluster_inflight = False

    def _receive_cluster(self, report):
        self._cluster_snapshot = report
        self._cluster_at = time.monotonic()
        if report['models'] is not None:
            from .kube.monitor import model_states
            self._kube_states = model_states(report, self._kube_states)
            self._kube_model_error = ''
            self._observed = set(self._kube_states)
            self._observed_at = self._cluster_at
        self._render_cluster(report)
        if len(self.screen_stack) == 1:
            self._refresh_now()

    def _render_cluster(self, report):
        from .kube.monitor import model_states, node_rows, pod_rows
        nodes = node_rows(report)
        self._node_names = [r[0] for r in nodes]
        self._diff_fill(self.screen_stack[0].query_one('#cluster-nodes', DataTable),
                        nodes or [('(unavailable)' if report['nodes'] is None else '(no nodes)',) + ('-',) * 8],
                        '_node_rows_cache', id_index=0)
        pods = pod_rows(report)
        self._diff_fill(self.screen_stack[0].query_one('#cluster-pods', DataTable),
                        pods or [('(unavailable)' if report['pods'] is None else '(no pods)',) + ('-',) * 5],
                        '_cluster_pods_cache', id_index=0)
        states = model_states(report)
        def replica_text(value):
            return str(value) if value is not None else '?'
        model_text = 'unknown' if report['models'] is None else ', '.join(
            f"{r['name']}: {replica_text(r['ready_replicas'])}/{replica_text(r['all_replicas'])} ready; {r['stage']}"
            for r in states.values()) or 'none'
        age = max(0, int(time.monotonic() - report['sampled_at']))
        summary = (f'Namespace: {report["namespace"]} · sample {age}s ago · refresh ≥15s, only while visible\n'
                   'GPU requests are scheduled resources across all namespaces, not utilization.\n'
                   f'Managed Models: {model_text}\nAPI: {self.controller.backend.base_url}')
        if report['errors']:
            summary += '\n' + '\n'.join(f'{key}: {value}' for key, value in report['errors'].items())
        if self._instance_warning:
            summary += '\n' + self._instance_warning
        self.screen_stack[0].query_one('#cluster-summary', Static).update(escape_markup(summary))

    def action_cluster_refresh(self):
        self._status('refreshing Kubernetes cluster…')
        self._cli(cli.command('kube', 'status'))
        self._request_cluster_refresh(force=True)

    def action_kube_doctor(self):
        if not self._is_kube:
            return
        if any(w.group == 'kube-doctor' and not w.is_finished for w in self.workers):
            return
        self._cli(cli.command('kube', 'doctor', f'--namespace={self.controller.backend.namespace}'))
        self._do_kube_doctor()

    @work(thread=True, group='kube-doctor', exit_on_error=False)
    def _do_kube_doctor(self):
        from .kube.inspect import inventory, readiness
        backend = self.controller.backend
        report = inventory(self._cluster_manager(), namespace=backend.namespace,
                           base_url=backend.base_url, http=backend.http)
        checks = readiness(report)
        text = '\n'.join(f"[{c['status']}] {c['name']} {c['detail']}"
                         + (f"\n  fix: {c['fix']}" if c['fix'] else '') for c in checks)
        self.call_from_thread(self._show_cluster_doctor, text)
        self.call_from_thread(self.app_log, escape_markup(text))

    def _show_cluster_doctor(self, text):
        self.screen_stack[0].query_one('#cluster-doctor', Static).update(escape_markup(text))

    def action_node_control(self, verb):
        name = self._selected('cluster-nodes', self._node_names)
        if not name:
            self._refuse('select a cluster node first')
            return
        self._prepare_node_action(name, verb)

    @work(thread=True, exclusive=True, group='node-plan', exit_on_error=False)
    def _prepare_node_action(self, name, verb):
        plan = self._cluster_manager().node_lifecycle_plan(name)
        message = (f'{verb.title()} node {name}? Ready: {plan.ready}; '
                   f'schedulable: {plan.schedulable}; control plane: {plan.control_plane}.\n'
                   f'Workload pods: {", ".join(plan.workload_pods) or "none"}.\n')
        if verb == 'detach':
            message += 'Drain evicts workloads and deletes emptyDir data; DaemonSets/static pods remain. '
        else:
            message += 'Stop Compose GPU workloads on that host before restoring scheduling. '
        message += 'The cluster agent remains running. State is rechecked before applying.'
        self.call_from_thread(self._confirm_node_action, name, verb, message)

    def _confirm_node_action(self, name, verb, message):
        self.push_screen(_ConfirmScreen(message, confirm_label=verb.title()),
                         lambda confirmed: self._start_node_action(name, verb) if confirmed else None)

    def _start_node_action(self, name, verb):
        if any(w.group == 'mutate' and not w.is_finished for w in self.workers):
            self._refuse('another runtime action is still running; retry node control when it finishes')
            return
        self._do_node_action(name, verb)

    @work(thread=True, exclusive=True, group='mutate', exit_on_error=False)
    def _do_node_action(self, name, verb):
        self.call_from_thread(self._cli, cli.command('kube', 'node', verb, name, '--yes'))
        manager = self._cluster_manager()
        if verb == 'detach':
            manager.detach_node_for_compose(name)
        else:
            manager.attach_node_from_compose(name)
        self._after_mutation(f'node {name}: {verb} done')

    # -- docker compose control -------------------------------------------

    def _compose_target(self):
        """The backend's rendered file, when a render exists; else ``None``."""
        rendered = getattr(self.controller.backend, 'rendered_file', None)
        return rendered if rendered is not None and Path(rendered).exists() else None

    def action_compose_up(self) -> None:
        if not self._is_kube and self._compose_target() is None:
            self._refuse('nothing rendered yet — acquire a model first')
            return
        self._status('apply… (output in the Logs tab)')
        self._cli(cli.command('apply', '--yes'))
        self._do_apply()

    @work(thread=True, exclusive=True, group='mutate')
    def _do_apply(self) -> None:
        # Through the controller: serialised with every other publisher, and
        # applied selectively behind the GPU barrier (never a raw
        # `up --remove-orphans`).
        try:
            rec = self.controller.apply_now()
            msg = ('apply done' if not rec.publication_pending
                   else 'apply did not fully take effect; still pending')
        except Exception as ex:  # noqa: BLE001
            msg = f'apply failed: {_why(ex)}'
        self._after_mutation(msg)

    def action_compose_down(self) -> None:
        if any(w.group == 'mutate' and not w.is_finished for w in self.workers):
            self._refuse('another runtime action is still running; retry Down when it finishes')
            return
        if not self._is_kube and self._compose_target() is None:
            self._refuse('nothing rendered yet — nothing to bring down')
            return
        self._status('down (bypasses leases; releases nothing)…')
        self._cli(cli.command('stack', 'down'))
        if self._is_kube:
            self.push_screen(_ConfirmScreen(
                f'Delete all managed KubeAI Models in {self.controller.backend.namespace} '
                'and stop the gateway? Leases remain; Apply brings them back.', confirm_label='Down'),
                lambda confirmed: self._confirmed_down() if confirmed else None)
        else:
            self._do_down()

    def _confirmed_down(self):
        if any(w.group == 'mutate' and not w.is_finished for w in self.workers):
            self._refuse('another runtime action is still running; retry Down when it finishes')
            return
        self._do_down()

    @work(thread=True, exclusive=True, group='mutate')
    def _do_down(self) -> None:
        try:
            with self.controller.publication_lock():
                self.controller.backend.down()
            msg = 'down done'
        except Exception as ex:  # noqa: BLE001
            msg = f'down failed: {_why(ex)}'
        self._after_mutation(msg)

    # -- open in browser ---------------------------------------------------

    def _ui_url(self, endpoint: str) -> str | None:
        base = self._openwebui_url()
        return f'{base}/?models={endpoint}' if base else None

    def _openwebui_url(self) -> str | None:
        from .leasing.gateway import front_door_urls
        return front_door_urls(self.controller.backend)[1]

    def _served_endpoints(self) -> set[str]:
        try:
            leases, _ = self.controller.ledger.status(virtual_expiry=True)
        except Exception:  # noqa: BLE001
            return set()
        served: set[str] = set()
        for le in leases:
            if le.state == LeaseState.ACTIVE:
                served.update(le.endpoints)
        return served

    def action_open(self) -> None:
        name = self._selected('endpoints', self._endpoint_names)
        if not name:
            self._refuse('select an endpoint to open in the browser')
            return
        self._open_endpoint(name)

    def _open_endpoint(self, name: str) -> None:
        if self._protocol_for(name) == 'speech':
            self._refuse(f'{name} serves speech, not Open WebUI chat; use `infer-stack test {name}`')
            return
        url = self._ui_url(name)
        if not url:
            self._refuse('no Open WebUI URL (compose backend only)')
            return
        served = name in self._served_endpoints()
        opened = False
        try:
            import webbrowser
            opened = webbrowser.open(url)
        except Exception:  # noqa: BLE001
            opened = False
        note = '' if served else '  (not served yet — start it first)'
        tail = '' if opened else '  [copy this URL into your browser]'
        self._status(f'open {url}{note}{tail}')

    # -- catalog editing (suggest + wizards) -------------------------------

    def _editable_catalog_path(self) -> Path:
        """Return the catalog path or fail if this TUI cannot edit it."""
        path = self.catalog_path
        if path is None:
            raise RuntimeError(
                'no catalog path — launch the TUI with a catalog to edit'
            )
        return path

    def action_add_model(self) -> None:
        if not self.catalog_path:
            self._refuse('no catalog path — launch the TUI with a catalog to edit')
            return
        self.push_screen(_AddModelScreen(), self._on_add_model)

    def _on_add_model(self, result: dict | None) -> None:
        if not result:
            return
        try:
            self._write_catalog('models', result['name'], {
                'source': result['source'],
            })
            self._status(f'added model {result["name"]}')
            self._cli(cli.command('catalog', 'model', 'add', result['name'],
                                  '--source', result['source']))
        except Exception as ex:  # noqa: BLE001
            self._refuse(f'add model failed: {ex}', level='error')
            return
        self._reload_catalog()

    def action_add_endpoint(self) -> None:
        if not self.catalog_path:
            self._refuse('no catalog path — launch the TUI with a catalog to edit')
            return
        self._status('inspecting GPUs for endpoint editor…')
        self._prepare_endpoint_editor(None, {})

    def action_edit_endpoint(self) -> None:
        name = self._selected('endpoints', self._endpoint_names)
        if not name:
            self._refuse('select an endpoint to edit')
            return
        if not self.catalog_path:
            self._refuse('no catalog path — launch the TUI with a catalog to edit')
            return
        from .leasing.catalog_edit import load_catalog_source
        entry = load_catalog_source(self.catalog_path)['endpoints'].get(name, {})
        if 'external' in (entry or {}):
            # The editor describes a runtime infer-stack runs; saving would
            # turn the external endpoint into one.
            self._refuse(f'{name} is external — edit it with `infer-stack catalog '
                         'endpoint add --force --external-...` or `catalog edit`')
            return
        self._status(f'inspecting GPUs for {name} editor…')
        self._prepare_endpoint_editor(name, entry)

    @work(thread=True, exclusive=True, group='catalog-editor')
    def _prepare_endpoint_editor(self, name: str | None, entry: dict) -> None:
        try:
            from .hardware import detect_inventory
            inventory = {'gpus': []} if self._is_kube else detect_inventory()
        except Exception:  # noqa: BLE001 - editor remains usable with numeric pins
            inventory = {'gpu_count': 0, 'gpus': []}
        try:
            self.call_from_thread(
                self._show_endpoint_editor, name, entry, inventory
            )
        except Exception as ex:  # noqa: BLE001 - never leave Edit looking dead
            self.call_from_thread(
                self._report_error, f'endpoint editor for {name or "new endpoint"}', ex)

    def _endpoint_edit_block_reason(self, name: str) -> str | None:
        # Use the same protection rule as the CLI, including leases on
        # another alias sharing this endpoint's deployment.
        if self.controller.ledger.active_endpoint_leases(name):
            return (f'{name} is actively served — release it before editing. '
                    'Reopen Edit after release.')
        return None

    def _show_endpoint_editor(
        self, name: str | None, entry: dict, inventory: dict[str, Any]
    ) -> None:
        read_only_reason = (self._endpoint_edit_block_reason(name)
                            if name is not None else None)
        if read_only_reason:
            self._status(read_only_reason, sticky_for=15.0)
        self.push_screen(
            _AddEndpointScreen(
                sorted(self.catalog.models),
                name=name,
                entry=entry,
                inventory=inventory,
                kubeai=self._is_kube,
                read_only_reason=read_only_reason,
            ),
            self._on_add_endpoint,
        )

    @staticmethod
    def _endpoint_entry(result: dict) -> dict:
        """Build a catalog endpoint entry from the endpoint editor result.

        Editing is patch-like rather than reconstructive: fields the wizard does
        not expose (for example ``mounts``, ``protocol`` or ``sharing``)
        survive, so opening Edit merely to change the GPU can never turn a
        custom-launcher endpoint back into stock vLLM.
        """
        import shlex

        from .leasing.launch import OPENAI_SERVER_ENGINES, translate_legacy
        from .leasing import breeze

        base = dict(result.get('base_entry') or {})
        if base.get('runtime'):
            base['runtime'] = translate_legacy(dict(base['runtime']))
        old_engine = base.get('engine')
        engine = result['engine']
        entry: dict[str, Any] = dict(base)
        entry['engine'] = engine
        entry['model'] = result['model']

        runtime: dict[str, Any] = (
            dict(base.get('runtime') or {}) if old_engine == engine else {}
        )
        if engine == breeze.ENGINE:
            entry['protocol'] = breeze.PROTOCOL
            entry.pop('host', None)
            # Never fall through to the Ollama KEY=VALUE parser. The speech
            # form owns typed runtime fields, including the imported paths.
            if 'breeze_runtime' in result:
                runtime = dict(result['breeze_runtime'])
            placement = dict(result.get('placement', base.get('placement') or {}))
            if placement:
                entry['placement'] = placement
            else:
                entry.pop('placement', None)
        elif engine in OPENAI_SERVER_ENGINES:
            entry.pop('host', None)
            keymap = {
                'tensor_parallel': 'tensor_parallel_size',
                'data_parallel': 'data_parallel_size',
                'max_model_len': 'max_model_len',
                'max_num_seqs': 'max_num_seqs',
            }
            # These are the runtime fields owned by the form. A blank field is
            # an explicit return to the engine default; unexposed fields stay.
            # image / command / env are the form's only when it sent them.
            launch_owned = [k for k in ('image', 'command', 'env') if k in result]
            for ck in [*keymap.values(), 'gpu_memory_utilization',
                       'enable_prefix_caching', 'extra_args', *launch_owned]:
                runtime.pop(ck, None)
            for rk, ck in keymap.items():
                if result.get(rk) is not None:
                    runtime[ck] = result[rk]
            if 'resource_profile' in result:
                runtime.pop('resource_profile', None)
                if result['resource_profile']:
                    runtime['resource_profile'] = result['resource_profile']
            if result.get('gpu_mem') is not None:
                runtime['gpu_memory_utilization'] = result['gpu_mem']
            if result.get('prefix_caching') in ('on', 'off'):
                runtime['enable_prefix_caching'] = (
                    result['prefix_caching'] == 'on'
                )
            if result.get('extra_args'):
                runtime['extra_args'] = shlex.split(result['extra_args'])
            if result.get('image'):
                runtime['image'] = result['image']
            if result.get('command'):
                runtime['command'] = shlex.split(result['command'])
            if result.get('env'):
                runtime['env'] = dict(result['env'])
            placement = dict(result.get('placement') or {})
            if placement:
                entry['placement'] = placement
            else:
                entry.pop('placement', None)
        else:  # ollama
            if result.get('host'):
                entry['host'] = result['host']
            else:
                entry.pop('host', None)
            runtime = _parse_kv_str(result.get('ollama_runtime', ''))
            entry.pop('placement', None)

        if runtime:
            entry['runtime'] = runtime
        else:
            entry.pop('runtime', None)
        if engine == breeze.ENGINE:
            entry['reclaim'] = {'policy': 'stop'}
        elif result.get('reclaim'):
            entry['reclaim'] = {'policy': result['reclaim']}
        else:
            entry.pop('reclaim', None)
        return entry

    def _on_add_endpoint(self, result: dict | None) -> None:
        if not result:
            return
        self._status('saving endpoint…')
        self._save_endpoint(result)

    @work(thread=True, exclusive=True, group='mutate')
    def _save_endpoint(self, result: dict) -> None:
        try:
            from .leasing.catalog_edit import (
                load_catalog_source,
                next_indexed_name,
                slug_alias,
                write_catalog_source,
            )
            catalog_path = self._editable_catalog_path()
            new_entry = self._endpoint_entry(result)
            ledger = self.controller.ledger
            stale: list[str] = []
            # The editor may have opened before another process acquired the
            # endpoint. Check again under the same authority transaction as
            # the CLI; no UI callbacks or eviction while the lock is held.
            with ledger.store.transaction():
                data = load_catalog_source(catalog_path)
                name = result['name']
                if not name:
                    name = next_indexed_name(
                        data['endpoints'], slug_alias(result['model'])
                    )
                old_entry = data['endpoints'].get(name)
                blocked = self._endpoint_edit_block_reason(name)
                if not blocked:
                    old_pin = (
                        (old_entry or {}).get('placement') or {}
                    ).get('gpu_indices')
                    new_pin = (new_entry.get('placement') or {}).get('gpu_indices')
                    if old_entry is not None and old_pin != new_pin:
                        _, deployments = ledger.status(virtual_expiry=True)
                        stale = [
                            g.id for g in deployments
                            if g.state == DeploymentState.IDLE and name in g.served
                        ]
                    data['endpoints'][name] = new_entry
                    write_catalog_source(catalog_path, data)  # validates before publication
            if blocked:
                self.call_from_thread(self._refuse, blocked)
                return
            self.call_from_thread(self._cli, cli.endpoint_add(
                name, new_entry, force=old_entry is not None))

            evicted = 0
            if stale:
                evicted = len(
                    self.controller.evict(stale).evicted_deployment_ids
                )
                self.call_from_thread(self._cli, cli.command('evict', *stale, '--yes'))
            self.call_from_thread(self._reload_catalog)
            tail = (
                f'; evicted {evicted} stale idle deployment(s)'
                if evicted else ''
            )
            self._after_mutation(
                f'saved endpoint {name} -> {result["model"]}{tail}'
            )
        except Exception as ex:  # noqa: BLE001
            self._after_mutation(f'save endpoint failed: {ex}')

    def action_remove_endpoint(self) -> None:
        name = self._selected('endpoints', self._endpoint_names)
        if not name or not self.catalog_path:
            self._refuse('select an endpoint to remove')
            return
        if name in self._served_endpoints():
            self._refuse(f'{name} is actively served — release it before removing')
            return
        self.push_screen(
            _ConfirmScreen(f"Remove endpoint '{name}' from the catalog?"),
            lambda ok: self._do_remove('endpoints', name) if ok else None,
        )

    def action_remove_model(self) -> None:
        name = self._selected('models', self._model_names)
        if not name or not self.catalog_path:
            self._refuse('select a model to remove')
            return
        self.push_screen(
            _ConfirmScreen(f"Remove model '{name}'? (endpoints using it will "
                           'block the write)'),
            lambda ok: self._do_remove('models', name) if ok else None,
        )

    def _do_remove(self, section: str, name: str) -> None:
        try:
            from .leasing.catalog_edit import load_catalog_source, write_catalog_source
            catalog_path = self._editable_catalog_path()
            data = load_catalog_source(catalog_path)
            data[section].pop(name, None)
            write_catalog_source(catalog_path, data)  # validates cross-refs
            self._status(f'removed {section[:-1]} {name}')
            self._cli(cli.command('catalog', section[:-1], 'rm', name))
        except Exception as ex:  # noqa: BLE001
            self._refuse(f'remove failed: {ex}', level='error')
            return
        self._reload_catalog()

    def _write_catalog(self, section: str, name: str, entry: dict) -> None:
        from .leasing.catalog_edit import load_catalog_source, write_catalog_source
        catalog_path = self._editable_catalog_path()
        data = load_catalog_source(catalog_path)
        data[section][name] = entry
        write_catalog_source(catalog_path, data)  # validates; raises on a bad write

    def action_workloads(self) -> None:
        from .leasing import ComposeBackend
        if not isinstance(self.controller.backend, ComposeBackend):
            self._refuse('standing workload switches require the local Compose backend')
            return
        self._reload_catalog_if_changed()
        self.push_screen(_WorkloadScreen(self.catalog), self._on_workload_target)

    def _on_workload_target(self, name: str | None) -> None:
        if name is not None:
            self._status(f'planning workload {name or "(clear)"}…')
            self._prepare_workload(name)

    def _workload_requests(self, name: str):
        from .leasing import Catalog, breeze
        catalog = Catalog.load(self.catalog_path) if self.catalog_path else self.catalog
        requests = catalog.resolve_requests([name]) if name else []
        if name and not requests:
            raise ValueError(f'{name} has no managed endpoints; use Clear to release the slot')
        for request in requests:
            if request.engine == breeze.ENGINE:
                breeze.check_assets(request)
        return requests

    @work(thread=True, exclusive=True, group='mutate')
    def _prepare_workload(self, name: str) -> None:
        from .leasing.workload import owner_for, snapshot, preflight_workload, switch_lock
        try:
            owner = owner_for('default')
            with switch_lock(self.controller):
                requests = self._workload_requests(name)
                plan = snapshot(self.controller, owner, requests)
                preflight_workload(self.controller, owner, requests, plan)
            self.call_from_thread(self._confirm_workload, name, requests, plan)
        except Exception as ex:
            self.call_from_thread(self._refuse, f'workload preview failed: {_why(ex)}')

    def _confirm_workload(self, name, requests, plan) -> None:
        released = ', '.join(f'{ep} ({", ".join(ids)})' for ep, ids in plan.release.items())
        message = (f'Switch default workload to {name or "(empty)"}?\n'
                   f'Keep: {", ".join(plan.keep) or "none"}\n'
                   f'Release: {released or "none"}\n'
                   f'Acquire: {", ".join(plan.acquire) or "none"}\n'
                   'Independent leases stay protected. A failed switch may be partial.')
        self.push_screen(_ConfirmScreen(escape_markup(message), confirm_label='Switch'),
                         lambda ok: self._apply_workload(name, requests, plan) if ok else None)

    @work(thread=True, exclusive=True, group='mutate')
    def _apply_workload(self, name, requests, plan) -> None:
        from .leasing.workload import owner_for, snapshot, preflight_workload, switch_lock, switch_workload
        try:
            owner = owner_for('default')
            with switch_lock(self.controller):
                current = self._workload_requests(name)
                if current != requests or snapshot(self.controller, owner, current) != plan:
                    raise ValueError('catalog or workload changed after preview; preview again')
                preflight_workload(self.controller, owner, current, plan)
                result = switch_workload(self.controller, owner, current, plan)
            cmd = ('switch', name) if name else ('clear',)
            self.call_from_thread(self._cli, cli.command('workload', *cmd, '--yes'))
            self._after_mutation('workload default: ' + (', '.join(result.keep) or '(empty)'))
        except Exception as ex:
            self._after_mutation(f'workload switch failed: {_why(ex)}; inspect leases and retry')

    def action_browse_profiles(self) -> None:
        if not self.catalog_path:
            self._refuse('no catalog path — launch the TUI with a catalog to edit')
            return
        self._status('inspecting GPUs and loading known profiles…')
        self._prepare_profile_browser()

    @work(thread=True, exclusive=True, group='catalog-editor')
    def _prepare_profile_browser(self) -> None:
        from .leasing.discovery import profile_choices
        from .leasing.catalog_edit import load_catalog_source

        try:
            try:
                inventory, reserve_display = self._discovery_inventory()
            except Exception as ex:
                # The registry is still useful without a working GPU probe.
                self.call_from_thread(self._status, f'GPU discovery unavailable: {ex}; showing all recipes')
                inventory, reserve_display = {'gpus': []}, False
            choices = profile_choices(inventory, kubeai=self._is_kube,
                                      reserve_display_gpu=reserve_display)
            existing = load_catalog_source(self._editable_catalog_path())
            self.call_from_thread(self._show_profile_browser, choices, existing)
        except (Exception, SystemExit) as ex:
            self.call_from_thread(self._refuse, f'could not browse profiles: {ex}', level='error')

    def _show_profile_browser(self, choices: list[dict], existing: dict) -> None:
        self.push_screen(_ProfileBrowser(choices, existing), self._on_profile_choice)

    def _on_profile_choice(self, result) -> None:
        if result is not None:
            row, action = result
            self._import_profile(row, action)

    @work(thread=True, exclusive=True, group='catalog-editor')
    def _import_profile(self, row: dict, action: str) -> None:
        from .leasing.catalog_edit import (
            load_catalog_source, merge_catalog_fragment, write_catalog_source,
        )

        name = row['name']
        try:
            path = self._editable_catalog_path()
            # Re-read: do not overwrite edits made while the browser was open.
            data, added = merge_catalog_fragment(load_catalog_source(path), row['fragment'])
            if added:
                write_catalog_source(path, data)
            self.call_from_thread(self._profile_imported, name, action, bool(added))
        except (Exception, SystemExit) as ex:
            self.call_from_thread(self._refuse, f'import {name} failed: {ex}', level='error')

    def _profile_imported(self, name: str, action: str, added: bool) -> None:
        self._reload_catalog()
        if name not in self._endpoint_names:
            self._refuse(f'{name} was not found after catalog reload', level='error')
            return
        table = self.query_one('#endpoints', DataTable)
        table.move_cursor(row=self._endpoint_names.index(name))
        self._cli(cli.command('catalog', 'import', name))
        self._status(f'{"imported" if added else "already imported"} {name}')
        if action == 'edit':
            self.action_edit_endpoint()
        elif action == 'acquire':
            # Use the ordinary acquisition path; Compose prepares bundled
            # images before starting a missing service. No separate Docker UI.
            self._start_acquire(name)

    def _discovery_inventory(self) -> tuple[dict, bool | str]:
        """Honor the active backend and its placement restrictions."""
        from .hardware import detect_inventory, host_memory_snapshot
        from .cli.commands_leasing import _resolve_skip_display
        from .cli.context import _filter_inventory_to_allowed
        from types import SimpleNamespace

        backend = self.controller.backend
        if self._is_kube:
            inventory, _ = backend.suggestion_inventory()
            return inventory, False
        inventory = getattr(backend, 'inventory', None)
        if inventory is None:
            inventory = detect_inventory()
        # GPU inventory is cached by Compose; available RAM is not a static
        # hardware property. Refresh only real local inventories, not simulated
        # inventories or cluster nodes.
        if 'host_memory' in inventory:
            inventory = {**inventory, 'host_memory': host_memory_snapshot()}
        inventory = _filter_inventory_to_allowed(inventory, getattr(backend, 'allowed_gpus', None))
        skip = _resolve_skip_display(SimpleNamespace(
            skip_display_gpus=getattr(backend, 'skip_display', None)))
        return inventory, 'auto' if skip else False

    def action_suggest(self) -> None:
        if not self.catalog_path:
            self._refuse('no catalog path — launch the TUI with a catalog to edit')
            return
        self._status('inspecting GPUs and suggesting a catalog…')
        self._cli(cli.command('catalog', 'suggest'),
                  cli.command('catalog', 'suggest', '--apply'))
        self._do_suggest()

    @work(thread=True, exclusive=True, group='mutate')
    def _do_suggest(self) -> None:
        try:
            from .leasing.discovery import discovery_catalog
            from .leasing.suggest import migrate_known_suggestion_aliases

            inventory, reserve_display = self._discovery_inventory()
            frag = discovery_catalog(inventory, all_models=False, kubeai=self._is_kube,
                                     reserve_display_gpu=reserve_display)
            if not frag.get('models'):
                self._after_mutation(
                    'no pooled model fits the detected GPUs — add one with m/n'
                )
                return
            from .leasing.catalog_edit import load_catalog_source, write_catalog_source
            catalog_path = self._editable_catalog_path()
            data = load_catalog_source(catalog_path)
            migrated = migrate_known_suggestion_aliases(data)
            added = 0
            for sec in ('models', 'endpoints'):
                for nm, val in frag.get(sec, {}).items():
                    if nm not in data[sec]:
                        data[sec][nm] = val
                        added += 1
            write_catalog_source(catalog_path, data)
            self.call_from_thread(self._reload_catalog)
            rename = f'; renamed {len(migrated)} prior suggestion(s)' if migrated else ''
            self._after_mutation(
                f'suggested catalog merged ({added} new entries{rename})'
            )
        except Exception as ex:  # noqa: BLE001
            self._after_mutation(f'suggest failed: {ex}')

    # -- API tester --------------------------------------------------------

    def _litellm(self) -> tuple[str | None, str | None]:
        """``(OpenAI base URL ending in /v1, master key)``: what `env` prints."""
        from .leasing.gateway import front_door_urls

        backend = self.controller.backend
        base, _ = front_door_urls(backend)
        if not base:
            return None, None
        key = None
        front = backend.front_door()
        try:
            key = front.master_key() if front is not None and front.litellm else None
        except Exception:  # noqa: BLE001
            key = None
        return base, key

    def _http_client(self) -> Any:
        if self._http is not None:
            return self._http
        import requests
        return requests

    def _protocol_for(self, model: str) -> str:
        """OpenAI surface an endpoint is served on: chat, completions or speech.

        A completions-only model never answers a chat probe, so the API tab must
        hit the surface it is actually served on. Prefer the live deployment's
        payload (what is really running); fall back to the catalog spec so the
        curl preview is correct before anything is deployed; default to 'chat'.
        """
        proto = self._ready_protocols.get(model)
        if not proto:
            ep = self.catalog.endpoints.get(model)
            proto = getattr(ep, 'protocol', None)
        return proto or 'chat'

    @staticmethod
    def _completion_text(data: dict) -> str:
        """Pull the generated text from either a chat or a completions response
        (chat nests it under ``message.content``; completions uses ``text``)."""
        choice = (data.get('choices') or [{}])[0]
        message = choice.get('message')
        if isinstance(message, dict) and message.get('content') is not None:
            return message['content']
        return choice.get('text', '')

    @staticmethod
    def _raise_for_body(resp) -> None:
        """``raise_for_status`` that folds the response *body* into the error.

        A bare ``400 Client Error`` hides the gateway's actual detail — e.g. the
        ``Invalid model name`` a route-stripped LiteLLM returns — which is what
        made the shared-gateway route incident hard to diagnose from the TUI. On
        failure, append the response body (truncated) to the raised error.
        Tolerant of fake/minimal responses that lack ``.text`` (re-raise as-is).
        """
        try:
            resp.raise_for_status()
        except Exception as ex:  # noqa: BLE001 - re-raised with more context
            body = ''
            try:
                body = (resp.text or '').strip()
            except Exception:  # noqa: BLE001 - body is best-effort context
                body = ''
            if body:
                raise RuntimeError(f'{ex} — {body[:500]}') from ex
            raise

    def _api_chat(self, model: str, prompt: str) -> str:
        if self._protocol_for(model) == 'speech':
            raise ValueError(f'{model} serves speech; use infer-stack test {model}')
        base, key = self._litellm()
        if not base:
            raise RuntimeError('no LiteLLM gateway (needs the compose backend)')
        headers = {'Authorization': f'Bearer {key}'} if key else {}
        if self._protocol_for(model) == 'completions':
            url = f'{base}/completions'
            body = {'model': model, 'prompt': prompt,
                    'max_tokens': 128, 'temperature': 0}
        else:
            url = f'{base}/chat/completions'
            body = {'model': model,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': 128, 'temperature': 0}
        resp = self._http_client().post(
            url, json=body, headers=headers, timeout=120)
        self._raise_for_body(resp)
        data = resp.json()
        if self._is_kube and not data.get('choices'):
            raise RuntimeError('generation response has no choices')
        return self._completion_text(data)

    def _curl_for(self, model: str, prompt: str, *, reveal_key: bool = False) -> str:
        """The equivalent ``curl`` for a chat- or text-completion, matching the
        endpoint's served protocol, against the gateway.

        The key is read at run time (``infer-stack env LITELLM_MASTER_KEY``)
        rather than shown: the pane is on screen, and screens get shared.
        ``reveal_key`` puts the literal key in, for the clipboard.
        """
        import json as _json

        if self._protocol_for(model) == 'speech':
            return f'# speech endpoint: {cli.command("test", model)}'
        base, key = self._litellm()
        if not base:
            return '# acquire a model first — no LiteLLM gateway yet'
        if key and reveal_key:
            auth = f" -H 'Authorization: Bearer {key}'"
        elif key:
            auth = ' -H "Authorization: Bearer $(infer-stack env LITELLM_MASTER_KEY)"'
        else:
            auth = ''
        if self._protocol_for(model) == 'completions':
            path = '/completions'
            body = _json.dumps({
                'model': model or '<model>',
                'prompt': prompt or 'hello',
            })
        else:
            path = '/chat/completions'
            body = _json.dumps({
                'model': model or '<model>',
                'messages': [{'role': 'user', 'content': prompt or 'hello'}],
            })
        return (f"curl -s {base}{path}{auth} "
                f"-H 'Content-Type: application/json' -d '{body}'")

    def _update_api_urls(self) -> None:
        # Plain text (no Textual [link] markup — it rejects the ':' in URLs);
        # ctrl+click this line opens Open WebUI, or use the Open WebUI button.
        base, _ = self._litellm()
        ui = self._openwebui_url()
        parts = []
        if base:
            parts.append(f'gateway: {base}')
        if ui:
            parts.append(f'open webui: {ui}')
        text = '   ·   '.join(parts) or '(acquire a model to get a gateway URL)'
        try:
            self.query_one('#api-urls', Static).update(text)
        except Exception:  # noqa: BLE001
            pass

    def _update_api_curl(self) -> None:
        model = self._selected_api_model() or '<model>'
        try:
            prompt = self.query_one('#api-prompt', Input).value.strip() or 'hello'
            self.query_one('#api-curl', Static).update(
                self._curl_for(model, prompt))
        except Exception:  # noqa: BLE001
            pass

    def _api_log(self, line: str) -> None:
        self._api_lines.append(line)
        self.query_one('#api-out', RichLog).write(line)

    def _selected_api_model(self) -> str | None:
        try:
            value = self.query_one('#api-model', Select).value
        except NoMatches:
            return None     # the API tab is built right after the first frame
        return None if _select_is_blank(value) else str(value)

    def action_api_send(self) -> None:
        model = self._selected_api_model()
        if not model:
            self._refuse('no replica-ready endpoints to query (acquire and wait for a ready replica)' if self._is_kube
                         else 'no ready models to query (acquire one first)')
            return
        prompt = (self.query_one('#api-prompt', Input).value.strip()
                  or 'Say hello in one short sentence.')
        self._api_log(f'> [{model}] {prompt}')
        self._cli(cli.command('test', model, '--prompt', prompt))
        self._do_api_send(model, prompt)

    def action_api_test_all(self) -> None:
        models = list(self._ready_endpoints)
        if not models:
            self._refuse('no replica-ready endpoints to test (acquire and wait for a ready replica)' if self._is_kube
                         else 'no ready models to test (acquire one first)')
            return
        self._api_log(f'— testing {len(models)} ' + ('replica-ready endpoint(s)' if self._is_kube else 'ready model(s)') + ' —')
        self._cli(*(cli.command('test', model) for model in models))
        self._do_api_test_all(models)

    def action_api_list_models(self) -> None:
        self._api_log('> GET /v1/models  (what the gateway routes)')
        self._cli(cli.MODELS_CURL)
        self._do_api_list()

    def action_api_copy_curl(self) -> None:
        # The clipboard gets the literal key (works in any shell); the pane
        # shows only how to read it.
        model = self._selected_api_model() or '<model>'
        prompt = self.query_one('#api-prompt', Input).value.strip() or 'hello'
        ok = self._copy(self._curl_for(model, prompt, reveal_key=True))
        self._status('copied curl to clipboard' if ok else
                     'copy failed — install wl-copy/xclip, or enable OSC 52')

    def action_open_webui(self) -> None:
        url = self._openwebui_url()
        if not url:
            self._refuse('no Open WebUI URL (compose backend only)')
            return
        opened = False
        try:
            import webbrowser
            opened = webbrowser.open(url)
        except Exception:  # noqa: BLE001
            opened = False
        self._status(
            f'open {url}' + ('' if opened else '  [copy into your browser]'))

    @work(thread=True, group='api')
    def _do_api_send(self, model: str, prompt: str) -> None:
        token = self._kube_tokens.get(model)
        try:
            out = self._api_chat(model, prompt)
            self.call_from_thread(self._api_log, f'  [{model}] {out}')
            self.call_from_thread(self._record_kube_generation, model, token, True)
        except Exception as ex:  # noqa: BLE001
            self.call_from_thread(self._api_log, f'  [{model}] ERROR: {ex}')
            self.call_from_thread(self._record_kube_generation, model, token, False)

    @work(thread=True, group='api')
    def _do_api_list(self) -> None:
        base, key = self._litellm()
        if not base:
            self.call_from_thread(self._api_log, '  ERROR: no LiteLLM gateway')
            return
        try:
            headers = {'Authorization': f'Bearer {key}'} if key else {}
            resp = self._http_client().get(
                f'{base}/models', headers=headers, timeout=30)
            self._raise_for_body(resp)
            ids = [m.get('id') for m in (resp.json().get('data') or [])]
            self.call_from_thread(
                self._api_log, f'  routes: {", ".join(ids) or "(none)"}')
        except Exception as ex:  # noqa: BLE001
            self.call_from_thread(self._api_log, f'  ERROR: {ex}')

    @work(thread=True, group='api')
    def _do_api_test_all(self, models: list[str]) -> None:
        import time

        for model in models:
            token = self._kube_tokens.get(model)
            start = time.perf_counter()
            try:
                self._api_chat(model, 'Reply with the single word: ok')
                dt = time.perf_counter() - start
                self.call_from_thread(self._api_log, f'  ✓ {model}  ({dt:.1f}s)')
                self.call_from_thread(self._record_kube_generation, model, token, True)
            except Exception as ex:  # noqa: BLE001
                self.call_from_thread(self._api_log, f'  ✗ {model}  {ex}')
                self.call_from_thread(self._record_kube_generation, model, token, False)
        self.call_from_thread(self._api_log, '— done —')

    # Mutations converge the backend (docker up/down, possibly slow) off the UI
    # thread; results + a refresh are marshalled back on.

    @work(thread=True, exclusive=True, group='mutate')
    def _do_acquire(self, name: str) -> None:
        try:
            requests = self.catalog.resolve_requests([name])
            outcome = self.controller.acquire(
                'manual', requests, ttl_seconds=None, wait=False, apply=True
            )
            msg = (
                f'acquired {name} — lease {outcome.lease.id}; '
                'engine may still be loading'
            )
        except Exception as ex:  # noqa: BLE001
            msg = f'acquire {name} failed: {_why(ex)}'
        self.call_from_thread(self._finish_acquire, name, msg)

    def _finish_acquire(self, name: str, message: str) -> None:
        """Clear the click guard and publish an acquire's actual outcome."""
        self._acquire_inflight.discard(name)
        self._refresh_ledger_snapshot()
        self._status(message, sticky_for=2.0)
        self.action_refresh()

    @work(thread=True, exclusive=True, group='mutate')
    def _do_release(self, ids: list[str]) -> None:
        try:
            # One publication for the whole selection.
            self.controller.release_leases(ids)
            self._lease_sel.clear()
            msg = f'released {len(ids)} lease(s)'
        except Exception as ex:  # noqa: BLE001
            msg = f'release failed: {_why(ex)}'
        self._after_mutation(msg)

    @work(thread=True, exclusive=True, group='mutate')
    def _do_release_all(self) -> None:
        try:
            out = self.controller.release_leases(None)
            msg = f'released {len(out.released_lease_ids)} lease(s)'
        except Exception as ex:  # noqa: BLE001
            msg = f'release --all failed: {_why(ex)}'
        self._after_mutation(msg)

    @work(thread=True, exclusive=True, group='mutate')
    def _do_evict(self, ids: list[str]) -> None:
        try:
            # evict() only touches IDLE deployments (others are skipped), so a
            # mixed selection still does the right thing; report what stuck.
            outcome = self.controller.evict(ids)
            n = len(outcome.evicted_deployment_ids)
            self._dep_sel.clear()
            if n:
                msg = f'evicted {n} of {len(ids)} deployment(s)'
            else:
                msg = (f'none of the {len(ids)} selected were idle — '
                       'release their leases first')
        except Exception as ex:  # noqa: BLE001
            msg = f'evict failed: {_why(ex)}'
        self._after_mutation(msg)

    @work(thread=True, exclusive=True, group='mutate')
    def _do_evict_all(self) -> None:
        try:
            outcome = self.controller.evict(None)  # every idle deployment
            n = len(outcome.evicted_deployment_ids)
            self._dep_sel.clear()
            msg = (f'evicted {n} idle deployment(s)' if n
                   else 'no idle deployments to evict')
        except Exception as ex:  # noqa: BLE001
            msg = f'evict all failed: {_why(ex)}'
        self._after_mutation(msg)

    @work(thread=True, exclusive=True, group='mutate')
    def _do_cleanup(self) -> None:
        try:
            n_leases, n_deployments = self.controller.prune()
            msg = (f'cleared {n_leases} released/expired lease(s) + '
                   f'{n_deployments} stopped deployment(s)')
        except Exception as ex:  # noqa: BLE001
            msg = f'clear finished failed: {_why(ex)}'
        self._after_mutation(msg)

    def _after_mutation(self, message: str) -> None:
        self.call_from_thread(self._status, message)
        self._observed_at = self._instances_at = self._cluster_at = None
        self.call_from_thread(self.action_refresh)


def _parse_kv_str(text: str) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` pairs (space-separated); values are YAML-typed."""
    import yaml

    out: dict[str, Any] = {}
    for item in (text or '').split():
        if '=' in item:
            key, _, val = item.partition('=')
            out[key.strip()] = yaml.safe_load(val)
    return out


def _seconds_since_process_start() -> float | None:
    """Wall time since this process started (Linux ``/proc``), else ``None``."""
    import os

    try:
        with open('/proc/self/stat') as handle:
            # Field 22 counts clock ticks since boot; the command name (field 2)
            # may contain spaces, so split after its closing parenthesis.
            start_ticks = int(handle.read().rsplit(')', 1)[1].split()[19])
        with open('/proc/uptime') as handle:
            uptime = float(handle.read().split()[0])
        return uptime - start_ticks / os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError, IndexError):
        return None


def run_tui(
    controller,
    catalog,
    *,
    interval: float = 3.0,
    catalog_path: str | Path | None = None,
    exit_after_paint: bool = False,
) -> int:
    """Run the TUI against a built controller + catalog. Returns an exit code."""
    # The narration loguru sink writes to stderr, which would corrupt the
    # full-screen UI — silence it while the TUI owns the terminal.
    try:
        from ._log import logger

        logger.disable('infer_stack')
    except Exception:  # noqa: BLE001
        pass
    app: Any = InferStackTUI(
        controller, catalog, interval=interval, catalog_path=catalog_path,
        exit_after_paint=exit_after_paint,
    )
    app.run()
    if exit_after_paint:
        first = app.first_frame_s
        exited = _seconds_since_process_start()
        print(f'first frame {first:.2f}s after process start; exited at {exited:.2f}s'
              if first is not None and exited is not None
              else 'first frame drawn (process start time unavailable)')
    return 0
