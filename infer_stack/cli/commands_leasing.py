"""Leasing subcommands: the acquire/release/run surface for the new model.

These verbs drive the leasing controller (ledger + backend) instead of the
legacy "active profile". They are what a kwdagger pipeline node uses to request
the models it needs, block until ready, and release after:

    infer-stack acquire qwen-coder reranker --ttl 2h --env-file is.env
    infer-stack run --endpoint qwen-coder -- python my_node.py
    infer-stack release --env-file is.env
    infer-stack acquire qwen-coder      # standing service (no --ttl)
    infer-stack leases                  # status of leases + deployments

With ``--backend null``, the ledger tracks coalescing, demand and TTL without
serving endpoints. This lets the leasing CLI exercise the ledger without Docker.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import kwconf as kw

from ..env_utils import parse_env_file, write_env_file
from ..leasing import (
    Catalog,
    CatalogError,
    ComposeBackend,
    Controller,
    DeploymentState,
    Ledger,
    LeaseState,
    NullBackend,
    Sharing,
    SqliteStore,
    default_ledger_path,
    is_reservation,
    reservation_request,
)
from ..leasing.envfile import (
    build_descriptor,
    descriptor_env,
    read_lease_id,
    render_env_file,
)
from ..paths import config_root, data_root
from .context import _apply_path_overrides
from .options import _AllowedGpusMixin, _DisplayGpuMixin, _PathOverridesMixin
from .remote import RemoteOptions

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


# Managed .env values that participate in rendered service behaviour.  Changing
# one while a lease is active would make a later unrelated publication recreate
# serving containers with a new fingerprint.  Treat them as configuration-time
# state; client-only values such as OPENAI_BASE_URL may still change freely.
_SERVICE_ENV_KEYS = frozenset({
    'HF_TOKEN', 'LITELLM_MASTER_KEY', 'LITELLM_DB_PASSWORD',
})


def _default_owner() -> str:
    import getpass

    try:
        return getpass.getuser()
    except Exception:
        return 'unknown'


def _parse_duration(text) -> float | None:
    """Parse ``2h`` / ``30m`` / ``90s`` / ``1d`` / bare seconds; None = infinite."""
    if text is None:
        return None
    text = str(text).strip().lower()
    if text in ('', 'none', 'inf', 'infinite', '0'):
        return None
    units = {'s': 1, 'm': 60, 'h': 3600, 'd': 86400}
    if text[-1] in units:
        return float(text[:-1]) * units[text[-1]]
    return float(text)


def _collect_names(value) -> list[str]:
    """Normalize positional/flag names: accept a list or comma-separated str."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else list(value)
    out: list[str] = []
    for item in items:
        for part in str(item).split(','):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _parse_gpus(text) -> list[int] | None:
    if text in (None, ''):
        return None
    return [int(p) for p in str(text).split(',') if p.strip() != '']


def _coerce_bool(value, default: bool) -> bool:
    """Interpret a setting/flag as a bool (None -> default)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def _resolve_ui(config) -> bool:
    """Open WebUI on/off: explicit --ui/--no-ui wins, else `config set ui`,
    else on by default."""
    from ..paths import get_setting

    flag = getattr(config, 'ui', None)
    if flag is not None:
        return bool(flag)
    return _coerce_bool(get_setting('ui'), True)


def _resolve_litellm(config) -> bool:
    """LiteLLM gateway on/off: explicit --litellm/--no-litellm wins, else
    `config set litellm`, else on by default.

    With the gateway off there is no single OpenAI ``base_url`` fronting every
    alias; Open WebUI (if on) then talks to the rendered upstreams directly —
    handy for a lean ``ollama + Open WebUI`` stack that manages its own models.
    """
    from ..paths import get_setting

    flag = getattr(config, 'litellm', None)
    if flag is not None:
        return bool(flag)
    return _coerce_bool(get_setting('litellm'), True)


def _resolve_dynamic_routing(config) -> bool:
    """Dynamic LiteLLM routing (admin API + Postgres) on/off.

    Off by default (the static-superset gateway). When on, each deployment gets
    its own upstream container and the gateway's routes are managed live via the
    admin API against a Postgres model store — so same-model ``--dedicated``
    deployments land on distinct GPUs and the gateway is never recreated (no
    blip). Enable with ``--dynamic-routing`` or ``config set dynamic_routing
    true``. Because every verb (acquire/release/gc/apply) must agree on the mode
    to render consistent service names, the persisted setting is the primary
    switch; the flag is a per-invocation override.
    """
    from ..paths import get_setting

    flag = getattr(config, 'dynamic_routing', None)
    if flag is not None:
        return bool(flag)
    return _coerce_bool(get_setting('dynamic_routing'), False)


def _resolve_reverse_proxy(config) -> tuple[bool, int, str | None]:
    """Resolve the reverse-proxy front door: (enabled, port, byo_config_path).

    The ``reverse_proxy`` setting may be a bool (enable with defaults) or a
    ``{enabled, port, config_path}`` block (via `config edit`); the
    ``--reverse-proxy`` flag overrides the enabled bit.
    """
    from ..paths import get_setting

    raw = get_setting('reverse_proxy')
    block = raw if isinstance(raw, dict) else {}
    flag = getattr(config, 'reverse_proxy', None)
    if flag is not None:
        enabled = bool(flag)
    elif isinstance(raw, dict):
        enabled = _coerce_bool(block.get('enabled'), False)
    else:
        enabled = _coerce_bool(raw, False)
    port = int(block.get('port') or 80)
    return enabled, port, block.get('config_path')


def _resolve_skip_display(config) -> bool:
    """Whether to skip display-attached GPUs during placement.

    Off by default — placement uses every GPU, so a single-GPU host (where the
    only GPU drives the display) works without ceremony. Opt in with the
    ``--skip-display-gpus`` flag (wins) or `config set skip_display_gpus true`.
    """
    from ..paths import get_setting

    flag = getattr(config, 'skip_display_gpus', None)
    if flag is not None:
        return bool(flag)
    return _coerce_bool(get_setting('skip_display_gpus'), False)


def _resolve_assume_yes(config, *, interactive: bool) -> bool:
    """Whether to apply compose changes without the diff prompt.

    Only the additive verb (``acquire``) prompts, and only on a real terminal
    without ``--yes``. Everything else (release/leases/run/non-TTY) auto-applies.

    Both streams are checked, because the prompt writes to one and reads from
    the other. Testing stdout alone meant that under ``pytest -s`` -- where
    stdout is the terminal -- acquire decided to prompt and then blocked
    forever on a stdin nothing was going to type into.
    """
    import sys

    if not interactive:
        return True
    if getattr(config, 'yes', False):
        return True
    answerable = sys.stdin is not None and sys.stdin.isatty()
    return not (answerable and sys.stdout.isatty())


def _resolve_gateway_images() -> dict[str, str]:
    """Optional host setting, captured by the existing recovery profile.

    Leave other infrastructure and per-endpoint engine images alone. A YAML
    null restores the bundled pin without requiring a config-file edit.
    """
    from ..paths import get_setting

    image = get_setting('litellm_image')
    if image is None:
        return {}
    if not isinstance(image, str) or not image.strip():
        raise SystemExit('litellm_image must be a nonempty image reference or null')
    return {'litellm': image.strip()}


def _resolve_anthropic_transport() -> str:
    from ..paths import get_setting
    from ..leasing.profile import (
        ANTHROPIC_TRANSPORT_KEY, ANTHROPIC_TRANSPORTS, DEFAULT_ANTHROPIC_TRANSPORT,
    )

    value = get_setting(ANTHROPIC_TRANSPORT_KEY)
    if value is None:
        return DEFAULT_ANTHROPIC_TRANSPORT
    if value not in ANTHROPIC_TRANSPORTS:
        raise SystemExit(f'{ANTHROPIC_TRANSPORT_KEY} must be auto, chat-completions, or null')
    return value


def _make_backend(config, *, interactive: bool = False):
    from ..paths import get_setting

    # Resolve the backend: explicit --backend wins, then the environment, then
    # the persisted default (`config set backend compose`), else the dry-run
    # null backend.
    #
    # The env rung exists for the same reason as INFER_STACK_CATALOG: a DAG
    # whose nodes lease their own endpoints generates `infer-stack run`
    # commands, and those commands must not have to name the machine's
    # backend -- that would make the pipeline machine-specific. Exporting it
    # once, outside the DAG, also avoids silently falling through to the null
    # backend and producing a run where nothing was ever served.
    name = (
        getattr(config, 'backend', None)
        or os.environ.get('INFER_STACK_BACKEND', '').strip()
        or get_setting('backend')
        or 'null'
    )
    if name in (None, '', 'null', 'dry-run'):
        return NullBackend()
    if name == 'compose':
        images = _resolve_gateway_images()
        rp_enabled, rp_port, rp_config = _resolve_reverse_proxy(config)
        # Best-effort catalog so the LiteLLM gateway gets a static superset route
        # table (one route per catalog endpoint) and is never recreated as models
        # come/go. Loaded on EVERY converge — including release/gc, which don't
        # take a catalog arg — so no-blip holds across acquire AND release; for
        # that the catalog must be discoverable (default path or always --catalog).
        try:
            catalog = _load_catalog(config)
        except SystemExit:
            catalog = None  # no catalog -> legacy per-deployment gateway config
        return ComposeBackend(
            state_dir=data_root() / 'leasing' / 'compose',
            images=images,
            anthropic_transport=_resolve_anthropic_transport(),
            # None => the backend detects lazily on first placement, so no verb
            # (and especially not the TUI's first frame) blocks on the
            # nvidia-smi subprocess at construction time.
            inventory=None,
            allowed_gpus=_parse_gpus(getattr(config, 'allowed_gpus', None)),
            skip_display=_resolve_skip_display(config),
            litellm=_resolve_litellm(config),
            ui=_resolve_ui(config),
            reverse_proxy=rp_enabled,
            reverse_proxy_port=rp_port,
            reverse_proxy_config=rp_config,
            assume_yes=_resolve_assume_yes(config, interactive=interactive),
            catalog=catalog,
            dynamic_routing=_resolve_dynamic_routing(config),
        )
    if name == 'kubeai':
        from ..backends.kubeai import KubeaiBackend

        def make_gateway(placement: str):
            """The LiteLLM front door for a placement: 'host' or 'cluster'."""
            images = _resolve_gateway_images()
            if placement == 'cluster':
                from ..backends.kubeai import _default_kubectl_run
                from ..backends.kubeai_gateway import DEFAULT_NODE_PORT, ClusterGateway

                return ClusterGateway(
                    state_dir=data_root() / 'leasing' / 'kubeai-cluster-gateway',
                    images=images,
                    anthropic_transport=_resolve_anthropic_transport(),
                    namespace=get_setting('kubeai_namespace') or 'kubeai',
                    kubeconfig=get_setting('kubeconfig') or None,
                    run=_default_kubectl_run,
                    node_port=int(get_setting('kubeai_gateway_node_port')
                                  or DEFAULT_NODE_PORT),
                    url=get_setting('kubeai_gateway_url') or None,
                    assume_yes=_resolve_assume_yes(config, interactive=interactive),
                )
            # The same LiteLLM front door as the compose backend, fronting the
            # cluster: one base_url, the managed key, and endpoint aliases as
            # request names. Its own state dir and compose project, so it can
            # never touch a compose stack's containers on the same host. It
            # takes the same settings as on compose (UI, reverse proxy,
            # dynamic routing); only the engines are elsewhere.
            rp_enabled, rp_port, rp_config = _resolve_reverse_proxy(config)
            return ComposeBackend(
                state_dir=data_root() / 'leasing' / 'kubeai-gateway',
                images=images,
                anthropic_transport=_resolve_anthropic_transport(),
                inventory={'gpu_count': 0, 'gpus': []},
                project='infer-stack-gateway',
                litellm=True,
                ui=_resolve_ui(config),
                reverse_proxy=rp_enabled,
                reverse_proxy_port=rp_port,
                reverse_proxy_config=rp_config,
                dynamic_routing=_resolve_dynamic_routing(config),
                assume_yes=_resolve_assume_yes(config, interactive=interactive),
            )

        gateway = (make_gateway(get_setting('kubeai_gateway') or 'host')
                   if _resolve_litellm(config) else None)
        backend = KubeaiBackend(
            state_dir=data_root() / 'leasing' / 'kubeai',
            namespace=get_setting('kubeai_namespace') or 'kubeai',
            kubeconfig=get_setting('kubeconfig') or None,
            base_url=get_setting('kubeai_base_url') or None,
            default_resource_profile=get_setting('kubeai_resource_profile')
            or None,
            assume_yes=_resolve_assume_yes(config, interactive=interactive),
            gateway=gateway,
            gateway_upstream=get_setting('kubeai_gateway_upstream') or None,
            gateway_factory=make_gateway if gateway is not None else None,
        )
        try:
            backend.catalog = _load_catalog(config)   # frozen into the profile
        except SystemExit:
            backend.catalog = None
        return backend
    raise SystemExit(
        f'backend {name!r} is not implemented in the leasing CLI. '
        'Use --backend null, compose, or kubeai.'
    )


def _open_controller(config, *, interactive: bool = False) -> Controller:
    from .._log import configure_logging

    from .remote import server_url
    if getattr(config, '__command__', None) != 'server' and server_url(config):
        raise SystemExit('This verb does not yet support remote control; no local ledger was opened')
    configure_logging()  # narrate the leasing verbs (stderr); off the help path
    ledger = _open_ledger(config)
    return Controller(ledger, _make_backend(config, interactive=interactive))


def _open_ledger(config) -> Ledger:
    """Select the serving authority's store without initializing a backend."""
    from ..paths import get_setting

    _apply_path_overrides(config)
    ledger_path = getattr(config, 'ledger', None) or str(default_ledger_path())
    dsn_file = getattr(config, 'postgres_dsn_file', None) or get_setting('postgres_dsn_file')
    if dsn_file:
        from ..control.http import private_text
        from ..leasing.postgres import PostgresStore
        return Ledger(PostgresStore(private_text(dsn_file)))
    return Ledger(SqliteStore(ledger_path))


def _catalog_path(config) -> Path:
    """Resolve the catalog: ``--catalog``, then the env, then the default.

    The env fallback exists for generated job scripts. A pipeline that leases
    its own endpoints per node cannot hard-code a catalog path without
    becoming a different pipeline for a rehearsal than for a real run --
    which defeats the purpose of rehearsing. Exporting
    ``INFER_STACK_CATALOG`` once, outside the DAG, lets the same generated
    command serve both.

    ``--catalog`` still wins, so nothing that passes it explicitly changes.
    """
    # `catalog` is declared only on the verbs that take a --catalog arg
    # (acquire/run/tui); converge verbs that don't (release/evict/gc) still load
    # it for no-blip, so fall back when the field is absent rather than raising
    # AttributeError off a bare `config.catalog`.
    raw = (
        getattr(config, 'catalog', None)
        or os.environ.get('INFER_STACK_CATALOG', '').strip()
        or (config_root() / 'catalog.yaml')
    )
    return Path(raw).expanduser()


def _load_catalog(config) -> Catalog:
    path = _catalog_path(config)
    if not path.exists():
        raise SystemExit(
            f'catalog not found: {path} (pass --catalog or create catalog.yaml)'
        )
    try:
        return Catalog.load(path)
    except CatalogError as ex:
        raise SystemExit(f'invalid catalog {path}: {ex}')


def _load_catalog_for_tui(config) -> tuple[Catalog, Path]:
    """Catalog + its path for the TUI, tolerating a missing/empty file.

    The TUI is the place a brand-new user lands, so an absent catalog is not a
    hard error here: it loads an empty catalog (the dashboard then shows the
    empty-state with a Suggest button) and returns the path it would write to.
    """
    path = _catalog_path(config)
    if not path.exists():
        return Catalog.from_dict({'models': {}, 'endpoints': {}}), path
    try:
        return Catalog.load(path), path
    except CatalogError as ex:
        raise SystemExit(f'invalid catalog {path}: {ex}')


def _requests_catalog(controller, config):
    """The user catalog endpoint names resolve against.

    The catalog on disk is the authoritative configuration surface.  The
    controller's persisted profile is only an internal recovery snapshot and
    must not become a second catalog the user has to manage.  When a current
    catalog exists, resolve the requested endpoint from it; acquire will merge
    compatible additions into the recovery snapshot under the publication lock.

    A published union is only the fallback for advanced runbooks that invoke a
    lease command without any local/default catalog at all.
    """
    from ..leasing.profile import CatalogUnion

    published = controller.backend.catalog
    explicit = (
        getattr(config, 'catalog', None)
        or os.environ.get('INFER_STACK_CATALOG', '').strip()
    )
    path = _catalog_path(config)
    if explicit or path.exists():
        return _load_catalog(config)
    if isinstance(published, CatalogUnion):
        return published
    return _load_catalog(config)


def _resolve(catalog, names, *, sharing=None):
    try:
        return catalog.resolve_requests(names, sharing=sharing)
    except CatalogError as ex:
        raise SystemExit(str(ex))


def _resolve_lease(config, verb: str) -> str | None:
    """The lease id given directly, or the one an ``--env-file`` records.

    A missing env-file is the usual cleanup-trap case: the acquire that would
    have written it failed (and rolled back), so there is nothing of it to
    release. Said so, not a traceback.
    """
    from ..leasing.envfile import LEASE_ENV

    sid = getattr(config, 'lease', None)
    env_file = getattr(config, 'env_file', None)
    if not sid and env_file:
        path = Path(env_file).expanduser()
        if not path.is_file():
            raise SystemExit(
                f'{verb}: no env-file at {path}; the acquire that writes it did '
                'not finish, so it holds no lease (`infer-stack leases` lists '
                'what is held)')
        sid = read_lease_id(path)
        if not sid:
            if verb == 'release':
                # An access to external endpoints only holds nothing.
                print(f'release: {path} names no lease (an access to external '
                      'endpoints only); nothing to release')
                raise SystemExit(0)
            raise SystemExit(f'{verb}: {path} names no lease ({LEASE_ENV})')
    return sid


def _descriptor_for(controller, lease, deployments, config, *, assignments=None,
                    endpoints=None):
    """Build the descriptor, preferring the backend's connection (real base_url).

    ``endpoints`` (an access's aliases, external ones included) default to the
    lease's; ``lease`` is ``None`` for an access to external endpoints only.

    For a GPU *reservation* the env-file's only useful payload is the reserved
    GPU index(es): fold the placement assignment into ``cuda_visible_devices`` so
    a consumer that ``source``s the env-file runs its own process on exactly the
    GPU infer-stack held for it.
    """
    base_url = config.base_url
    api_key_env = config.api_key_env
    api_key = None
    wanted = list(endpoints if endpoints is not None else lease.endpoints)
    info = controller.backend.connection_info()
    if info is not None and info.base_url is not None:
        # Otherwise (Open WebUI alone, or nothing) keep the configured defaults.
        base_url, api_key_env, api_key = info.base_url, info.api_key_env, info.api_key
    request_names = controller.backend.request_names(wanted) or None
    cuda_visible_devices = None
    if assignments:
        reserved_gpus: list[int] = []
        for deployment in deployments:
            if is_reservation(deployment):
                reserved_gpus.extend(assignments.get(deployment.id, []))
        if reserved_gpus:
            cuda_visible_devices = ','.join(str(i) for i in reserved_gpus)
    descriptor = build_descriptor(
        lease,
        deployments,
        base_url=base_url,
        api_key_env=api_key_env,
        api_key=api_key,
        request_names=request_names,
        cuda_visible_devices=cuda_visible_devices,
        endpoints=wanted,
    )
    catalog = getattr(controller.backend, 'catalog', None)
    if catalog is not None:
        from ..leasing.provenance import endpoint_provenance
        for alias in wanted:
            if alias not in descriptor['serving_provenance']:
                descriptor['serving_provenance'][alias] = endpoint_provenance(
                    catalog.resolve_endpoint(alias))
    return descriptor


def _public_descriptor(descriptor: dict) -> dict:
    """The descriptor as printed on stdout: real key material redacted.

    ``--json`` output lands in job logs that get collected, rsynced, and
    shared — the key must not travel with them. Consumers get the key from the
    env-file (the delivery mechanism, which keeps the real value) or via
    ``infer-stack env $api_key_env``. The 'EMPTY' placeholder (keyless direct
    upstreams) is not a secret and passes through untouched.
    """
    key = descriptor.get('api_key')
    if not key or key == 'EMPTY':
        return descriptor
    public = dict(descriptor)
    public['api_key'] = (
        f'<redacted — source the env-file or run'
        f' `infer-stack env {descriptor.get("api_key_env", "")}`>'
    )
    return public


def _compose_file_path(controller) -> str | None:
    """The compose file, on the compose backend only (JSON's ``compose_file``)."""
    path = getattr(controller.backend, 'compose_file', None)
    return str(path) if path else None


def _rendered_path(controller) -> str | None:
    """The file a render writes, on any backend: compose project or Models."""
    path = getattr(controller.backend, 'rendered_file', None)
    return str(path) if path else None


def _gpu_where(gpus) -> str:
    """Human label for a deployment's GPU assignment (or its absence)."""
    if gpus is None:
        return 'unplaced'
    if not gpus:
        return 'cpu'
    return 'GPU ' + ','.join(str(i) for i in gpus)


def _emit_staged(config, controller, outcome) -> int:
    """Output for a ``--no-apply`` acquire: what was written + what would run."""
    assignments = outcome.reconcile.assignments
    descriptor = _descriptor_for(
        controller, outcome.lease, outcome.deployments, config,
        assignments=assignments,
    )
    if config.env_file:
        Path(config.env_file).expanduser().write_text(render_env_file(descriptor))
    if config.json:
        print(json.dumps({
            'lease_id': outcome.lease.id,
            'owner': outcome.lease.owner,
            'applied': False,
            'descriptor': _public_descriptor(descriptor),
            'compose_file': _compose_file_path(controller),
            'rendered_file': _rendered_path(controller),
            'placement': [
                {'deployment': g.id, 'served': sorted(g.served),
                 'gpus': assignments.get(g.id)}
                for g in outcome.deployments
            ],
        }, indent=2))
        return 0
    print(f'staged {outcome.lease.id} (owner={outcome.lease.owner}) — not applied')
    from ..leasing.backend import allocates_gpus

    local = allocates_gpus(controller.backend)
    for g in outcome.deployments:
        eps = ', '.join(sorted(g.served)) or g.id
        where = _gpu_where(assignments.get(g.id)) if local else 'cluster-scheduled'
        print(f'  {eps}: {where}  ({g.id})')
    rendered = _rendered_path(controller)
    if rendered:
        print(f'  rendered: {rendered}')
    print('  apply:   infer-stack apply           # bring the staged set up')
    path = _compose_file_path(controller)
    if path:
        # The file carries `name: infer-stack`, so plain docker works too.
        print(f'  ...or:   docker compose -f {path} up -d')
    print(f'  discard: infer-stack release {outcome.lease.id}')
    if config.env_file:
        print(f'  env-file: {config.env_file}')
    return 0


def _oom_hints(controller, outcome) -> list[str]:
    """Guided-failure diagnosis for a not-ready acquire (vram-aware-placement §3).

    When a pending endpoint's engine log shows CUDA OOM, the failure is a
    *diagnosed misdeclaration*, not a generic crash: report the GPU it OOM'd
    on, the declared requirement (or its absence), and the exact command
    that computes the right number. Fail-open — no logs, no hints.
    """
    from ..leasing.placement import declared_min_vram
    from ..leasing.vram import looks_like_cuda_oom

    backend = controller.backend
    logs_fn = backend.deployment_logs
    if outcome.wait is None or outcome.wait.ready:
        return []
    by_id = {g.id: g for g in outcome.deployments}
    try:
        memory = {
            g['index']: g.get('memory_gib')
            for g in getattr(backend, 'inventory', {}).get('gpus', [])
        }
    except Exception:
        memory = {}
    assignments = dict(backend.last_assignments or {})
    hints: list[str] = []
    for gid, endpoint in outcome.wait.pending:
        deployment = by_id.get(gid)
        if deployment is None:
            continue
        text = logs_fn(deployment)
        if not text or not looks_like_cuda_oom(text):
            continue
        gpus = assignments.get(gid, [])
        where = (
            ', '.join(f'gpu{i}={memory.get(i)}GiB' for i in gpus)
            if gpus else 'its GPU'
        )
        declared = declared_min_vram(deployment)
        declared_txt = (
            f'declared min_vram_gib={declared:g} looks too low'
            if declared
            else 'no min_vram_gib is declared for it'
        )
        hints.append(
            f'{endpoint}: engine log shows CUDA OUT-OF-MEMORY on {where} — '
            f'{declared_txt}. Compute the real requirement with: '
            f'infer-stack measure {endpoint} --record'
        )
    return hints


def _emit_acquire(config, controller, outcome) -> int:
    if not outcome.applied:
        return _emit_staged(config, controller, outcome)
    descriptor = _descriptor_for(
        controller, outcome.lease, outcome.deployments, config,
        assignments=outcome.reconcile.assignments,
    )
    # A readiness timeout means the controller already released the lease, so
    # there is no standing endpoint to point a sourceable env-file at.
    if config.env_file and not outcome.released_on_timeout:
        Path(config.env_file).expanduser().write_text(
            render_env_file(descriptor)
        )
    not_ready = outcome.wait is not None and not outcome.wait.ready
    if config.json:
        print(
            json.dumps(
                {
                    'lease_id': outcome.lease.id,
                    'owner': outcome.lease.owner,
                    'descriptor': _public_descriptor(descriptor),
                    'realized': outcome.reconcile.realized,
                    'ready': None
                    if outcome.wait is None
                    else outcome.wait.ready,
                    'pending': []
                    if outcome.wait is None
                    else outcome.wait.pending,
                    'failures': []
                    if outcome.wait is None
                    else outcome.wait.failures,
                    'released_on_timeout': outcome.released_on_timeout,
                },
                indent=2,
            )
        )
    elif outcome.released_on_timeout:
        # The readiness wait ended without readiness; the controller released
        # the lease so it doesn't pin a GPU. Report the teardown, not a phantom
        # "acquired". A crash-looping engine ends the wait early and says why.
        failures = outcome.wait.failures if outcome.wait else []
        if failures:
            print(f'engine cannot start — lease {outcome.lease.id} released')
        else:
            print(
                f'not ready within {config.timeout:.0f}s — '
                f'lease {outcome.lease.id} released'
            )
        for gid, endpoint, detail in failures:
            print(f'  {endpoint} ({gid}): {detail}')
        for gid, endpoint in outcome.wait.pending:
            if any(gid == g and endpoint == ep for g, ep, _ in failures):
                continue
            print(f'  pending: {endpoint} ({gid})')
        for hint in _oom_hints(controller, outcome):
            print(f'  {hint}')
        print('  (use --no-wait to hold a lease while a slow model loads)')
    else:
        print(f'acquired {outcome.lease.id} (owner={outcome.lease.owner})')
        for endpoint, model in descriptor['endpoints'].items():
            print(f'  endpoint {endpoint} -> {model}')
        if outcome.wait is not None:
            print(f'  ready: {outcome.wait.ready}')
            for gid, endpoint in outcome.wait.pending:
                print(f'    pending: {endpoint} ({gid})')
            for hint in _oom_hints(controller, outcome):
                print(f'    {hint}')
        for connection in descriptor.get('endpoint_connections', {}).values():
            print(f"  speech: {connection['base_url']} model={connection['model']}")
            break
        _print_front_door(controller.backend.connection_info())
        if config.env_file:
            print(f'  env-file: {config.env_file}')
    return 2 if not_ready else 0


def _print_front_door(info) -> None:
    """The UI and reverse-proxy lines of an acquire's or access's summary."""
    if info is not None and info.ui_url:
        print(f'  open webui: {info.ui_url}')
    if info is not None and info.proxy_url:
        print(f'  front door: {info.proxy_url}  (UI: /   API: /v1)')


def _resolve_endpoints(catalog, names, *, node=None, pool=None):
    """``catalog.resolve(names)``: endpoint meanings, bundles expanded."""
    try:
        endpoints = catalog.resolve(names)
        if node is not None or pool is not None:
            from dataclasses import replace
            from ..leasing.cluster_placement import narrow
            from ..leasing.endpoints import ManagedTarget
            if any(not e.managed for e in endpoints):
                raise ValueError('Cluster placement cannot constrain an external endpoint')
            endpoints = [replace(e, target=ManagedTarget(narrow([e.to_request()], node=node, pool=pool)[0])) for e in endpoints]
        return endpoints
    except (CatalogError, ValueError) as ex:
        raise SystemExit(str(ex))


def _emit_access(config, controller, result) -> int:
    """Output for ``access``: the descriptor, and what is held."""
    outcome = result.acquire
    released = (outcome is not None and outcome.released_on_timeout) or (
        result.front_door_ready is False and result.lease is not None)
    descriptor = _descriptor_for(
        controller, result.lease, result.deployments, config,
        endpoints=result.endpoints,
        assignments=outcome.reconcile.assignments if outcome is not None else None)
    if config.env_file and not released:
        Path(config.env_file).expanduser().write_text(render_env_file(descriptor))
    if config.json:
        print(json.dumps({
            'lease_id': result.lease.id if result.lease is not None else None,
            'endpoints': result.endpoints,
            'external': result.external,
            'descriptor': _public_descriptor(descriptor),
            'ready': result.ready,
            'published': result.published,
            'front_door_ready': result.front_door_ready,
            'pending': [] if outcome is None or outcome.wait is None else outcome.wait.pending,
            'failures': [] if outcome is None or outcome.wait is None else outcome.wait.failures,
            'released': released,
        }, indent=2))
        return 2 if result.ready is False else 0
    if not result.published:
        print('the gateway\'s routes for this access were not published; the '
              'publication stays pending and `infer-stack apply` retries it')
        return 2
    if result.front_door_ready is False:
        print('the front door did not accept its key in time'
              + (f'; lease {result.lease.id} released' if result.lease else ''))
        return 2
    if outcome is not None and outcome.released_on_timeout:
        return _emit_acquire(config, controller, outcome)
    held = (f'lease {result.lease.id} (owner={result.lease.owner})'
            if result.lease is not None else 'no lease: every endpoint is external')
    print(f'access {", ".join(result.endpoints)}: {held}')
    for endpoint, model in descriptor['endpoints'].items():
        tag = '  (external)' if endpoint in result.external else ''
        print(f'  endpoint {endpoint} -> {model}{tag}')
    print('  ready: ' + ('not checked (--no-wait)' if result.ready is None
                         else str(result.ready)))
    if outcome is not None and outcome.wait is not None:
        for gid, endpoint in outcome.wait.pending:
            print(f'    pending: {endpoint} ({gid})')
    _print_front_door(result.connection)
    if config.env_file:
        print(f'  env-file: {config.env_file}')
    return 2 if result.ready is False else 0


def _do_acquire(config, *, owner: str, ttl_seconds: float | None) -> int:
    from .._log import logger
    from ..leasing.backend import ConvergeAborted, PlacementError
    from ..leasing.profile import ProfileMismatch
    from . import remote
    if remote.server_url(config):
        return remote.acquire(config, names=_collect_names(config.names), ttl_seconds=ttl_seconds)

    render_only = not bool(getattr(config, 'apply', True))
    # Staging (--no-apply) is non-destructive (no docker up), so don't gate it
    # behind the diff prompt — the rendered file *is* the thing you asked to see.
    controller = _open_controller(config, interactive=not render_only)
    reserve_gpus = int(getattr(config, 'reserve_gpus', 0) or 0)
    if reserve_gpus > 0:
        # Reservation mode: hold N available GPUs, serve nothing. No catalog, no
        # endpoint names — just a count that first-fits free GPUs.
        if _collect_names(config.names):
            raise SystemExit(
                '--reserve-gpus takes no endpoint names (it reserves GPUs, not '
                'a served model)'
            )
        requests = [reservation_request(reserve_gpus)]
        names = [f'{reserve_gpus} gpu(s)']
    else:
        catalog = _requests_catalog(controller, config)
        names = _collect_names(config.names)
        if not names:
            raise SystemExit('give at least one endpoint or bundle name')
        sharing = Sharing.DEDICATED if getattr(config, 'dedicated', False) else None
        requests = _resolve(catalog, names, sharing=sharing)
        from ..leasing.cluster_placement import narrow
        try:
            requests = narrow(requests, node=getattr(config, 'node', None), pool=getattr(config, 'pool', None))
        except ValueError as ex:
            raise SystemExit(str(ex)) from ex
    logger.info('Acquiring {} for {}', ', '.join(names), owner)
    if render_only:
        logger.info('Render-only: staging the compose project without applying')
    elif config.wait:
        logger.info(
            'Will wait up to {:.0f}s for readiness (poll {:.0f}s)',
            float(config.timeout), float(config.interval),
        )
    try:
        outcome = controller.acquire(
            owner,
            requests,
            ttl_seconds=ttl_seconds,
            wait=bool(config.wait),
            timeout=float(config.timeout),
            interval=float(config.interval),
            apply=not render_only,
            wait_for_placement=bool(getattr(config, 'queue', False)),
        )
    except ConvergeAborted:
        raise SystemExit('aborted: compose changes not applied (no lease kept)')
    except ProfileMismatch as ex:
        raise SystemExit(f'acquire: {ex}')
    except PlacementError as ex:
        lines = ['could not place every requested endpoint (no lease kept):']
        lines += [f'  {r}' for r in ex.reasons] or [
            f'  {", ".join(ex.deployment_ids)}'
        ]
        if ex.capacity:
            lines.append(
                '  free a GPU first — `infer-stack leases` to see what holds them, '
                'then `infer-stack release`/`evict`, or wait for one with --queue. '
                '(Every GPU, including any display-attached one, is used unless '
                'you set --skip-display-gpus.)'
            )
        raise SystemExit('\n'.join(lines))
    return _emit_acquire(config, controller, outcome)


# ---------------------------------------------------------------------------
# shared flag mixins
# ---------------------------------------------------------------------------


class _LeasingCommonMixin(RemoteOptions, _PathOverridesMixin, _AllowedGpusMixin, _DisplayGpuMixin):
    backend = kw.Value(
        None,
        type=str, choices=['null', 'compose', 'kubeai'],
        help='Serving backend: "null" (dry-run), "compose" (single-host '
        'docker), or "kubeai" (cluster; see docs/kubeai-backend.md). '
        'Defaults to `config set backend …`, else "null".',
    )
    ledger = kw.Value(
        None, type=str, help='Path to the lease ledger sqlite db.'
    )
    require_generation = kw.Value(
        False,
        isflag=True,
        help='Deprecated/no-op: readiness now ALWAYS verifies a real generation '
        '(a listed alias or a running container is not proof the model serves). '
        'Accepted for compatibility.',
    )
    litellm = kw.Value(
        None,
        isflag=True,
        help='Render the LiteLLM gateway — one OpenAI base_url fronting every '
        'endpoint alias. On by default; use --no-litellm for '
        'a lean stack where Open WebUI talks to the upstreams (e.g. an Ollama '
        'daemon) directly. Overrides `config set litellm …`.',
    )
    ui = kw.Value(
        None,
        isflag=True,
        help='Render a managed Open WebUI in front of the gateway (on this host; '
        'not with kubeai_gateway cluster). On by default; use --no-ui to skip. '
        'Overrides `config set ui …`.',
    )
    reverse_proxy = kw.Value(
        None,
        isflag=True,
        alias=['reverse-proxy'],
        help='Front the gateway + UI with a single-port HTTP reverse proxy, so '
        'you hit one origin (UI at /, API at /v1) — off by default, no TLS/auth '
        '(localhost / trusted networks only). Port + bring-your-own nginx.conf '
        'live in the `reverse_proxy` setting (`config set` / `config edit`).',
    )
    dynamic_routing = kw.Value(
        None,
        isflag=True,
        alias=['dynamic-routing'],
        help='Manage the LiteLLM gateway routes LIVE via its admin API against a '
        'Postgres model store, instead of a static config file. Gives each '
        'deployment its own upstream (so same-model --dedicated deployments land '
        'on distinct GPUs) with no gateway recreation/blip. Off by default; the '
        'mode must be consistent across verbs, so prefer `config set '
        'dynamic_routing true`. Overrides that setting per-invocation.',
    )


class _ApprovalMixin(_LeasingCommonMixin):
    """A verb that converges the compose project and so gates on a diff.

    Any change to the on-disk compose project is shown and confirmed on a
    terminal; ``--yes`` (or a non-TTY) applies without prompting.
    """

    catalog = kw.Value(
        None, type=str,
        help='Path to catalog.yaml. release/gc/evict reconcile the gateway too, '
        'so pass the same catalog as acquire to keep the static superset route '
        'table (no gateway blip); omitted, it falls back to the default-path '
        'catalog, else legacy per-deployment routing.',
    )
    yes = kw.Value(
        False, isflag=True, alias=['y'],
        help='Apply the rendered changes (the compose project, or the KubeAI '
        'Models and gateway) without showing the diff / prompting. Implied when '
        'stdout is not a terminal.',
    )


class _AcquireFlagsMixin(_LeasingCommonMixin):
    catalog = kw.Value(None, type=str, help='Path to catalog.yaml.')
    node = kw.Value(None, type=str, help='Narrow approved Kubernetes placement to this canonical node; needs an installed selector profile.')
    pool = kw.Value(None, type=str, help='Narrow approved Kubernetes placement to this administrator-defined pool.')
    idempotency_key = kw.Value(None, type=str, help='Stable remote acquire retry identity; defaults to a new identity per invocation.')
    base_url = kw.Value(
        'http://127.0.0.1:14042/v1',
        type=str,
        help='Base URL written into the endpoint descriptor (dry-run placeholder).',
    )
    api_key_env = kw.Value(
        'LITELLM_MASTER_KEY',
        type=str,
        help='Name of the env var holding the API key (kept out of artifacts).',
    )
    wait = kw.Value(
        True, isflag=True, help='Block until ready (use --no-wait to skip).'
    )
    queue = kw.Value(
        False, isflag=True,
        help='Admission queue: if every GPU is busy, WAIT for one to free '
        '(up to --timeout) instead of failing fast. Each retry sweeps the '
        'ledger, so a crashed job\'s TTL-expired lease is reclaimed while '
        'waiting. Intended for batch/pipeline fan-out; interactive use '
        'defaults off (fail fast with a clear "no GPU" error). On kubeai the '
        'cluster is the queue: admitted at once, and a Pending pod waits.',
    )
    apply = kw.Value(
        True,
        isflag=True,
        help='Apply the render (bring it up). Use --no-apply to *stage* only: '
        'declare the lease and write the rendered state (the compose project, '
        'or the KubeAI Models) WITHOUT starting it, then `infer-stack apply` to '
        'bring it up. --no-apply implies no readiness wait and no diff prompt; '
        '`release` discards a staged lease.',
    )
    timeout = kw.Value(600, type=float, help='Readiness wait timeout (s).')
    interval = kw.Value(5, type=float, help='Readiness poll interval (s).')
    env_file = kw.Value(
        None, type=str, help='Write the sourceable endpoint env-file here.'
    )
    yes = kw.Value(
        False, isflag=True, alias=['y'],
        help='Apply the rendered changes (the compose project, or the KubeAI '
        'Models and gateway) without showing the diff / prompting. Implied when '
        'stdout is not a terminal.',
    )
    json = kw.Value(False, isflag=True, help='Emit JSON instead of text.')


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------


class AcquireCLI(_AcquireFlagsMixin):
    """Acquire a lease on one or more endpoints/bundles, bring them up, wait.

    ``acquire NAME…`` is the everyday verb. It takes a lease on each endpoint or
    bundle, renders what serves it (the LiteLLM gateway, one engine per model:
    a container on compose, a Model on kubeai, and a managed Open WebUI),
    brings it up, and blocks until every endpoint is ready. Run it again with
    more names to add models side by side — the gateway and UI stay put.
    Placement, the apply, and readiness are narrated on stderr.

    With no ``--ttl`` the lease is infinite — a standing service you tear down
    explicitly (``release`` / ``evict``). Pass ``--ttl`` (e.g. ``2h``, ``30m``)
    for a soft, time-boxed reservation: the lease protects its models while
    held, and once it expires (or is released) and nothing else needs them they
    can be reclaimed. This is also the programmatic seam — write a sourceable
    endpoint env-file with ``--env-file`` and release by that file or lease id
    when done. (For a one-shot "acquire, run a command, release", use
    ``infer-stack run`` instead.)

    The work is render (write the rendered state to disk) then apply (bring
    it up). ``--no-apply`` does just the render so you can see what would run
    before pulling the trigger (then ``infer-stack apply``). ``--no-wait``
    applies but returns immediately so several models load in parallel
    (``wait`` for them later). ``--no-ui`` skips Open WebUI. On a terminal you
    are shown the diff and asked before anything is committed; ``--yes`` skips
    that prompt (and it is skipped automatically off a TTY).
    """

    __command__ = 'acquire'
    __epilog__ = """
    Examples:
        # stand up one model: render + up + wait until it can generate
        infer-stack acquire qwen05-1

        # a time-boxed reservation with a sourceable env-file, released by id
        infer-stack acquire qwen-coder --ttl 2h --env-file is.env

        # stage only: write the compose project but don't start it, then apply
        infer-stack acquire qwen05-1 --no-apply
        infer-stack apply

        # fan out: start several without blocking, then wait together
        infer-stack acquire smol17b-1 --no-wait --yes
        infer-stack acquire qwen15-1  --no-wait --yes
        infer-stack wait    smol17b-1 qwen15-1

        # see what is actually running and on which GPUs
        infer-stack leases
    """

    names = kw.Value(
        [], nargs='*', position=1, type=str, help='Endpoint or bundle names.'
    )
    ttl = kw.Value(
        None, type=str, help='Soft TTL (e.g. 2h, 30m); default infinite.'
    )
    owner = kw.Value(None, type=str, help='Lease owner (default: $USER).')
    dedicated = kw.Value(
        False,
        isflag=True,
        help='Force a dedicated deployment instead of coalescing.',
    )
    reserve_gpus = kw.Value(
        0,
        type=int,
        alias=['reserve-gpus'],
        help='Reserve N *available* GPUs without launching any server (N is a '
        'count, not an index — infer-stack first-fits free GPUs). The lease holds '
        'the GPU(s) out of the placement pool so concurrent served runs skip '
        'them, and reports the chosen index(es) via the env-file\'s '
        'CUDA_VISIBLE_DEVICES so you can run your own process (e.g. HELM\'s '
        'in-process HuggingFaceClient) on exactly those GPUs. Takes no endpoint '
        'names; use --ttl/--queue/--env-file as usual, release by lease id or '
        'env-file.',
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        return _do_acquire(
            config,
            owner=config.owner or _default_owner(),
            ttl_seconds=_parse_duration(config.ttl),
        )


class AccessCLI(_AcquireFlagsMixin):
    """Make endpoints reachable and write how to reach them.

    ``access NAME…`` is ``acquire`` for a workflow that does not care who
    runs its models. A managed endpoint (a model infer-stack runs) is leased
    and brought up exactly as ``acquire`` does; an external one (``external:``
    in the catalog, a server that already runs elsewhere) is published on the
    LiteLLM front door and needs no lease. Either way the client gets one base
    URL and asks for the alias, so moving an endpoint between the two changes
    neither. Mixed bundles take one lease, for the managed members only.

    Write the descriptor with ``--env-file``; ``release --env-file`` releases
    the lease, if there is one. (``run`` does all of this around a command.)
    """

    __command__ = 'access'
    __epilog__ = """
    Examples:
        # an external endpoint: publish its route, no lease
        infer-stack env REMOTE_QWEN_KEY=sk-...
        infer-stack access remote-qwen --env-file qwen.env

        # a bundle of a managed and an external endpoint: one lease
        infer-stack access pair --env-file pair.env
        infer-stack release --env-file pair.env
    """

    names = kw.Value(
        [], nargs='*', position=1, type=str, help='Endpoint or bundle names.'
    )
    ttl = kw.Value(
        None, type=str, help='Soft TTL of the lease, if one is taken (e.g. 2h).'
    )
    owner = kw.Value(None, type=str, help='Lease owner (default: $USER).')
    dedicated = kw.Value(
        False, isflag=True,
        help='Force dedicated deployments for the managed members.',
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted, PlacementError
        from ..leasing.profile import ProfileMismatch

        config = cls.cli(argv=argv, data=kwargs)
        if not config.apply:
            raise SystemExit('access: --no-apply stages a lease; use `acquire --no-apply`')
        from . import remote
        if remote.server_url(config):
            return remote.acquire(config, names=_collect_names(config.names), ttl_seconds=_parse_duration(config.ttl), access=True)
        controller = _open_controller(config)
        catalog = _requests_catalog(controller, config)
        names = _collect_names(config.names)
        if not names:
            raise SystemExit('give at least one endpoint or bundle name')
        endpoints = _resolve_endpoints(catalog, names, node=config.node, pool=config.pool)
        try:
            result = controller.access(
                config.owner or _default_owner(), endpoints,
                sharing=Sharing.DEDICATED if config.dedicated else None,
                ttl_seconds=_parse_duration(config.ttl), wait=bool(config.wait),
                timeout=float(config.timeout), interval=float(config.interval),
                wait_for_placement=bool(config.queue))
        except ConvergeAborted:
            raise SystemExit('aborted: changes not applied (no lease kept)')
        except ProfileMismatch as ex:
            raise SystemExit(f'access: {ex}')
        except PlacementError as ex:
            raise SystemExit('could not place every requested endpoint (no lease '
                             'kept):\n' + '\n'.join(f'  {r}' for r in ex.reasons))
        return _emit_access(config, controller, result)


class RenderCLI(_LeasingCommonMixin):
    """Write the rendered state for the current desired set, without bringing it up.

    Lease-free and idempotent: ``render`` re-materializes what would run (the
    compose project and gateway config with GPU placement, or the KubeAI Models
    and gateway) from whatever is *already* declared,
    WITHOUT starting anything — to inspect what would run, or refresh a file you
    touched by hand. It creates no lease; to stage a *new* endpoint use ``acquire
    --no-apply`` (which declares it too). Apply with ``infer-stack apply``.
    """

    __command__ = 'render'

    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config, interactive=False)
        rec = controller.reconcile(apply=False)
        path = _rendered_path(controller)
        if config.json:
            print(json.dumps({
                'applied': False,
                'compose_file': _compose_file_path(controller),
                'rendered_file': path,
                'placement': rec.assignments,
                'unplaced': rec.unplaced,
            }, indent=2))
            return 0
        print(f'rendered desired set -> {path or "(this backend renders no file)"}')
        for gid, gpus in sorted(rec.assignments.items()):
            print(f'  {gid}: {_gpu_where(gpus)}')
        for err in rec.placement_errors:
            print(f'  ! {err}')
        print('  apply:   infer-stack apply')
        return 0


class ApplyCLI(_ApprovalMixin):
    """Bring the current desired set up to match the ledger (render + up).

    Lease-free: ``apply`` creates no lease — it converges whatever is already
    declared (by ``acquire``) onto the backend. It is the *trigger*
    for a staged ``acquire --no-apply`` and the re-sync button after a manual edit
    or a backend hiccup; idempotent (a second apply with nothing changed is a
    no-op). On a terminal it shows the diff and asks (``--yes`` skips).
    ``infer-stack stack up`` is the same command. On compose, ``infer-stack
    stack compose -- up -d`` runs exactly what is on disk without re-rendering
    from intent first.
    """

    __command__ = 'apply'

    wait = kw.Value(
        False, isflag=True, help='Also block until ready after bringing it up.'
    )
    timeout = kw.Value(600, type=float, help='Readiness wait timeout (s).')
    interval = kw.Value(5, type=float, help='Readiness poll interval (s).')
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted

        config = cls.cli(argv=argv, data=kwargs)
        from . import remote
        if remote.server_url(config):
            result = remote.administer(config, 'reconcile', {})
            if config.wait and result == 0:
                return remote.wait(config, names=[])
            return result
        controller = _open_controller(config, interactive=True)
        try:
            # apply_now() always runs the docker up and publishes anything
            # pending -- this is the "re-sync after a manual edit / backend
            # hiccup" button, so it must heal drift.
            rec = controller.apply_now()
        except ConvergeAborted:
            raise SystemExit('aborted: compose changes not applied')
        result = None
        if config.wait:
            _, deployments = controller.ledger.status(virtual_expiry=True)
            live = [g for g in deployments if g.state == DeploymentState.LIVE]
            if live:
                result = controller.wait_ready(
                    live,
                    timeout=float(config.timeout),
                    interval=float(config.interval),
                )
        # Exit 3: the apply ran but did not fully take effect (e.g. gateway
        # routes did not verify); the change stays pending.
        pending_exit = 3 if rec.publication_pending else None
        if config.json:
            print(json.dumps({
                'applied': not rec.publication_pending,
                'publication_pending': rec.publication_pending,
                'realized': rec.realized,
                'torn_down': rec.torn_down,
                'placement': rec.assignments,
                'unplaced': rec.unplaced,
                'ready': None if result is None else result.ready,
            }, indent=2))
            if pending_exit:
                return pending_exit
            return 0 if (result is None or result.ready) else 2
        print(
            f'applied: {len(rec.realized)} started, {len(rec.torn_down)} stopped'
        )
        if rec.publication_pending:
            print('  ! the apply did not fully take effect; the change is still '
                  'pending -- retry `infer-stack apply`')
        for gid in rec.realized:
            print(f'  + {gid}')
        for gid in rec.torn_down:
            print(f'  - {gid}')
        for err in rec.placement_errors:
            print(f'  ! {err}')
        if result is not None and not result.ready:
            print('  not ready (timed out)')
            for gid, ep in result.pending:
                print(f'    pending: {ep} ({gid})')
            return pending_exit or 2
        return pending_exit or 0


def _declined_exit() -> SystemExit:
    return SystemExit(
        'declined: the ledger change stands but docker was not touched — '
        'run `infer-stack apply` to apply it.'
    )


class ReleaseCLI(_ApprovalMixin):
    """Release a lease; its models stay warm or stop, per their reclaim policy.

    On a terminal the resulting compose change is shown and confirmed before
    docker is touched (``--yes`` skips); declining leaves the lease released in
    the ledger but the containers running — ``infer-stack apply`` then applies
    it. All the lease's changes converge in a single step, so you are asked at
    most once.
    """

    __command__ = 'release'

    lease = kw.Value(
        None, position=1, type=str, help='Lease id (or use --env-file).'
    )
    env_file = kw.Value(
        None, type=str, help='Read the lease id from this env-file.'
    )
    all = kw.Value(
        False, isflag=True,
        help='Release every active lease (the whole stack idles/tears down).',
    )
    evict = kw.Value(
        False, isflag=True,
        help='Also evict (tear down) the released deployment(s) now, even if their '
        'reclaim policy is keep-warm — frees the GPU immediately.',
    )
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted

        config = cls.cli(argv=argv, data=kwargs)
        from . import remote
        if remote.server_url(config):
            return remote.release(config, resolve_lease=_resolve_lease)
        controller = _open_controller(config, interactive=True)

        if config.all:
            if config.lease or config.env_file:
                raise SystemExit('release: --all takes no lease/--env-file')
            targets = None
        else:
            sid = _resolve_lease(config, 'release')
            if not sid:
                raise SystemExit(
                    'release: give a lease id, --env-file, or --all'
                )
            targets = [sid]

        # One publication for the whole command -> at most one diff prompt.
        try:
            out = controller.release_leases(targets, evict=bool(config.evict))
        except ConvergeAborted:
            raise _declined_exit()
        if out.missing_lease_ids:
            raise SystemExit(f'release: no such lease: {out.missing_lease_ids[0]}')
        # A single named lease is reported even when it was already released
        # (idempotent release; a cleanup trap may fire twice).
        released = targets if targets is not None else out.released_lease_ids
        rec = out.reconcile
        return _emit_release(
            config, released, sorted(rec.torn_down) if rec else [],
            out.evicted_deployment_ids,
            pending=bool(rec and rec.publication_pending),
        )


def _emit_release(config, released, torn_down, evicted, *, pending=False) -> int:
    if config.json:
        print(json.dumps({
            'released': released,
            'torn_down': torn_down,
            'evicted': evicted,
            'publication_pending': pending,
        }, indent=2))
        return 3 if pending else 0
    if not released:
        print('no active leases to release')
    else:
        print(f'released {len(released)} lease(s)')
        for sid in released:
            print(f'  {sid}')
    for gid in torn_down:
        print(f'  torn down: {gid}')
    if pending:
        print('  ! the apply did not fully take effect; the change is still '
              'pending -- retry `infer-stack apply`')
        return 3
    return 0


def _resolve_idle_targets(controller, names: list[str]) -> tuple[list[str], list[str]]:
    """Map endpoint aliases / deployment ids to currently-idle deployment ids.

    Returns ``(target_deployment_ids, unmatched_names)``.
    """
    _, deployments = controller.ledger.status(virtual_expiry=True)
    idle = [g for g in deployments if g.state == DeploymentState.IDLE]
    wanted = set(names)
    targets, matched = [], set()
    for g in idle:
        hit = wanted & ({g.id} | set(g.served))
        if hit:
            targets.append(g.id)
            matched |= hit
    return targets, sorted(wanted - matched)


class EvictCLI(_ApprovalMixin):
    """Force-evict released (idle) models now, freeing their GPUs.

    A released ``keep-warm`` model stays resident (idle) to avoid cold-start
    thrash — handy, but it holds a GPU. ``evict`` tears such deployments down now,
    overriding keep-warm. Target by served endpoint alias or deployment id, or
    ``--all`` for every idle deployment. (Live models — those with an active lease —
    are never evicted; release them first.) On a terminal the teardown is shown
    and confirmed before anything is torn down (``--yes`` skips).
    """

    __command__ = 'evict'

    names = kw.Value(
        [], nargs='*', position=1, type=str,
        help='Endpoint alias or deployment id to evict.',
    )
    all = kw.Value(False, isflag=True, help='Evict every idle deployment.')
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted

        config = cls.cli(argv=argv, data=kwargs)
        names = _collect_names(config.names)
        if not names and not config.all:
            raise SystemExit('evict: give an endpoint/deployment name or --all')
        from . import remote
        if remote.server_url(config):
            return remote.evict(config, names=names)
        controller = _open_controller(config, interactive=True)
        missing: list[str] = []
        try:
            if config.all:
                outcome = controller.evict(None)
            else:
                targets, missing = _resolve_idle_targets(controller, names)
                if missing:
                    # Diagnostic, not payload: stdout must stay pure JSON
                    # under --json (and stay grep-able human output without).
                    _, rows = controller.ledger.status(virtual_expiry=True)
                    held = {name for g in rows if g.state == DeploymentState.LIVE
                            for name in (g.id, *g.served)}
                    for name in missing:
                        why = ('is live: a lease holds it; release it first'
                               if name in held else
                               'is not a deployment or served endpoint '
                               '(`infer-stack leases` lists them)')
                        print(f'evict: {name} {why}', file=sys.stderr)
                if not targets:
                    if config.json:
                        print(json.dumps(
                            {'evicted': [], 'torn_down': [],
                             'missing': missing}, indent=2))
                    else:
                        print('nothing evicted')
                    return 0
                outcome = controller.evict(targets)
        except ConvergeAborted:
            raise _declined_exit()
        if config.json:
            print(json.dumps({
                'evicted': outcome.evicted_deployment_ids,
                'torn_down': outcome.reconcile.torn_down,
                'missing': missing,
            }, indent=2))
        elif not outcome.evicted_deployment_ids:
            print('nothing to evict')
        else:
            print(f'evicted {len(outcome.evicted_deployment_ids)} deployment(s)')
            for gid in outcome.evicted_deployment_ids:
                print(f'  {gid}')
        return 0


class GcCLI(_ApprovalMixin):
    """Reclaim leaked leases and free their GPUs — sweep TTL-expired leases, converge.

    A job that is hard-killed (SIGKILL / OOM / reboot) never runs its ``release``,
    so its lease lingers until its TTL elapses. ``gc`` sweeps those expired leases
    and reconciles, tearing down any ``stop``-policy deployment left with no demand
    and freeing its GPU. Run it periodically (cron) or as a final pipeline step; a
    blocking ``acquire`` (``--queue``) already does this implicitly while it waits.
    ``--evict`` additionally tears down idle *keep-warm* deployments (like ``evict
    --all``). On a terminal the teardown is shown and confirmed (``--yes`` skips).
    ``--forget`` only drops finished rows from the ledger (the TUI's Clean up).
    """

    __command__ = 'gc'

    evict = kw.Value(
        False, isflag=True,
        help='Also tear down idle keep-warm deployments (like `evict --all`), '
        'not just leaked/expired demand.',
    )
    orphans = kw.Value(
        False, isflag=True,
        help='Instead: remove containers in the project that infer-stack does not '
        'manage (listed and confirmed first; --yes skips the prompt).',
    )
    forget = kw.Value(
        False, isflag=True,
        help='Instead: forget released/expired leases and stopped deployments '
        'from the ledger. History only; nothing running changes.',
    )
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted
        from ..leasing.profile import ProfileMismatch

        config = cls.cli(argv=argv, data=kwargs)
        from . import remote
        if remote.server_url(config):
            if config.orphans or config.forget:
                raise SystemExit('Remote gc supports TTL reclamation and --evict; history pruning and orphan removal require server administration')
            return remote.administer(config, 'gc', {'evict_idle': bool(config.evict)})
        controller = _open_controller(config, interactive=True)
        if config.forget:
            n_leases, n_deployments = controller.prune()
            if config.json:
                print(json.dumps({'leases': n_leases,
                                  'deployments': n_deployments}, indent=2))
            else:
                print(f'gc --forget: forgot {n_leases} released/expired lease(s), '
                      f'{n_deployments} stopped deployment(s)')
            return 0
        if controller._profile_error is not None:
            raise SystemExit(f'gc: {controller._profile_error}')
        if config.orphans:
            # Unlabelled units in residency. The kubeai backend reads only the
            # pods carrying its label, so it never has any.

            def confirm(found):
                print(f'gc --orphans: {len(found)} unmanaged container(s):')
                for c in found:
                    print(f'  {c.container_id[:12]}  {c.service or "?"}  {c.state}')
                if config.yes or not sys.stdin.isatty():
                    return bool(config.yes)
                return input('remove them? [y/N] ').strip().lower() in {'y', 'yes'}

            removed = controller.remove_orphans(confirm)
            if config.json:
                print(json.dumps({'removed': [c.container_id for c in removed]}, indent=2))
            else:
                print(f'gc --orphans: removed {len(removed)} container(s)')
            return 0
        try:
            outcome = controller.gc(evict_idle=bool(config.evict))
        except ProfileMismatch as ex:
            raise SystemExit(f'gc: {ex}') from ex
        except ConvergeAborted:
            raise _declined_exit()
        if config.json:
            print(json.dumps({
                'expired_leases': outcome.expired_lease_ids,
                'idled': outcome.idled_deployment_ids,
                'evicted': outcome.evicted_deployment_ids,
                'torn_down': outcome.reconcile.torn_down,
            }, indent=2))
        else:
            n_exp = len(outcome.expired_lease_ids)
            torn = outcome.reconcile.torn_down
            if not n_exp and not torn and not outcome.evicted_deployment_ids:
                print('gc: nothing to reclaim')
            else:
                print(
                    f'gc: reclaimed {n_exp} expired lease(s), '
                    f'tore down {len(torn)} deployment(s)'
                )
                for gid in torn:
                    print(f'  {gid}')
        return 0


class CleanCLI(_LeasingCommonMixin):
    """Bring the stack to a clean slate: no leases, and nothing holding a GPU.

    Like ``git clean``: by default it only SHOWS what it would do; ``-f`` does
    it. Everything the ledger knows is released and torn down -- every active
    lease, whoever owns it, and every deployment, keep-warm included -- and
    containers in the project that infer-stack does not manage are removed. The
    gateway stays up. Use it when you know nothing else on the host needs its
    models, for example before a batch run whose scheduler cannot see GPUs held
    outside it.

    It composes existing verbs: ``release --all --evict`` (which also evicts
    idle deployments that no longer have a lease) and ``gc --orphans``.
    """

    __command__ = 'clean'
    __epilog__ = """
    Examples:
        infer-stack clean           # dry run: what would be released and torn down
        infer-stack clean -f        # do it
        infer-stack clean -f --no-orphans   # leave unmanaged containers alone
    """

    force = kw.Value(
        False, isflag=True, short_alias=['f'],
        help='Actually release and tear down. Without it, clean only reports.',
    )
    orphans = kw.Value(
        True, isflag=True,
        help='Also remove containers in the project that infer-stack does not '
        'manage (--no-orphans keeps them).',
    )
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted

        config = cls.cli(argv=argv, data=kwargs)
        # -f IS the consent, so the converge does not ask a second time.
        controller = _open_controller(config, interactive=False)
        leases, deployments = controller.ledger.status(virtual_expiry=True)
        active = [le for le in leases if le.state == LeaseState.ACTIVE]
        observed, assignments = _placement_view(controller)
        # An idle `stop` deployment with nothing running was already torn
        # down by its release: nothing is left to do but forget it (-f does).
        held = [g for g in deployments
                if g.state in (DeploymentState.LIVE, DeploymentState.IDLE)
                and (controller.keeps_up(g) or g.id in observed)]
        # On any backend: one that selects its units by label (kubeai) has none.
        can_orphan = bool(config.orphans)

        found: list = []

        def _list_only(orphans):
            found.extend(orphans)
            return False

        if not config.force:
            if can_orphan:
                controller.remove_orphans(_list_only)
            plan = {
                'dry_run': True,
                'leases': [{'id': le.id, 'owner': le.owner,
                            'endpoints': le.endpoints} for le in active],
                'deployments': [{'id': g.id, 'state': g.state,
                                 'running': g.id in observed,
                                 'gpus': assignments.get(g.id),
                                 'served': sorted(g.served)} for g in held],
                'orphans': [{'id': c.container_id, 'service': c.service}
                            for c in found],
            }
            if config.json:
                print(json.dumps(plan, indent=2))
                return 0
            if not (active or held or found):
                print('clean: already clean (no active leases, no models up, no orphans)')
                return 0
            print('clean: would release and tear down (dry run; -f to do it)')
            for le in active:
                print(f'  release   {le.id}  owner={le.owner}  '
                      f'{",".join(le.endpoints)}')
            for g in held:
                print(f'  tear down {g.id}  {g.state}'
                      f'{" running" if g.id in observed else ""}'
                      f'  gpus={_gpu_label(g.id, observed, assignments)}'
                      f'  {",".join(sorted(g.served))}')
            for c in found:
                print(f'  remove    {c.container_id[:12]}  {c.service or "?"}  '
                      '(unmanaged)')
            return 0

        try:
            out = controller.release_leases(None, evict=True)
        except ConvergeAborted:
            raise _declined_exit()
        removed = controller.remove_orphans(lambda _: True) if can_orphan else []
        torn = sorted(out.reconcile.torn_down) if out.reconcile else []
        pending = bool(out.reconcile and out.reconcile.publication_pending)
        if config.json:
            print(json.dumps({
                'released': out.released_lease_ids,
                'evicted': out.evicted_deployment_ids,
                'torn_down': torn,
                'orphans_removed': [c.container_id for c in removed],
                'publication_pending': pending,
            }, indent=2))
            return 3 if pending else 0
        print(f'clean: released {len(out.released_lease_ids)} lease(s), '
              f'evicted {len(out.evicted_deployment_ids)} deployment(s), '
              f'removed {len(removed)} unmanaged container(s)')
        for gid in torn:
            print(f'  torn down: {gid}')
        if pending:
            print('  ! the apply did not fully take effect; the change is still '
                  'pending -- retry `infer-stack apply`')
            return 3
        return 0


class WaitCLI(_LeasingCommonMixin):
    """Block until served endpoints are ready (the companion to ``acquire --no-wait``).

    Fan out, then wait: ``acquire --no-wait smol17b-1`` + ``acquire --no-wait
    smol135-1`` kick both deployments off in parallel (each converges and starts
    its container without blocking), then ``wait smol17b-1 smol135-1`` blocks
    until they can actually serve. With no names it waits for every live deployment.

    Readiness always requires a real generated token, not merely a listed model
    or a running container.  This command is the blocking half of an earlier
    ``acquire --no-wait``.
    """

    __command__ = 'wait'

    names = kw.Value(
        [], nargs='*', position=1, type=str,
        help='Endpoint names to wait for (default: every live deployment).',
    )
    timeout = kw.Value(600, type=float, help='Overall wait timeout (s).')
    interval = kw.Value(5, type=float, help='Readiness poll interval (s).')
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        from . import remote
        if remote.server_url(config):
            return remote.wait(config, names=_collect_names(config.names))
        controller = _open_controller(config)
        _, deployments = controller.ledger.status(virtual_expiry=True)
        live = [g for g in deployments if g.state == DeploymentState.LIVE]
        names = _collect_names(config.names)
        if names:
            wanted = set(names)
            served = {ep for g in live for ep in g.served}
            missing = sorted(wanted - served)
            if missing:
                raise SystemExit(
                    f'not served by any live deployment: {", ".join(missing)} '
                    '(acquire it first, or check `infer-stack leases`)'
                )
            targets = [g for g in live if wanted & set(g.served)]
            endpoints = wanted
        else:
            targets, endpoints = live, None
        if not targets:
            print('nothing to wait for (no live deployments)')
            return 0
        result = controller.wait_ready(
            targets,
            endpoints=endpoints,
            timeout=float(config.timeout),
            interval=float(config.interval),
        )
        if config.json:
            print(json.dumps({
                'ready': result.ready,
                'pending': [
                    {'deployment': gid, 'endpoint': ep}
                    for gid, ep in result.pending
                ],
            }, indent=2))
        elif result.ready:
            print('ready')
        else:
            print('not ready (timed out)')
            for gid, ep in result.pending:
                print(f'  pending: {ep} ({gid})')
        return 0 if result.ready else 2


class MeasureCLI(_LeasingCommonMixin):
    """Measure an endpoint's real per-GPU VRAM requirement from its engine's log.

    Reads the engine's own memory-profiling log
    (docs/planning/vram-aware-placement.md §3).

    Parses vLLM's profiling breakdown (weights + non-torch + activation peak)
    — deliberately NOT ``nvidia-smi memory.used``, which only reflects the
    ``gpu_memory_utilization`` preallocation on whatever card the model
    landed on — then adds a KV budget (our serving choice, not a model
    property) and a small safety margin, and reports a paste-ready
    ``placement.min_vram_gib`` value.

    If the endpoint is already live it is measured in place; otherwise it is
    acquired once (normal placement/queueing applies), measured, and
    released. ``--record`` writes the measurements overlay, which plan-time
    enrichment consults automatically for endpoints that declare nothing;
    promoting the number into ``catalog.yaml`` stays an explicit operator
    edit (the printed line is paste-ready).
    """

    __command__ = 'measure'

    endpoint = kw.Value(
        None, position=1, required=True, type=str,
        help='Catalog endpoint to measure.',
    )
    record = kw.Value(
        False, isflag=True,
        help='Record the result into the measurements overlay '
        '(consulted automatically at plan time when the catalog declares '
        'nothing for this endpoint).',
    )
    kv_gib = kw.Value(
        2.0, type=float,
        help='KV-cache budget (GiB) added on top of the non-KV profile. '
        'A serving choice (max_model_len / max_num_seqs), not a model fact.',
    )
    margin = kw.Value(
        0.05, type=float,
        help='Safety-margin fraction over the non-KV profile '
        '(allocator fragmentation, engine drift).',
    )
    timeout = kw.Value(
        900, type=float,
        help='Readiness timeout when the endpoint must be brought up first (s).',
    )
    catalog = kw.Value(
        None, type=str,
        help='Catalog path (default: <config-root>/catalog.yaml).',
    )
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.vram import (
            derive_min_vram_gib,
            measurement_key_for_spec,
            parse_vllm_memory_profile,
            weight_floor_gib,
        )

        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config)
        backend = controller.backend
        logs_fn = backend.deployment_logs
        if not backend.runs_engines:
            raise SystemExit(
                'measure reads the engine\'s log, and this backend runs no engine '
                '(set `--backend compose` or `kubeai`).'
            )
        catalog = _requests_catalog(controller, config)
        name = config.endpoint
        request = catalog.resolve_requests([name])[0]
        if request.engine != 'vllm':
            raise SystemExit(
                f'measure supports vllm endpoints only '
                f'({name} is {request.engine}).'
            )

        _, deployments = controller.ledger.status(virtual_expiry=True)
        live = [
            g for g in deployments
            if g.state == DeploymentState.LIVE
            and g.compat_key == request.compat_key
        ]
        lease_id = None
        if live:
            deployment = live[0]
        else:
            print(
                f'{name} is not live — acquiring it once to measure '
                f'(released afterwards)…'
            )
            outcome = controller.acquire(
                'measure',
                [request],
                ttl_seconds=3600.0,
                wait=True,
                timeout=float(config.timeout),
                wait_for_placement=True,
            )
            not_ready = outcome.released_on_timeout or (
                outcome.wait is not None and not outcome.wait.ready
            )
            if not_ready:
                for hint in _oom_hints(controller, outcome):
                    print(f'  {hint}')
                for _gid, _ep, why in (outcome.wait.failures if outcome.wait else []):
                    print(f'  {why}')
                raise SystemExit(
                    f'{name} never became ready — cannot measure '
                    f'(see `infer-stack logs` for the engine output).'
                )
            lease_id = outcome.lease.id
            by_key = {g.compat_key: g for g in outcome.deployments}
            deployment = by_key.get(request.compat_key, outcome.deployments[0])

        try:
            text = logs_fn(deployment, tail=4000) or ''
            profile = parse_vllm_memory_profile(text)
            if profile is None:
                raise SystemExit(
                    f'no memory-profiling lines found in {name}\'s engine log '
                    f'— the container may have restarted past its startup '
                    f'output, or this vLLM build logs an unknown format. '
                    f'Try right after a fresh serve.'
                )
            value = derive_min_vram_gib(
                profile,
                kv_budget_gib=float(config.kv_gib),
                margin_fraction=float(config.margin),
            )
            key = measurement_key_for_spec(deployment.spec)
            floor = weight_floor_gib(
                deployment.spec.get('hf_model_id'),
                getattr(backend, 'state', {}).get('hf_cache'),
            )
            recorded_to = None
            if config.record:
                store = backend.measurements
                if store is None:
                    raise SystemExit(
                        '--record: this backend keeps no measurements overlay.'
                    )
                store.record(
                    key, value, endpoint=name, profile=profile,
                    kv_budget_gib=float(config.kv_gib),
                    margin_fraction=float(config.margin),
                )
                recorded_to = str(store.path)
            if config.json:
                print(json.dumps({
                    'endpoint': name,
                    'min_vram_gib': value,
                    'profile': profile,
                    'floor_vram_gib': floor,
                    'measurement_key': key,
                    'recorded_to': recorded_to,
                }, indent=2))
            else:
                print(f'measured {name}:')
                parts = ', '.join(
                    f'{k.removesuffix("_gib").replace("_", " ")}='
                    f'{v:g}GiB'
                    for k, v in sorted(profile.items())
                )
                print(f'  engine profile: {parts}')
                print(
                    f'  derived min_vram_gib: {value:g}   '
                    f'(non-KV profile × {1 + float(config.margin):g} '
                    f'+ {float(config.kv_gib):g} KV budget)'
                )
                if floor:
                    print(f'  weight-bytes floor: {floor:g} GiB (local HF cache)')
                if recorded_to:
                    print(f'  recorded to overlay: {recorded_to}')
                print(
                    f'  catalog promotion (explicit edit): '
                    f'endpoints.{name}.placement.min_vram_gib: {value:g}'
                )
        finally:
            if lease_id is not None:
                controller.release(lease_id)
        return 0


class TuiCLI(_LeasingCommonMixin):
    """Launch the Textual TUI: a live monitor of the stack, with controls.

    Serve, release and evict models, and follow their logs.

    Mostly a monitor — the lease + deployment tables (desired state vs running, GPUs)
    refresh live — with key-bound controls: ``s`` serve, ``d`` release, ``a``
    release-all, ``e`` evict, ``r`` refresh, ``q`` quit. Opt-in extra: install
    textual with ``pip install "infer-stack[tui]"``.
    """

    __command__ = 'tui'

    catalog = kw.Value(None, type=str, help='Path to catalog.yaml.')
    interval = kw.Value(3.0, type=float, help='Auto-refresh interval (s).')
    exit_after_paint = kw.Value(
        False, isflag=True,
        help='Quit as soon as the first frame is drawn, then print when that '
             'was (for measuring startup: `time infer-stack tui '
             '--exit_after_paint`).',
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..paths import settings_path

        config = cls.cli(argv=argv, data=kwargs)
        from . import remote
        if remote.server_url(config):
            try:
                from ..control.tui import run_tui as run_remote_tui
            except ImportError as ex:
                raise SystemExit('Remote TUI requires pip install "infer-stack[tui]"') from ex
            return run_remote_tui(remote.client(config), interval=float(config.interval),
                                  exit_after_paint=bool(config.exit_after_paint))
        try:
            from ..tui import run_tui
        except ImportError as ex:
            raise SystemExit(
                'the TUI needs the optional `textual` dependency — install it '
                'with `pip install "infer-stack[tui]"` (or `pip install textual`). '
                f'[{ex}]'
            )
        # Require a one-time `config init` first: the TUI assumes a configured
        # world (backend, data dir, …). Without it the dashboard would launch
        # against defaults the user never chose.
        _apply_path_overrides(config)
        if not settings_path().exists():
            raise SystemExit(
                'no settings found — run `infer-stack config init` once before '
                f'launching the TUI (expected {settings_path()}).'
            )
        controller = _open_controller(config)
        catalog, catalog_path = _load_catalog_for_tui(config)
        return run_tui(
            controller, catalog,
            interval=float(config.interval), catalog_path=str(catalog_path),
            exit_after_paint=bool(config.exit_after_paint),
        )


class RenewCLI(_LeasingCommonMixin):
    """Extend (or make infinite) a lease's protection window."""

    __command__ = 'renew'

    lease = kw.Value(None, position=1, type=str, help='Lease id.')
    env_file = kw.Value(None, type=str)
    ttl = kw.Value(None, type=str, help='New soft TTL (e.g. 2h); empty=infinite.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        sid = _resolve_lease(config, 'renew')
        if not sid:
            raise SystemExit('renew: give a lease id or --env-file')
        from . import remote
        if remote.server_url(config):
            return remote.renew(config, lease_id=sid, ttl_seconds=_parse_duration(config.ttl))
        controller = _open_controller(config)
        # Through the controller: a renew can revive an idle deployment, which
        # is a desired-state change and must be serialised with applies.
        from ..leasing.backend import PlacementError

        try:
            outcome = controller.renew(sid, ttl_seconds=_parse_duration(config.ttl))
        except PlacementError as ex:
            raise SystemExit(
                f'renew: {sid} needs its idle deployment(s) back, and they cannot be '
                f'admitted now: {ex}'
            )
        if outcome.lease is None:
            raise SystemExit(
                f'renew: no active lease {sid} (unknown, released, or already '
                'expired — re-acquire instead)'
            )
        print(f'renewed {sid}')
        if outcome.revived_deployment_ids:
            print(f'  revived: {", ".join(outcome.revived_deployment_ids)}')
        if outcome.reconcile is not None and outcome.reconcile.publication_pending:
            print('  ! the apply did not fully take effect; the change is still '
                  'pending -- retry `infer-stack apply`')
            return 3
        return 0


class RunCLI(_LeasingCommonMixin):
    """Access endpoints, run a command with the endpoint env, then release.

    Everything after ``--`` is the command. Managed endpoints are leased
    (``access``), external ones only published; the lease, if any, is always
    released on exit, and the TTL is the backstop if the process is
    hard-killed.
    """

    __command__ = 'run'

    catalog = kw.Value(None, type=str, help='Path to catalog.yaml.')
    node = kw.Value(None, type=str, help='Canonical Kubernetes node constraint.')
    pool = kw.Value(None, type=str, help='Administrator-approved Kubernetes pool constraint.')
    endpoint = kw.Value(
        None,
        type=str,
        alias=['endpoints'],
        help='Comma-separated endpoint or bundle names.',
    )
    base_url = kw.Value('http://127.0.0.1:14042/v1', type=str)
    api_key_env = kw.Value('LITELLM_MASTER_KEY', type=str)
    owner = kw.Value(None, type=str)
    ttl = kw.Value('2h', type=str, help='Soft TTL backstop (default 2h).')
    timeout = kw.Value(600, type=float)
    interval = kw.Value(5, type=float)
    queue = kw.Value(
        False, isflag=True,
        help='Admission queue: wait (up to --timeout) for a GPU to free '
        'instead of failing fast when the fleet is full. Recommended for '
        'pipeline fan-out, where many jobs contend for a few GPUs.',
    )
    command = kw.Value(
        [], nargs='*', position=1, type=str, help='Command to run (after --).'
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        # Child argv is opaque: parsing it can smartcast numeric-looking tokens.
        if argv is True or argv is None:
            tokens = list(sys.argv[1:])
        elif isinstance(argv, (list, tuple)):
            tokens = list(argv)
        else:
            tokens = None
        child_argv = None
        if tokens is not None and '--' in tokens:
            separator = tokens.index('--')
            child_argv = tokens[separator + 1:]
            argv = tokens[:separator]
        config = cls.cli(argv=argv, data=kwargs)

        names = _collect_names(config.endpoint)
        command = child_argv if child_argv is not None else list(config.command or [])
        if not names:
            raise SystemExit('run: --endpoint is required')
        if not command:
            raise SystemExit('run: give a command after --')
        from . import remote
        if remote.server_url(config):
            return remote.run(config, names=names, ttl_seconds=_parse_duration(config.ttl), command=command)
        controller = _open_controller(config)
        catalog = _requests_catalog(controller, config)
        endpoints = _resolve_endpoints(catalog, names, node=config.node, pool=config.pool)
        from ._run_lifecycle import cancellation_signals

        with cancellation_signals():
            return cls._run_with_lease(config, controller, endpoints, command)

    @classmethod
    def _run_with_lease(cls, config, controller, endpoints, command):
        from ..leasing.profile import ProfileMismatch
        from ._run_lifecycle import run_child

        result = None
        try:
            try:
                result = controller.access(
                    config.owner or _default_owner(),
                    endpoints,
                    ttl_seconds=_parse_duration(config.ttl),
                    wait=True,
                    timeout=float(config.timeout),
                    interval=float(config.interval),
                    wait_for_placement=bool(getattr(config, 'queue', False)),
                )
            except ProfileMismatch as ex:
                raise SystemExit(f'run: {ex}')
            outcome = result.acquire
            if outcome is not None and outcome.wait is not None and not outcome.wait.ready:
                # The controller releases the lease on readiness timeout.
                if outcome.wait.failures:
                    detail = '; '.join(
                        f'{ep} ({gid}): {why}'
                        for gid, ep, why in outcome.wait.failures
                    )
                    raise SystemExit(f'run: engine cannot start: {detail}')
                raise SystemExit(f'run: endpoints not ready: {outcome.wait.pending}')
            if not result.published or result.front_door_ready is False:
                raise SystemExit('run: the gateway\'s routes were not published'
                                 if not result.published else
                                 'run: the front door did not accept its key in time')
            descriptor = _descriptor_for(
                controller, result.lease, result.deployments, config,
                endpoints=result.endpoints,
            )
            env = dict(os.environ)
            env.pop('INFER_STACK_LEASE_ID', None)
            env.update(descriptor_env(descriptor))
            import tempfile
            # A command-scoped, public file survives for the entire child and
            # disappears on completion/cancellation. Credentials stay in env.
            with tempfile.TemporaryDirectory(prefix='infer-stack-endpoint-') as temporary:
                public_path = Path(temporary) / 'endpoint.json'
                public_path.write_text(json.dumps(_public_descriptor(descriptor), sort_keys=True))
                env['INFER_STACK_ENDPOINT_DESCRIPTOR'] = str(public_path)
                return run_child(command, env=env)
        finally:
            if (result is not None and result.lease is not None
                    and not (result.acquire and result.acquire.released_on_timeout)
                    and result.front_door_ready is not False):
                controller.release(result.lease.id)


def _lease_created(timestamp: float) -> str:
    """Render the original lease creation time in UTC."""
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime(
        '%Y-%m-%dT%H:%M:%SZ'
    )


def _lease_ttl(le, now: float | None = None) -> str:
    """Time left on a lease, for a person: ``1h59m``, ``12m``, ``expired``.

    >>> from types import SimpleNamespace
    >>> [_lease_ttl(SimpleNamespace(expires_at=e), now=1000.0)
    ...  for e in (None, 8140.0, 1720.0, 1045.0, 900.0)]
    ['inf', '1h59m', '12m', '45s', 'expired']
    """
    import time

    if le.expires_at is None:
        return 'inf'
    left = le.expires_at - (time.time() if now is None else now)
    if left <= 0:
        return 'expired'
    if left >= 3600:
        return f'{int(left // 3600)}h{int(left % 3600 // 60):02d}m'
    if left >= 60:
        return f'{int(left // 60)}m'
    return f'{int(left)}s'


def _placement_view(controller):
    """Best-effort (observed running gids, deployment id -> GPU indices).

    Reads what the backend *actually* has running (``observe``) and where each
    desired deployment is/would be placed (``plan``). Both are guarded so a dry-run
    (``NullBackend``) or a docker-less host degrades to "unknown" rather than
    erroring — ``leases`` must always render.
    """
    backend = controller.backend
    observed: set[str] = set()
    try:
        observed = set(backend.observe())
    except Exception:  # noqa: BLE001 - status must never crash
        pass
    assignments: dict[str, list[int]] = {}
    from ..leasing.backend import allocates_gpus

    if not allocates_gpus(backend):
        return observed, assignments      # the cluster places; no GPU indices
    # Committed allocations, and idle residents' physical GPUs.
    _, deployments = controller.ledger.status(virtual_expiry=True)
    for g in deployments:
        if g.assigned_gpus is not None:
            assignments[g.id] = list(g.assigned_gpus)
    try:
        residency = backend.residency()
        for g in deployments:
            gpus = residency.resident_gpus(g.id)
            if g.id not in assignments and gpus is not None:
                assignments[g.id] = gpus
    except Exception:  # noqa: BLE001
        pass
    return observed, assignments


def _running_label(gid, observed) -> str:
    return 'running' if gid in observed else '—'


def _gpu_label(gid, observed, assignments) -> str:
    """Where a deployment is (running) or is slated to be (desired, not yet up)."""
    gpus = assignments.get(gid)
    if gpus is None:
        return '-'
    where = ','.join(str(i) for i in gpus) if gpus else 'cpu'
    return where if gid in observed else f'→{where}'  # → = slated, not yet up


def _print_leases_plain(leases, deployments, observed, assignments) -> None:
    print('leases:')
    if not leases:
        print('  (none)')
    for le in leases:
        print(
            f'  {le.id}  owner={le.owner}  state={le.state}  '
            f'ttl={_lease_ttl(le)}  created={_lease_created(le.created_at)}  '
            f'endpoints={",".join(le.endpoints) or "-"}'
        )
    print('deployments:')
    if not deployments:
        print('  (none)')
    for g in deployments:
        print(
            f'  {g.id}  {g.engine}  state={g.state}  '
            f'running={_running_label(g.id, observed)}  '
            f'gpus={_gpu_label(g.id, observed, assignments)}  '
            f'demand={g.demand}  served={",".join(sorted(g.served)) or "-"}'
        )


def _print_leases_rich(leases, deployments, observed, assignments, console) -> None:
    from rich.table import Table
    from rich.text import Text

    def state_style(state) -> str:
        s = str(state).lower()
        if 'active' in s or 'live' in s:
            return 'green'
        if 'stop' in s or 'expir' in s or 'idle' in s:
            return 'yellow'
        return 'dim'

    console.print(Text('leases', style='bold'))
    if not leases:
        console.print('  [dim](none)[/dim]')
    else:
        lt = Table(box=None, pad_edge=False, padding=(0, 2, 0, 0),
                   header_style='dim')
        lt.add_column('id', style='cyan', no_wrap=True)
        lt.add_column('owner')
        lt.add_column('state')
        lt.add_column('ttl', style='dim')
        lt.add_column('created (UTC)', style='dim', no_wrap=True)
        lt.add_column('endpoints', style='magenta', overflow='fold')
        for le in leases:
            lt.add_row(
                le.id, le.owner,
                Text(str(le.state), style=state_style(le.state)),
                _lease_ttl(le), _lease_created(le.created_at),
                ','.join(le.endpoints) or '-',
            )
        console.print(lt)

    console.print(Text('deployments', style='bold'))
    if not deployments:
        console.print('  [dim](none)[/dim]')
    else:
        gt = Table(box=None, pad_edge=False, padding=(0, 2, 0, 0),
                   header_style='dim')
        gt.add_column('id', style='cyan', no_wrap=True)
        gt.add_column('engine')
        gt.add_column('state')           # desired (ledger)
        gt.add_column('running')         # actual (backend.observe)
        gt.add_column('gpus')            # on / →slated
        gt.add_column('demand', justify='right', style='dim')
        gt.add_column('served', style='magenta', overflow='fold')
        for g in deployments:
            running = g.id in observed
            gpus = _gpu_label(g.id, observed, assignments)
            gt.add_row(
                g.id, g.engine,
                Text(str(g.state), style=state_style(g.state)),
                Text('running' if running else '—',
                     style='green' if running else 'dim'),
                Text(gpus, style='cyan' if running else 'yellow'),
                str(g.demand), ','.join(sorted(g.served)) or '-',
            )
        console.print(gt)


class LeasesCLI(_LeasingCommonMixin):
    """Show current leases and deployments (the leasing-model status).

    The leases table shows each lease's original creation time in UTC, oldest
    first. JSON also includes the last acquisition or renewal as
    ``heartbeat_at``. Both JSON timestamps are Unix seconds.

    The deployments table lists the models behind the leases. Each deployment
    can serve several endpoint aliases.

    \b
      state    what the ledger *wants* — live / idle / stopped
      running  what the backend *actually* has up right now
      gpus     the GPU indices it is on; a ``→`` prefix means slated (desired
               but not yet started), ``-`` means no placement info
      demand   how many active leases are protecting it
      served   the endpoint aliases routed to it

    A row that is ``state=live`` but ``running=—`` is desired-but-not-up: either
    still starting, staged via ``acquire --no-apply`` (run ``apply`` to bring it
    up), or unplaceable (no free GPU — see ``acquire``'s error / ``evict``).
    """

    __command__ = 'leases'
    __epilog__ = """
    Examples:
        infer-stack leases          # the two tables (rich on a terminal)
        infer-stack leases --json   # JSON (adds running + gpus per deployment)
    """

    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        from . import remote
        if remote.server_url(config):
            return remote.status(config)
        controller = _open_controller(config)
        leases, deployments = controller.ledger.status(virtual_expiry=True)
        observed, assignments = _placement_view(controller)
        health = controller.observe_state()
        if config.json:
            print(
                json.dumps(
                    {
                        'leases': [
                            {
                                'id': le.id,
                                'owner': le.owner,
                                'state': le.state,
                                'endpoints': le.endpoints,
                                'created_at': le.created_at,
                                'heartbeat_at': le.heartbeat_at,
                                'expires_at': le.expires_at,
                            }
                            for le in leases
                        ],
                        'deployments': [
                            {
                                'id': g.id,
                                'engine': g.engine,
                                'state': g.state,  # desired (ledger)
                                'running': g.id in observed,  # actual (backend)
                                'gpus': assignments.get(g.id),
                                'demand': g.demand,
                                'served': sorted(g.served),
                            }
                            for g in deployments
                        ],
                        'health': health,
                    },
                    indent=2,
                )
            )
            return 0
        from rich.console import Console

        console = Console()
        if console.is_terminal:
            _print_leases_rich(leases, deployments, observed, assignments, console)
        else:
            _print_leases_plain(leases, deployments, observed, assignments)
        _print_health(health)
        return 0


def _print_health(health: dict) -> None:
    """The conditions worth an operator's attention, one line each."""
    lines = []
    marker = health.get('publication_pending')
    if marker:
        kind = 'apply requested' if marker.get('apply_requested') else 'staged'
        extra = ', interrupted' if marker.get('interrupted') else ''
        extra += ', approval guard' if marker.get('approved_digest') else ''
        lines.append(f'pending change: {kind}{extra} (`infer-stack apply` publishes it)')
    if health.get('residency_error'):
        lines.append(f'residency UNKNOWN: {health["residency_error"]}')
    for row in health.get('deployments') or []:
        if row['condition'] in {'unknown', 'ambiguous', 'degraded', 'displaced',
                                'restarting',
                                'unresolved', 'not-running'}:
            lines.append(f'{row["condition"].upper()}: {row["id"]} ({row["state"]})')
    for orphan in health.get('orphans') or []:
        lines.append(f'ORPHAN: {orphan["id"][:12]} {orphan["service"]} '
                     '(`infer-stack gc --orphans`)')
    if health.get('profile_drift'):
        lines.append('settings differ from the active recovery snapshot: '
                     + ', '.join(health['profile_drift'])
                     + ' (`infer-stack config status` explains pending settings)')
    for lease_id in health.get('expired_unswept') or []:
        lines.append(f'expired (not yet reclaimed): {lease_id}')
    if lines:
        print('health:')
        for line in lines:
            print(f'  {line}')


def _postgres_initialised() -> bool:
    """Has the gateway's Postgres already created its data directory?"""
    from ..config import default_state_paths

    path = Path(default_state_paths()['postgres_litellm'])
    return path.is_dir() and any(path.iterdir())


def _gateway_state(config) -> tuple[Path, str]:
    """``(managed .env, base URL)`` of the configured backend's gateway.

    The compose stack's own; on kubeai the gateway's, on this host or in the
    cluster (whose base URL is a node's NodePort). A backend with no gateway
    falls back to the compose location and the default port. One place, so
    `env`, `test` and a script built from `env` cannot disagree.
    """
    from ..config import DEFAULT_PORTS

    from ..leasing.gateway import front_door_urls

    try:
        backend = _make_backend(config)
    except Exception:  # noqa: BLE001 - a lookup must not fail on the backend
        backend = None
    base_url, _ = front_door_urls(backend)
    if backend is not None and base_url is not None:
        front = backend.front_door()
        if front is not None:
            return front.env_path, base_url
    return (data_root() / 'leasing' / 'compose' / '.env',
            f'http://127.0.0.1:{DEFAULT_PORTS["litellm"]}/v1')


def _secret_env_path(config=None) -> Path:
    """The gateway's managed secrets file (see :func:`_gateway_state`)."""
    return _gateway_state(config)[0]


def _front_door(config) -> tuple[str, str | None]:
    """Resolve the front-door base_url + master key for a smoke test.

    Reads them straight from the managed state (front-door port + ``.env``) so
    `test` is cheap and doesn't need GPU detection or a backend object. An
    explicit ``--base-url`` overrides the derived URL.
    """
    from urllib.parse import urlparse

    env_path, derived = _gateway_state(config)
    base_url = getattr(config, 'base_url', None)
    if not base_url:
        base_url = derived
        port = getattr(config, 'port', None)
        if port:
            base_url = urlparse(derived)._replace(
                netloc=f'{urlparse(derived).hostname}:{int(port)}').geturl()
    key = None
    if env_path.exists():
        key = parse_env_file(env_path).get('LITELLM_MASTER_KEY')
    return base_url.rstrip('/'), key


def _front_door_env(stored: dict[str, str], config=None) -> dict[str, str]:
    """The front-door values ``env`` answers without them being stored.

    A base URL is not a secret and has nothing to be read *out* of: it is
    derived from the configured front-door port. ``_front_door`` is the one
    function that derives it, and reusing it here is the whole point -- if
    ``env`` computed its own, a script built from ``env`` could point at a door
    ``infer-stack test`` never knocked on, and the two would disagree silently.

    ``stored`` is the managed ``.env``, which wins: writing ``OPENAI_BASE_URL``
    is how you aim a script at a gateway that is not the local front door.
    THE PORT IS THEN READ BACK OFF THAT URL rather than re-derived, because a
    port that disagrees with the URL beside it is worse than no port at all --
    an override to ``:8443`` used to leave ``LITELLM_PORT`` reporting the
    default, which is exactly the hardcoded-mismatch this command exists to
    stop. A port explicitly written to the file still wins over both.

    ``LITELLM_PORT`` is omitted when the effective URL names no port: behind a
    proxy on 80/443 there is nothing to report, and inventing a number is a lie
    a script would then bake in.
    """
    from urllib.parse import urlparse

    base_url = stored.get('OPENAI_BASE_URL')
    if not base_url:
        base_url, _ = _front_door(config)
    entries = {'OPENAI_BASE_URL': base_url}
    port = urlparse(base_url).port
    if port is not None:
        entries['LITELLM_PORT'] = str(port)
    return entries


class TestCLI(_PathOverridesMixin):
    """Smoke-test a served endpoint through the front door (a real generation).

    The concise alternative to hand-rolling ``curl``: sends one chat completion
    to the endpoint *alias* via the LiteLLM gateway, then prints latency and the
    reply (or an actionable error). Exit code is non-zero on failure, so it is
    usable in scripts/CI.
    """

    __command__ = 'test'

    catalog = kw.Value(
        None, type=str,
        help='Catalog path, used only to look up the endpoint protocol.',
    )
    name = kw.Value(
        None, position=1, type=str, help='Endpoint alias to test (e.g. chat).'
    )
    prompt = kw.Value(None, type=str, help='Prompt to send (defaults to a small smoke test).')
    max_tokens = kw.Value(None, type=int, help='Output budget (default 32 for text, 512 for images).')
    image = kw.Value(None, type=str, help='Send a local PNG, JPEG or WebP image.')
    vision = kw.Value(False, isflag=True, help='Check recognition of two generated images with distinct known answers.')
    expect = kw.Value(None, type=str, help='With --image, require this exact answer (case-insensitive).')
    effort = kw.Value(None, type=str, help='Optional per-request reasoning_effort.')
    timeout = kw.Value(60, type=float, help='Request timeout (s).')
    base_url = kw.Value(
        None, type=str, help='Override the gateway base URL (…/v1).'
    )
    port = kw.Value(
        None, type=int, help='Override the gateway port (default: 14042).'
    )
    json = kw.Value(False, isflag=True, help='Emit JSON instead of text.')
    protocol = kw.Value(
        None, type=str, choices=['chat', 'completions', 'speech'],
        help="Which surface to hit. Default: the endpoint's declared "
             '`protocol` from the catalog, falling back to chat.',
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        import time

        import requests

        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        if not config.name:
            raise SystemExit('test: give an endpoint alias (e.g. `test chat`)')

        # Follow the endpoint's declared protocol, like the readiness probe
        # does. Hardcoding chat meant a completions-only endpoint -- a base
        # model, or anything served for a client that renders its own prompts
        # -- reported FAILED however healthy it was, because the server
        # correctly 404s a surface it does not serve.
        protocol = config.protocol or _endpoint_protocol(config, config.name)

        if config.vision and config.image is not None:
            raise SystemExit('test: choose --vision or --image, not both')
        if config.expect is not None and config.image is None:
            raise SystemExit('test: --expect requires --image')
        if config.vision and config.prompt is not None:
            raise SystemExit('test: --vision uses its own fixed recognition prompt; use --image for custom prompts')
        if config.effort is not None and protocol != 'chat':
            raise SystemExit('test: --effort requires the chat protocol')
        if config.max_tokens is not None and config.max_tokens < 1:
            raise SystemExit('test: max_tokens must be positive')
        if config.vision or config.image is not None:
            if protocol != 'chat':
                raise SystemExit('test: images require the chat protocol')
            return cls._vision_test(config)

        if protocol == 'speech':
            return cls._speech_test(config)

        prompt = config.prompt if config.prompt is not None else 'Reply with the single word: ready.'
        max_tokens = config.max_tokens if config.max_tokens is not None else 32
        base_url, key = _front_door(config)
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = f'Bearer {key}'
        if protocol == 'completions':
            url = f'{base_url}/completions'
            payload = {
                'model': config.name,
                'prompt': prompt,
                'max_tokens': int(max_tokens),
            }
        else:
            url = f'{base_url}/chat/completions'
            payload = {
                'model': config.name,
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': int(max_tokens),
            }
        if config.effort is not None:
            payload['reasoning_effort'] = config.effort
        t0 = time.monotonic()
        try:
            resp = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=float(config.timeout),
            )
        except requests.exceptions.ConnectionError:
            return _test_fail(config, base_url,
                              'nothing is listening there (the gateway is not up)')
        except requests.exceptions.Timeout:
            return _test_fail(config, base_url,
                              f'no answer within {float(config.timeout):g}s')
        except requests.exceptions.RequestException as ex:
            return _test_fail(config, base_url, f'not reachable: {ex}')
        dt = time.monotonic() - t0
        if resp.status_code >= 400:
            body = (resp.text or '').strip()[:300]
            return _test_fail(
                config, base_url, f'HTTP {resp.status_code}: {body}'
            )
        try:
            choice = resp.json()['choices'][0]
            reply = (choice.get('text') if protocol == 'completions'
                     else choice['message']['content'])
        except (ValueError, KeyError, IndexError) as ex:
            return _test_fail(config, base_url, f'unexpected response: {ex}')
        reply = (reply or '').strip()
        if config.json:
            print(json.dumps(
                {'endpoint': config.name, 'ok': True,
                 'seconds': round(dt, 3), 'reply': reply}, indent=2))
        else:
            print(f'{config.name}: ok ({dt:.2f}s) {reply!r}')
        return 0

    @classmethod
    def _speech_test(cls, config):
        import io
        import time
        import wave
        import requests
        from ..leasing import breeze
        if config.max_tokens is not None:
            raise SystemExit('test: --max-tokens is not a speech parameter')
        # Read the endpoint's configured connection, not a fixed host port.
        ep = _catalog_endpoint(config, config.name)
        runtime = ep.runtime if ep is not None and ep.engine == breeze.ENGINE else {}
        rt = breeze.runtime_settings(runtime)
        if config.port is not None:
            rt['port'] = config.port
        base = (config.base_url or breeze.base_url(rt)).rstrip('/')
        start = time.monotonic()
        try:
            discovery = requests.get(base + '/audio/voices', timeout=float(config.timeout))
            discovery.raise_for_status()
            voices = discovery.json()
            voice = voices['default_voice']
            model = next((row['model'] for row in voices.get('data', [])
                          if row.get('id') == voice and row.get('model')), rt['model_alias'])
            response = requests.post(base + '/audio/speech', json={
                'model': model, 'voice': voice, 'input': config.prompt or 'Ready.',
                'response_format': 'wav'}, timeout=float(config.timeout))
            response.raise_for_status()
            with wave.open(io.BytesIO(response.content)) as audio:
                frames = audio.getnframes()
                duration = frames / audio.getframerate()
                if frames <= 0 or not audio.readframes(1):
                    raise ValueError('empty audio')
        except (requests.RequestException, wave.Error, EOFError, ValueError, KeyError, TypeError) as ex:
            return _test_fail(config, base, str(ex))
        result = {'endpoint': config.name, 'ok': True, 'seconds': round(time.monotonic() - start, 3),
                  'audio_seconds': round(duration, 3), 'bytes': len(response.content)}
        print(json.dumps(result, indent=2) if config.json else
              f'{config.name}: ok ({result["seconds"]}s, {result["audio_seconds"]}s of WAV audio)')
        return 0

    @classmethod
    def _vision_test(cls, config):
        from ..vision import ImageInput, VISION_QUESTION, probe_image, solid_color

        try:
            if config.vision:
                cases = [(solid_color(color), VISION_QUESTION, color) for color in ('red', 'blue')]
            else:
                cases = [(ImageInput.load(config.image),
                          config.prompt if config.prompt is not None else 'Describe this image.', config.expect)]
        except (OSError, ValueError) as ex:
            raise SystemExit(f'test: could not read image: {ex}') from None
        base_url, key = _front_door(config)
        results = [probe_image(base_url, key, config.name, image, prompt,
                               expected=expected, max_tokens=config.max_tokens or 512,
                               timeout=float(config.timeout), effort=config.effort)
                   for image, prompt, expected in cases]
        ok = all(row['ok'] for row in results)
        if config.json:
            print(json.dumps({'endpoint': config.name, 'ok': ok, 'vision': results}, indent=2))
        else:
            for row in results:
                state = 'ok' if row['ok'] else 'FAILED'
                expected = f' (expected {row["expected"]!r})' if row['expected'] is not None else ''
                print(f'{config.name}: vision {state} ({row["seconds"]:.2f}s){expected} '
                      f'{row.get("reply", "")!r} {row.get("reason", "")}'.rstrip())
        return 0 if ok else 1


def _endpoint_protocol(config, name: str) -> str:
    """The endpoint's declared protocol, or 'chat' when it cannot be resolved.

    Best-effort on purpose: ``test`` must still work against an endpoint that
    is live but absent from the catalog (an ad-hoc acquire), so a missing or
    unreadable catalog falls back to the default rather than failing.

    Resolution goes through :func:`_catalog_path` rather than repeating it.
    The copy here omitted ``INFER_STACK_CATALOG``, so leasing and ``test``
    could read different catalogs on the same machine and ``test`` would probe
    the wrong API surface for an endpoint it had resolved from the other one.
    """
    return getattr(_catalog_endpoint(config, name), 'protocol', None) or 'chat'


def _catalog_endpoint(config, name):
    try:
        from ..leasing import Catalog
        path = _catalog_path(config)
        return Catalog.load(path).endpoints.get(name) if path.exists() else None
    except Exception:  # noqa: BLE001 - a diagnostic must not fail on lookup
        return None


def _test_fail(config, base_url: str, reason: str) -> int:
    if config.json:
        print(json.dumps(
            {'endpoint': config.name, 'ok': False,
             'base_url': base_url, 'reason': reason}, indent=2))
    else:
        print(f'{config.name}: FAILED via {base_url} — {reason}')
        print('  is it served?  infer-stack leases   |   '
              'infer-stack acquire ' + str(config.name))
    return 1


def _published_key_users(ledger, key: str) -> list[str]:
    """The published external endpoints that send ``key`` as their key."""
    from ..leasing.endpoints import key_references
    from ..leasing.profile import CatalogUnion

    sources = (ledger.profile() or {}).get('catalogs') or []
    try:
        union = CatalogUnion.from_sources(sources) if sources else None
    except CatalogError:
        return []
    return key_references(union).get(key, [])


class EnvCLI(_PathOverridesMixin):
    """The managed env-file: print its path, read a value, or set one.

    infer-stack keeps managed secrets — the LiteLLM master key, ``HF_TOKEN``,
    … — in a ``.env`` that docker compose auto-loads. Anyone who can read it
    already has the secrets, so there's nothing to hide behind a separate
    ``secret`` verb; one ``env`` does it all:

    \b
      infer-stack env                       # the .env path (source it to load)
      infer-stack env LITELLM_MASTER_KEY    # print one value
      infer-stack env OPENAI_BASE_URL       # …including the front door
      infer-stack env HF_TOKEN=hf_…         # set one value (merges, before acquire)
      infer-stack env --export              # every entry as `export KEY=value`

    The argument is a KEY to read, or ``KEY=VALUE`` to write (writes merge
    non-destructively, so the managed LiteLLM key is preserved).

    Two keys are DERIVED rather than stored -- ``OPENAI_BASE_URL`` and
    ``LITELLM_PORT`` -- so that everything a client needs comes from one verb
    and a script never has to hardcode a host and port next to a key it looked
    up properly::

        export OPENAI_BASE_URL=$(infer-stack env OPENAI_BASE_URL)
        export OPENAI_API_KEY=$(infer-stack env LITELLM_MASTER_KEY)

    They answer before any ``acquire``, because a URL needs no secret to exist.
    Writing one (``env OPENAI_BASE_URL=…``) pins it: a value in the file always
    wins over the derived one, which is how you point a script at a gateway
    that is not the local front door.
    """

    __command__ = 'env'

    arg = kw.Value(
        None, position=1, type=str,
        help='KEY to read its value, or KEY=VALUE to set it. Empty = path.',
    )
    export = kw.Value(
        False, isflag=True, help='Print every entry as `export KEY=value`.'
    )

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        _apply_path_overrides(config)
        env_path = _secret_env_path(config)

        # Write: `env KEY=VALUE`
        if config.arg and '=' in config.arg:
            key, _, value = config.arg.partition('=')
            key = key.strip()
            if not key:
                raise SystemExit('env: empty key in KEY=VALUE')
            # Under the controller's publication lock: a render/apply in progress
            # must read one consistent .env (its fingerprints hash the values
            # Compose will interpolate), and concurrent writers must not lose
            # each other's keys.
            ledger = Ledger(SqliteStore(str(default_ledger_path())))
            controller = Controller(ledger, NullBackend())
            with controller.publication_lock():
                if key in _SERVICE_ENV_KEYS:
                    leases, _ = ledger.status(virtual_expiry=True)
                    active = [le.id for le in leases if le.state == LeaseState.ACTIVE]
                    if active:
                        raise SystemExit(
                            f'env: {key} affects running services and cannot change '
                            f'while {len(active)} lease(s) are active; release them '
                            'first'
                        )
                if key == 'LITELLM_DB_PASSWORD' and _postgres_initialised():
                    raise SystemExit(
                        'env: Postgres stored LITELLM_DB_PASSWORD when its data '
                        'directory was created; changing the .env only would lock '
                        'the gateway out of its database'
                    )
                if key == 'LITELLM_MASTER_KEY':
                    from ..leasing.gateway import set_master_key
                    try:
                        # Pins the salt first, so DB-stored routes stay readable.
                        set_master_key(env_path, value)
                    except ValueError as ex:
                        raise SystemExit(f'env: {ex}')
                else:
                    write_env_file(env_path, {key: value})
            print(f'set {key} ({env_path})')
            users = _published_key_users(ledger, key)
            if users:
                # A file write, not a publication: say when it takes effect.
                print(f'{", ".join(users)} send(s) ${key} as the upstream key; '
                      'the gateway uses the new value after `infer-stack apply`')
            return 0

        # Path first and foremost (it may not exist yet — that's fine).
        if not (config.arg or config.export):
            print(env_path)
            return 0

        # Read: `env KEY` / `env --export`. A stored value always beats the
        # derived one -- writing the key is how you override the front door.
        env = parse_env_file(env_path) if env_path.exists() else {}
        derived = _front_door_env(env, config)
        if config.arg:
            if config.arg in env:
                print(env[config.arg])
                return 0
            if config.arg in derived:
                print(derived[config.arg])
                return 0
            if not env_path.exists():
                raise SystemExit(
                    f'no managed env-file at {env_path}; run an `acquire` '
                    'with --backend compose first (or `infer-stack env KEY=VALUE`)'
                )
            raise SystemExit(f'{config.arg!r} not found in {env_path}')
        if not env_path.exists():
            # The URL still stands on its own; say what is missing on stderr so
            # `eval "$(infer-stack env --export)"` keeps working regardless.
            print(
                f'no managed env-file at {env_path} yet: no secrets to export',
                file=sys.stderr,
            )
        for name, value in {**derived, **env}.items():
            print(f'export {name}={shlex.quote(value)}')
        return 0


# ---------------------------------------------------------------------------
# `routes` — inspect / seed / prune the LiteLLM route registry (static mode)
# ---------------------------------------------------------------------------


def _routes_or_exit(call):
    """Run a routes operation; its refusals become CLI errors."""
    from ..leasing.profile import ProfileMismatch
    from ..leasing.routes import RouteConflict

    try:
        return call()
    except (ProfileMismatch, RouteConflict, CatalogError) as ex:
        raise SystemExit(f'routes: {ex}')


def _live_endpoints(controller) -> set[str]:
    """Endpoint aliases served by a currently-live deployment (for annotation)."""
    _, deployments = controller.ledger.status(virtual_expiry=True)
    return {
        ep
        for g in deployments
        if g.state == DeploymentState.LIVE
        for ep in g.served
    }


def _route_engine(route) -> str:
    """The serving engine of a managed route, or the kind of remote target."""
    from urllib.parse import urlsplit

    from ..leasing.launch import LLAMA_CPP
    from ..leasing.naming import VLLM_CONTAINER_PORT, openai_service_name_for, vllm_service_name_for

    if route.kind == 'ollama':
        return 'ollama'
    if route.origin in ('external', 'upstream'):
        return route.origin
    llama_host = openai_service_name_for(route.model, LLAMA_CPP)
    host = urlsplit(route.api_base).hostname or ''
    if host == llama_host or (route.origin == 'deployment' and host.startswith(f'{llama_host}-')):
        return LLAMA_CPP
    ours = f'http://{vllm_service_name_for(route.model)}:{VLLM_CONTAINER_PORT}/v1'
    return 'vllm' if route.api_base == ours or route.origin == 'deployment' else 'upstream'


class RoutesListCLI(_LeasingCommonMixin):
    """Print the routes the gateway is to serve, and where each comes from.

    This is desired state, derived from the published endpoints and the
    deployments the next render places; it is what the gateway has once the
    last publication completed. While one is pending (``publication
    pending`` below), the gateway may not have them yet: ``infer-stack
    apply`` finishes it.

    One row per alias: where it routes (a compose service, a KubeAI cluster's
    gateway under the Model's name, or an external server), its origin --
    ``catalog`` or ``external`` (a published catalog endpoint),
    ``deployment`` (a placed deployment no published catalog defines),
    ``upstream`` (KubeAI) or ``legacy`` (a row of a route registry from
    before routes were derived; ``routes prune`` drops those) -- and whether
    a live deployment backs it. A catalog route with no live backer still
    lists: a released endpoint stays routable, and its upstream errors until
    something serves it. With dynamic routing, one row per managed route.
    """

    __command__ = 'list'

    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config)
        routes = _routes_or_exit(controller.route_view)
        live = _live_endpoints(controller)
        pending = controller.ledger.publication_pending() is not None

        rows = [{
            'name': r.alias,
            'engine': _route_engine(r),
            'origin': r.origin,
            'target': r.model,
            'upstream': r.api_base,
            'live': r.alias in live,
            **({'max_output_tokens': r.max_output_tokens}
               if r.max_output_tokens is not None else {}),
            **({'supports_vision': r.supports_vision}
               if r.supports_vision is not None else {}),
        } for r in routes]

        if config.json:
            print(json.dumps({'state': 'desired', 'publication_pending': pending,
                              'routes': rows}, indent=2))
            return 0
        if pending:
            print('publication pending: the gateway may not have these yet '
                  '(`infer-stack apply` finishes it)')
        if not rows:
            print('no routes (nothing is published or placed yet)')
            return 0
        print(f'{len(rows)} route(s) the gateway is to serve:')
        for r in rows:
            flag = 'live' if r['live'] else '   -'
            print(
                f'  [{flag}] {r["name"]:<28} {r["origin"]:<10} '
                f'{r["target"]:<24} -> {r["upstream"]}'
                + (f' (max output {r["max_output_tokens"]})'
                   if 'max_output_tokens' in r else '')
                + (f' (vision {str(r["supports_vision"]).lower()})'
                   if 'supports_vision' in r else '')
            )
        return 0


class RoutesPruneCLI(_ApprovalMixin):
    """Unpublish stale endpoints: keep only the invoking catalog's and the live ones.

    Drops every published catalog endpoint (and legacy registry row) that the
    invoking catalog does not define and no deployment serves, then
    publishes: their routes go on the next render.

    Published endpoints outlive the runbook that published them (that is what
    keeps another runbook's routes, and an external endpoint with no lease,
    in place), so this is the explicit, operator-driven removal; nothing
    prunes automatically.

    A prune run from the WRONG ``INFER_STACK_CONFIG_DIR`` would drop every
    other runbook's endpoints, so the exact drop list is shown and confirmed
    first (``--yes`` / a non-terminal skips the prompt).
    """

    __command__ = 'prune'

    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted

        config = cls.cli(argv=argv, data=kwargs)
        # interactive=False so reconcile auto-applies the compose diff; the
        # meaningful gate (which routes get dropped) is confirmed here instead.
        controller = _open_controller(config, interactive=False)
        # Planned outside the lock (the prompt must not hold it); the commit
        # rechecks under the lock and drops only what is still unneeded.
        plan = _routes_or_exit(controller.plan_route_prune)
        if not plan.dropped:
            print('routes prune: nothing to drop')
            return 0
        skip_prompt = bool(config.yes) or not sys.stdout.isatty()
        if not skip_prompt:
            print('routes prune will UNPUBLISH these endpoints:')
            for name in plan.dropped:
                print(f'  - {name}')
            if input('drop them? [y/N] ').strip().lower() not in ('y', 'yes'):
                raise SystemExit('aborted: nothing unpublished')
        try:
            dropped, rec = _routes_or_exit(lambda: controller.commit_route_prune(plan))
        except ConvergeAborted:
            raise SystemExit('aborted: compose changes not applied')
        kept = sorted(r.alias for r in _routes_or_exit(controller.route_view))
        if config.json:
            print(json.dumps({'dropped': dropped, 'kept': kept,
                              'publication_pending': rec.publication_pending}, indent=2))
        else:
            print(f'routes prune: dropped {len(dropped)} route(s), '
                  f'kept {len(kept)}')
        return 3 if rec.publication_pending else 0


class RoutesSeedCLI(_ApprovalMixin):
    """Publish other catalog files' endpoints, so the gateway routes them.

    Merges the named catalogs into the published catalog union (the one
    store of endpoint definitions, shared by every runbook on this stack),
    then publishes. The operational key to blip-free concurrency: seed *all*
    the overlapping runbooks' catalogs once while the stack is idle, and no
    converge from any of them recreates the gateway afterwards. Works before
    ``stack up`` too.

    Adding an alias is additive; redefining one already published (or in a
    legacy registry) redirects its clients, so that is refused and nothing is
    written unless ``--replace`` is given (which shows each change and asks
    on a terminal). An endpoint a resident deployment runs is never
    redefined.
    """

    __command__ = 'seed'

    replace = kw.Value(
        False, isflag=True,
        help='Redefine aliases already published with another meaning.',
    )

    catalogs = kw.Value(
        None, nargs='+', position=1, type=str,
        help='One or more catalog.yaml files whose endpoints to publish.',
    )
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted

        config = cls.cli(argv=argv, data=kwargs)
        paths = _collect_names(config.catalogs)
        if not paths:
            raise SystemExit('routes seed: name at least one catalog.yaml file')
        catalogs = []
        for raw in paths:
            path = Path(raw).expanduser()
            if not path.exists():
                raise SystemExit(f'catalog not found: {path}')
            try:
                catalogs.append(Catalog.load(path))
            except CatalogError as ex:
                raise SystemExit(f'invalid catalog {path}: {ex}')
        # interactive=False: the reconcile auto-applies; the gate that matters
        # (a redefined alias) is decided here.
        controller = _open_controller(config, interactive=False)
        plan = _routes_or_exit(lambda: controller.plan_route_seed(catalogs))
        if not plan.incoming:
            raise SystemExit(
                'routes seed: the named catalog(s) define no endpoints'
            )
        if plan.conflicted:
            # stderr under --json, which must stay one JSON document on stdout.
            out = sys.stderr if config.json else sys.stdout
            print(f'routes seed: {len(plan.conflicted)} alias(es) would be redefined:',
                  file=out)
            for name, (old, new) in sorted(plan.conflicted.items()):
                print(f'  ~ {name}: {old} -> {new}', file=out)
            if not config.replace:
                raise SystemExit('routes seed: refused, nothing was published '
                                 '(pass --replace to redefine them)')
            if not (bool(config.yes) or not sys.stdout.isatty()):
                if input('redefine them? [y/N] ').strip().lower() not in ('y', 'yes'):
                    raise SystemExit('aborted: nothing published')
        try:
            done, rec = _routes_or_exit(
                lambda: controller.commit_route_seed(plan, replace=bool(config.replace)))
        except ConvergeAborted:
            raise SystemExit('aborted: compose changes not applied')
        updated = sorted(done.conflicted) if config.replace else []
        if config.json:
            print(json.dumps(
                {'added': sorted(done.added), 'unchanged': done.unchanged,
                 'updated': updated, 'conflicted': sorted(done.conflicted),
                 'publication_pending': rec.publication_pending}, indent=2
            ))
        else:
            print(f'routes seed: {len(done.added)} added, {len(done.unchanged)} '
                  f'unchanged, {len(updated)} updated'
                  + (f': {", ".join(sorted(done.added) + updated)}'
                     if done.added or updated else ''))
        return 3 if rec.publication_pending else 0


class ConfigStatusCLI(_LeasingCommonMixin):
    """Show configured versus effective gateway settings and deferred settings."""

    __command__ = 'status'
    json = kw.Value(False, isflag=True, help='Emit a credential-free JSON report.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        status = _open_controller(config).config_status()
        if config.json:
            print(json.dumps(status, indent=2))
            return 0
        print('LiteLLM image:')
        print(f'  configured: {status["configured_image"] or "(no managed gateway)"}')
        print(f'  effective:  {status["effective_image"] or "(none published)"}')
        print('Anthropic Messages transport:')
        print(f'  configured: {status["configured_anthropic_transport"] or "(no managed gateway)"}')
        print(f'  effective:  {status["effective_anthropic_transport"] or "(none published)"}')
        if not status['published']:
            print('  no active recovery profile; the next acquire or stack up adopts settings')
        elif status['publication_pending']:
            print('  publication pending; run `infer-stack apply` to retry it')
            if status['gateway_settings_change']:
                force = ' --force' if status['active_leases'] else ''
                print(f'  to replace pending gateway settings: `infer-stack config apply --replace-pending{force}`')
        elif status['blocked']:
            print(f'  cannot apply gateway settings: {status["blocked"]}')
        elif status['gateway_settings_change']:
            force = ' --force' if status['active_leases'] else ''
            print(f'  gateway setting change pending: `infer-stack config apply{force}`')
            print('  gateway restart; loaded models and leases retained in a healthy stack')
        else:
            print('  gateway configuration is up to date')
        if status['other_settings']:
            print('Other deferred render settings: ' + ', '.join(status['other_settings']))
            print('  adopted by acquire at quiescence, not by the gateway settings update')
        print(f'Active leases: {status["active_leases"]}')
        print('Effective means the published render configuration, not runtime health.')
        return 0


class ConfigApplyCLI(_ApprovalMixin):
    """Apply configured LiteLLM settings without unloading healthy models.

    Only the image and Anthropic transport are adopted; other settings and catalog definitions follow
    their usual lifecycle. The gateway restarts, so in-flight requests may be
    interrupted. --force explicitly permits this with active leases.
    """

    __command__ = 'apply'
    force = kw.Value(False, isflag=True, help='Allow a gateway restart with active leases.')
    replace_pending = kw.Value(
        False, isflag=True, alias=['replace-pending'],
        help='Re-approve and apply the entire pending publication with different gateway settings.',
    )
    wait = kw.Value(True, isflag=True, help='Wait for the gateway to accept its key.')
    json = kw.Value(False, isflag=True, help='Emit a credential-free JSON report.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted
        from ..leasing.profile import ProfileMismatch

        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config, interactive=True)
        try:
            rec = controller.apply_gateway_settings(
                force=bool(config.force), replace_pending=bool(config.replace_pending),
            )
        except ProfileMismatch as ex:
            raise SystemExit(f'config apply: {ex}') from ex
        except ConvergeAborted as ex:
            raise SystemExit('aborted: render declined; inspect infer-stack config status') from ex
        status = controller.config_status()
        ready = None
        if rec is not None and not rec.publication_pending and config.wait:
            front = controller.backend.front_door()
            if front is not None:
                ready = front.gateway_accepts(front.master_key(), wait=60.0) is True
        if config.json:
            print(json.dumps({**status, 'changed': rec is not None, 'ready': ready}, indent=2))
        else:
            if rec is None:
                print('No gateway setting change needed.' if status['published'] else
                      'No active profile; the next acquire or stack up adopts settings.')
            elif rec.publication_pending:
                print('Gateway settings published, runtime apply pending; retry `infer-stack apply`.')
            else:
                print(f'Applied LiteLLM image: {status["effective_image"]}')
                print(f'Anthropic Messages transport: {status["effective_anthropic_transport"]}')
                if ready is True:
                    print('Gateway accepts the managed key.')
                elif ready is False:
                    print('Gateway not ready; check `infer-stack status` and gateway logs, '
                          'or restore the previous gateway settings and run `config apply` again.')
            if status['other_settings']:
                print('Other deferred settings unchanged: ' + ', '.join(status['other_settings']))
        if rec is not None and rec.publication_pending:
            return 3
        return 2 if ready is False else 0


class ConfigPublishCLI(_ApprovalMixin):
    """Explicitly pre-seed/preview the internal recovery profile.

    This is an advanced operation, not part of the normal
    ``config init -> catalog suggest --apply -> acquire`` workflow. Acquire
    advances the recovery snapshot automatically from current user config.

    Use explicit publication when several independent runbooks should be
    pre-seeded as one catalog union before any of them acquires, or when an
    operator deliberately wants a quiescent preview/pre-pull of a future
    profile. Endpoints are merged, identical definitions deduplicated, and a
    name defined differently in two catalogs is refused.

    Examples:
        infer-stack config publish a.yaml b.yaml --yes
        infer-stack config publish --catalog a.yaml --ui --yes
    """

    __command__ = 'publish'

    catalogs = kw.Value(
        [], nargs='*', position=1, type=str,
        help='Catalog files to publish as one union (default: --catalog, or the '
        'default-path catalog).',
    )
    pull = kw.Value(
        True, isflag=True,
        help='Pre-pull every image the profile references (default; --no-pull skips).',
    )
    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted
        from ..leasing.profile import CatalogUnion, ProfileMismatch

        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config, interactive=True)
        # The profile this invocation resolves to, before the backend was
        # switched to the published one (see Controller._sync_profile).
        profile = controller.invocation_profile()
        if profile is None:
            raise SystemExit('config publish: this backend has no render profile')
        paths = _collect_names(config.catalogs)
        if paths:
            sources = []
            for raw in paths:
                path = Path(raw).expanduser()
                if not path.exists():
                    raise SystemExit(f'catalog not found: {path}')
                try:
                    sources.append(Catalog.load(path).source or {})
                except CatalogError as ex:
                    raise SystemExit(f'invalid catalog {path}: {ex}')
            profile = {**profile, 'catalogs': sources}
        try:
            if profile.get('catalogs'):
                CatalogUnion.from_sources(profile['catalogs'])   # conflicts
            host = controller.backend.host_runtime
            pull = host.pull_images if host is not None else None
            if config.pull and pull is not None and profile.get('backend') == 'compose':
                # Outside the lock, before anything is published: a steady-state
                # apply must never wait on a registry, and a missing image must
                # refuse the publication rather than break the next apply. The
                # image set comes from the CANDIDATE profile and its catalogs.
                from ..leasing.compose import profile_images

                try:
                    pull(profile_images(profile))
                except Exception as ex:  # noqa: BLE001
                    raise SystemExit(f'config publish: image pull failed, nothing published: {ex}')
            rec = controller.publish_profile(profile)
        except (ProfileMismatch, CatalogError) as ex:
            raise SystemExit(f'config publish: {ex}')
        except ConvergeAborted:
            raise SystemExit('aborted: profile not published')
        n = len(profile.get('catalogs') or [])
        if config.json:
            print(json.dumps({'published': True, 'catalogs': n,
                              'publication_pending': rec.publication_pending}, indent=2))
        else:
            print(f'published the render profile ({profile.get("backend")}, {n} catalog(s))')
            if rec.publication_pending:
                print('  ! the apply did not fully take effect; retry `infer-stack apply`')
        return 3 if rec.publication_pending else 0


class NetworkMigrateCLI(_ApprovalMixin):
    """Move the stack to stable per-service addresses on a fixed subnet.

    Every service gets a static address that no other service will ever
    receive, which prevents the gateway from routing one model's traffic to a
    container that inherited another's IP. Recreates every container once
    (including the gateway), so it is refused while leases are active unless
    ``--force``. A subnet overlapping an existing Docker network or host route
    is rejected.
    """

    __command__ = 'migrate'

    subnet = kw.Value(None, type=str, help='IPv4 subnet, e.g. 172.30.0.0/24 (required).')
    force = kw.Value(False, isflag=True, help='Migrate even with active leases.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted
        from ..leasing.profile import ProfileMismatch

        config = cls.cli(argv=argv, data=kwargs)
        if not config.subnet:
            raise SystemExit('network migrate: --subnet is required')
        controller = _open_controller(config, interactive=True)
        if controller.backend.host_runtime is None:
            raise SystemExit('network migrate gives compose containers stable '
                             'addresses; this backend runs none (n/a on kubeai)')
        try:
            rec = controller.network_migrate(config.subnet, force=bool(config.force))
        except ProfileMismatch as ex:
            raise SystemExit(f'network migrate: {ex}')
        except ConvergeAborted:
            raise SystemExit('aborted: network not migrated')
        table = controller.ledger.service_addresses()
        print(f'network migrate: {len(table)} service address(es) on {config.subnet}')
        for service, ip in sorted(table.items()):
            print(f'  {ip:<15} {service}')
        return 3 if rec.publication_pending else 0


class NetworkCheckCLI(_LeasingCommonMixin):
    """Probe every model upstream by name from inside the gateway's network.

    Distinguishes a routing fault (the name answers with ANOTHER model: the
    stale-address misroute) from an upstream that is simply not ready.
    """

    __command__ = 'check'

    json = kw.Value(False, isflag=True)

    @classmethod
    def main(cls, argv=True, **kwargs):
        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config)
        host = controller.backend.host_runtime
        if host is None:
            raise SystemExit('network check needs the compose backend')
        result = host.upstream_check()
        if config.json:
            print(json.dumps(result, indent=2))
        else:
            for service, row in result.items():
                print(f'  {row["status"]:<14} {service} (expects {row["expected"]})')
        return 4 if any(r['status'] == 'routing-fault' for r in result.values()) else 0


def _old_key_rejected(front, key, *, within: float = 60.0) -> bool:
    """Whether the gateway comes to reject ``key`` within ``within`` seconds.

    A replaced gateway can still answer for a moment: a Kubernetes rollout is
    complete while the old pod is terminating and still behind the Service,
    so one early "accepted" is not a failure. Polled, bounded.
    """
    import time

    deadline = time.monotonic() + within
    while True:
        if front.gateway_accepts(key) is False:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(2.0)


class SecretsRotateCLI(_ApprovalMixin):
    """Replace the LiteLLM master key and restart the gateway with it.

    Refused while leases are active unless ``--force``: their holders use the
    old key. Anything that copied the key must fetch it again
    (``infer-stack env LITELLM_MASTER_KEY``). Stored routes stay readable:
    the first rotation pins ``LITELLM_SALT_KEY`` to the old key, which is what
    LiteLLM encrypted them with.
    """

    __command__ = 'rotate'

    force = kw.Value(False, isflag=True, help='Rotate even with active leases.')

    @classmethod
    def main(cls, argv=True, **kwargs):
        from ..leasing.backend import ConvergeAborted
        from ..leasing.profile import ProfileMismatch

        config = cls.cli(argv=argv, data=kwargs)
        controller = _open_controller(config, interactive=True)
        backend = controller.backend
        front = backend.front_door()
        old = front.master_key() if front is not None and front.litellm else None
        try:
            rec = controller.rotate_gateway_key(force=bool(config.force))
        except ProfileMismatch as ex:
            raise SystemExit(f'secrets rotate: {ex}')
        except ConvergeAborted:
            raise SystemExit('aborted: the key was not changed')
        print('secrets rotate: LITELLM_MASTER_KEY replaced')
        if rec.publication_pending:
            print('  the gateway has not restarted yet; run `infer-stack apply`')
            return 3
        if front is None:                  # rotate_gateway_key refused already
            return 1
        new = front.master_key()
        accepted = front.gateway_accepts(new, wait=60.0)
        if accepted is None:
            print('  gateway not running: it will use the new key when it starts')
        elif not accepted:
            raise SystemExit('secrets rotate: the gateway rejects the new key')
        elif not _old_key_rejected(front, old):
            raise SystemExit('secrets rotate: could not confirm the gateway '
                             'rejects the OLD key')
        else:
            print('  gateway: new key accepted, old key rejected')
        front = backend.compose_project()
        if front is not None and front.ui:
            print('  Open WebUI may keep the old key in its own settings: '
                  'update it under Admin > Settings > Connections')
        return 0


class SecretsModalCLI(kw.ModalCLI):
    """Manage the gateway's secrets."""

    __command__ = 'secrets'

    rotate = SecretsRotateCLI


class NetworkModalCLI(kw.ModalCLI):
    """Stable per-service addressing (migrate) and the upstream routing check."""

    __command__ = 'network'

    migrate = NetworkMigrateCLI
    check = NetworkCheckCLI


class RoutesModalCLI(kw.ModalCLI):
    """Inspect the LiteLLM gateway's routes; publish and unpublish endpoints.

    Routes are derived from the published catalog union (every runbook's
    endpoints on this stack) and the placed deployments, so a cross-catalog
    converge cannot strip another's routes and the gateway config stays
    byte-stable. See docs/litellm-gateway-routing.md.
    """

    __command__ = 'routes'

    list = RoutesListCLI
    seed = RoutesSeedCLI
    prune = RoutesPruneCLI
