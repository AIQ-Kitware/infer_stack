"""Focused Compose backend for the leasing model.

Renders a docker-compose project straight from the live set of
:class:`Deployment` s — not the legacy resolved-deployment schema — using
the placement planner for GPU assignment and reusing ``profile_runtime.vllm_args``
for the vLLM CLI flags. It *converges the whole union* on every reconcile:
render the file, then ``docker compose up -d --remove-orphans``. Adding or
removing a deployment re-renders and converges; pinned placement (persisted in a
sidecar) keeps already-running models on their GPUs, and ``--remove-orphans``
tears down services whose deployment is gone.

A **LiteLLM front door** (default on) gives one stable ``base_url`` and routes
each endpoint *alias* to its upstream vLLM/Ollama service, so a client always
talks to ``http://host:<litellm>/v1`` and asks for the public endpoint name.
That is what makes the endpoint descriptor's ``base_url`` correct (the backend
supplies it via :meth:`ComposeBackend.access`).

The gateway's routes are derived at every render, never stored: one per
endpoint of the published catalog union (every runbook's catalogs, kept in
the recovery profile) and one per placed deployment
(:func:`~infer_stack.leasing.gateway.front_door_routes`). The render is then a
function of shared state, not of which runbook invoked it, so a cross-catalog
converge cannot strip another's routes and the config is byte-stable as
models come and go (the gateway is not recreated). ``infer-stack routes``
lists, seeds and prunes them; ``docs/litellm-gateway-routing.md`` has the
full story.

Docker and HTTP are invoked through injected seams (``run`` / ``http_get``), so
all logic here is unit-testable without docker or a network. The real
docker/GPU path is validated on a GPU host. ``converge`` is serialized with a
file lock so concurrent processes don't clobber the shared compose file.

Slice status: readiness probes the LiteLLM ``/v1/models`` listing (model is
routable). The Ollama tag pull/warmup rung is a follow-up.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from ..config import DEFAULT_PORTS, PINNED_IMAGES, default_state_paths
from ..env_utils import parse_env_file
from ..probe import openai_ready
from ..profile_runtime import simulator_args, vllm_args
from .backend import ApplyResult, ConvergeScaffold, Readiness
from .routes import GatewayRoute
from .gateway import (
    API_KEY_ENV,
    LITELLM_CONFIG_FILENAME,
    LITELLM_SERVICE,
    NGINX_CONFIG_FILENAME,
    ROUTE_RECONCILE_BOOTSTRAP_S,
    ROUTE_RECONCILE_STEADY_S,
    SALT_KEY_ENV,
    Gateway,
    catalog_routes,
    front_door_routes,
    remembered_rows,
    render_front_door,
    anthropic_transport_env,
)
from . import breeze
from .launch import (
    OPENAI_SERVER_ENGINES, VLLM_DEFAULTS, effective_max_model_len,
    env_string, fill, translate_legacy,
)
from .models import Deployment, is_reservation, served_name
from .reasoning import deployment_declared_efforts, llama_cpp_efforts, parse_efforts
from .naming import (  # noqa: F401  (public names re-exported for callers)
    OLLAMA_CONTAINER_PORT,
    VLLM_CONTAINER_PORT,
    _unique_vllm_service_name,
    openai_service_name,
    dns_slug,
    ollama_service_name,
    ollama_service_name_for,
    vllm_service_name,
    vllm_service_name_for,
)
from .placement import plan_placement
from .residency import (  # labels live beside the code that reads them back
    ENGINE_LABEL,
    FINGERPRINT_LABEL,
    SERVICE_LABEL,
    COMPOSE_PROJECT_LABEL,
    DEPLOYMENT_LABEL,
    Residency,
    ResidencyUnknown,
    residency_from_inspect,
)

LEASING_PROJECT = 'infer-stack'  # docker compose project name for leased stacks
VLLM_HOST_PORT_BASE = 18000
STATE_FILENAME = 'leasing-compose-state.json'
COMPOSE_FILENAME = 'docker-compose.yml'


class ApplyAborted(RuntimeError):
    """Selective apply refused to act; the change stays pending."""


@dataclass
class SelectiveApplyOutcome:
    kept_services: set[str]
    removed: list[str]
    started: list[str]
    orphans: list[str]


def profile_images(profile: dict[str, Any]) -> list[str]:
    """Every image a Compose profile can need, so publication pulls them all.

    Infrastructure images for what the profile enables, plus the engine image
    of every endpoint reachable from its published catalogs, including
    per-endpoint image overrides. With no catalog any vLLM request is possible,
    so the default vLLM image is included.

    Example:
        >>> p = {'images': {'vllm': 'v', 'ollama': 'o', 'litellm': 'l', 'postgres': 'p',
        ...                 'open_webui': 'w', 'nginx': 'n'},
        ...      'litellm': True, 'dynamic_routing': True, 'ui': False,
        ...      'reverse_proxy': {'enabled': False}, 'catalogs': []}
        >>> profile_images(p)
        ['l', 'p', 'v']
    """
    from .profile import CatalogUnion

    images = profile['images']
    wanted: set[str] = set()
    if profile.get('litellm'):
        wanted.add(images['litellm'])
        if profile.get('dynamic_routing'):
            wanted.add(images['postgres'])
        if (profile.get('reverse_proxy') or {}).get('enabled'):
            wanted.add(images['nginx'])
    if profile.get('ui'):
        wanted.add(images['open_webui'])
    sources = profile.get('catalogs') or []
    if not sources:
        wanted.add(images['vllm'])
        return sorted(wanted)
    union = CatalogUnion.from_sources(sources)
    for name in union.endpoints:
        try:
            req = union.resolve_endpoint(name).to_request()
        except Exception:  # noqa: BLE001 - an unresolvable endpoint serves nothing
            continue
        if req.engine in OPENAI_SERVER_ENGINES:      # same sources the render uses
            wanted.add((req.spec.get('runtime') or {}).get('image') or images['vllm'])
        elif req.engine == breeze.ENGINE:
            wanted.add(req.spec['runtime']['image'])
        elif req.engine == 'ollama':
            wanted.add(req.spec.get('image') or images['ollama'])
    return sorted(wanted)


# Crash diagnosis is backend-neutral (the kubeai backend uses it too); these
# names stay importable from here.
from .diagnosis import (  # noqa: E402,F401
    CRASH_LOOP_RESTARTS,
    _ENGINE_ERROR_HINTS,
    _TRANSIENT_ENGINE_SIGNATURES,
    _engine_error_summary,
    classify_engine_log,
    diagnose_startup,
)


def _network_name() -> str:
    from .network import NETWORK_NAME

    return NETWORK_NAME


def _stanza_gpus(service: dict[str, Any]) -> list[int]:
    devices = (((service.get('deploy') or {}).get('resources') or {})
               .get('reservations') or {}).get('devices') or []
    out = []
    for dev in devices:
        for raw in dev.get('device_ids') or []:
            try:
                out.append(int(raw))
            except ValueError:
                pass
    return out


#: Bounds for selective apply's waits under the controller's lock.
APPLY_REMOVAL_WAIT_S = 60.0
APPLY_HEALTH_WAIT_S = 180.0


def _depends_on(service: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``depends_on`` as ``{service: {condition...}}`` for list and map forms."""
    deps = service.get('depends_on') or {}
    if isinstance(deps, list):
        return {d: {} for d in deps}
    return {d: dict(v or {}) for d, v in deps.items()}


def _dependency_levels(services: dict[str, Any], names: list[str]) -> list[list[str]]:
    """Group ``names`` into start order: each level depends only on earlier ones.

    Example:
        >>> svcs = {'db': {}, 'gw': {'depends_on': {'db': {}}}, 'm': {}}
        >>> _dependency_levels(svcs, ['gw', 'db', 'm'])
        [['db', 'm'], ['gw']]
    """
    pending = list(dict.fromkeys(names))
    started: set[str] = set()
    levels = []
    while pending:
        level = []
        for name in pending:
            deps = services.get(name, {}).get('depends_on') or []
            deps = set(deps) & set(pending)
            if deps <= started:
                level.append(name)
        if not level:                      # a cycle: start the rest together
            level = list(pending)
        levels.append(sorted(level))
        started.update(level)
        pending = [n for n in pending if n not in started]
    return levels


@dataclass
class RenderedCompose:
    compose: dict[str, Any]
    services: dict[str, str] = field(default_factory=dict)  # service -> deployment id
    litellm_config: str | None = None
    nginx_config: str | None = None
    # Desired LiteLLM route set for dynamic routing (None in static-superset
    # mode). The render half writes it to litellm_routes.json; the apply half
    # reconciles it against the live gateway via the admin API.
    litellm_routes: list[dict[str, Any]] | None = None
    # Placed deployments the render had to EXCLUDE (e.g. a compose service-name
    # collision) + the per-deployment reasons, each prefixed with the deployment
    # id like placement errors. The backend folds these into last_unplaced /
    # last_errors so a colliding acquire fails loudly instead of the later
    # deployment silently never getting a container.
    unrenderable: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)


def stamp_fingerprints(
    compose: dict[str, Any], *, files: dict[Path, str], env_file: Path | None = None,
    env_values: dict[str, str] | None = None,
) -> dict[str, str]:
    """Label every service with a behavioural fingerprint; return service -> fingerprint.

    The fingerprint is ``sha256(canonical stanza without the fingerprint label ||
    sha256 of each generated file the service bind-mounts)``, plus the managed
    ``.env`` when the stanza interpolates from it. It changes exactly when the
    service's behaviour does: an unchanged fingerprint keeps a container, a
    changed one makes selective apply recreate it. (A per-render label would
    recreate everything on every apply.)

    ``files`` holds content about to be written (path -> text); a mounted file
    that is not in it is read from disk if it exists. ``env_values``, when
    given, are the managed ``.env``'s effective values (a preview's staged
    secrets included) and stand in for reading ``env_file``.

    Example:
        >>> doc = {'services': {'a': {'image': 'x', 'labels': {}}}}
        >>> fps = stamp_fingerprints(doc, files={})
        >>> doc['services']['a']['labels'][FINGERPRINT_LABEL] == fps['a']
        True
        >>> doc['services']['a']['image'] = 'y'
        >>> stamp_fingerprints(doc, files={})['a'] != fps['a']
        True
    """
    import re

    by_path = {str(Path(p)): text for p, text in files.items()}
    if env_values is None:
        env_values = {}
        if env_file is not None and Path(env_file).exists():
            from ..env_utils import parse_env_file

            env_values = parse_env_file(Path(env_file))
    out: dict[str, str] = {}
    for name, svc in (compose.get('services') or {}).items():
        labels = dict(svc.get('labels') or {})
        labels.pop(FINGERPRINT_LABEL, None)
        stanza = {**svc, 'labels': labels}
        material = [json.dumps(stanza, sort_keys=True, default=str)]
        for volume in svc.get('volumes') or []:
            source = str(volume).split(':', 1)[0] if isinstance(volume, str) else ''
            text = by_path.get(str(Path(source))) if source else None
            if text is None and source and Path(source).is_file():
                text = Path(source).read_text(errors='replace')
            if text is not None:
                material.append(hashlib.sha256(text.encode('utf-8')).hexdigest())
        # Only the variables this stanza interpolates: an unrelated key in the
        # managed .env must not recreate the service.
        referenced = sorted(set(re.findall(r'\$\{([A-Za-z_][A-Za-z0-9_]*)', material[0])))
        if referenced:
            values = json.dumps({k: env_values.get(k) for k in referenced}, sort_keys=True)
            material.append(hashlib.sha256(values.encode('utf-8')).hexdigest())
        fingerprint = hashlib.sha256('\x00'.join(material).encode('utf-8')).hexdigest()[:16]
        svc.setdefault('labels', {})[FINGERPRINT_LABEL] = fingerprint
        out[name] = fingerprint
    return out


def _gpu_reservation(indices: list[int]) -> dict[str, Any]:
    return {
        'resources': {
            'reservations': {
                'devices': [
                    {
                        'driver': 'nvidia',
                        'device_ids': [str(i) for i in indices],
                        'capabilities': ['gpu'],
                    }
                ]
            }
        }
    }


def vllm_service_dict(deployment: Deployment) -> dict[str, Any]:
    """Build the dict ``vllm_args`` consumes from a deployment's runtime spec
    (shared by the compose and kubeai backends, so every serving knob renders
    identically on both)."""
    # A deployment recorded before the generic launch fields may still carry
    # `serve_recipe`; read it as the fields it meant.
    runtime = translate_legacy(deployment.spec.get('runtime', {}) or {})
    served = served_name(deployment)
    return {
        'served_model_name': served,
        'tensor_parallel_size': int(runtime.get('tensor_parallel_size', 1) or 1),
        'pipeline_parallel_size': int(
            runtime.get('pipeline_parallel_size', 1) or 1
        ),
        'data_parallel_size': int(runtime.get('data_parallel_size', 1) or 1),
        # Model-level knobs (compat-key members; see catalog._resolve_openai_server).
        'revision': deployment.spec.get('revision'),
        'quantization': deployment.spec.get('quantization'),
        'dtype': deployment.spec.get('dtype'),
        'chat_template': runtime.get('chat_template'),
        'trust_remote_code': bool(runtime.get('trust_remote_code', False)),
        'image': runtime.get('image'),
        # Generic launch fields (see leasing.launch).
        'command': list(runtime.get('command') or []),
        'env': dict(runtime.get('env') or {}),
        'mounts': dict(runtime.get('mounts') or {}),
        'compose': dict(runtime.get('compose') or {}),
        # The effective window: one source of truth (launch.py) shared with
        # the LiteLLM route metadata, so the advertised context can never
        # diverge from the one on the engine's command line.
        'max_model_len': effective_max_model_len(runtime),
        'gpu_memory_utilization': runtime.get(
            'gpu_memory_utilization', VLLM_DEFAULTS['gpu_memory_utilization']
        ),
        'max_num_batched_tokens': runtime.get(
            'max_num_batched_tokens', VLLM_DEFAULTS['max_num_batched_tokens']
        ),
        'max_num_seqs': runtime.get(
            'max_num_seqs', VLLM_DEFAULTS['max_num_seqs']
        ),
        'enable_prefix_caching': bool(runtime.get('enable_prefix_caching', False)),
        # Selected via the VLLM_ATTENTION_BACKEND env var, not a CLI flag — the
        # backend renderer (compose environment / kubeai CR env) turns it into env.
        'attention_backend': runtime.get('attention_backend'),
        # Present => this deployment runs a simulator image whose CLI is not
        # vLLM's (see profile_runtime.simulator_args). Absent => a real engine.
        'simulator': runtime.get('simulator') or None,
        'extra_args': list(runtime.get('extra_args', []) or []),
        # Compose only (a KubeAI pod mounts a memory-backed /dev/shm already).
        'shm_size': runtime.get('shm_size'),
    }




def _serve_config_hash(
    svc: dict[str, Any],
    images: dict[str, str],
    command: list[str],
    environment: dict[str, str],
) -> str:
    """Stable short hash of everything that shapes the serve's compiled graphs.

    Used to key the vLLM compile-cache mount per serve config (see the volumes
    comment in ``_vllm_service``). Image + rendered command + generation-
    relevant env cover every knob that can reach the traced graph, including
    ``extra_args`` that are deliberately non-structural for deployment
    identity (e.g. ``--limit-mm-per-prompt``).
    """
    material = "\x00".join(
        [
            str(svc.get("image") or images["vllm"]),
            *command,
            *(f"{k}={v}" for k, v in sorted(environment.items()) if k != "HF_TOKEN"),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


_SHM_WARNED: set[str] = set()


def _warn_small_shm(deployment: Deployment, svc: dict[str, Any]) -> None:
    """Once per deployment: a parallel vLLM engine on Docker's 64 MiB /dev/shm.

    vLLM's workers talk through shared memory when a model spans GPUs, and
    Docker gives a container 64 MiB of it. Opt-in, not a default: setting it
    on existing engines would change their rendered service, and recreate
    them, for every catalog that works today.
    """
    parallel = svc['tensor_parallel_size'] * svc['pipeline_parallel_size']
    if parallel <= 1 or deployment.id in _SHM_WARNED:
        return
    _SHM_WARNED.add(deployment.id)
    from .._log import logger
    logger.warning(
        '{} spans {} GPUs on Docker\'s 64 MiB /dev/shm; if its workers fail on '
        'shared memory, set runtime.shm_size (e.g. 16g) on the endpoint',
        served_name(deployment), parallel)


def _vllm_service(
    deployment: Deployment,
    gpus: list[int],
    host_port: int | None,
    images: dict[str, str],
    state: dict[str, str],
) -> dict[str, Any]:
    # Merge over the defaults so direct callers (tests, embedders) with a
    # partial state dict still resolve every cache-mount key below.
    state = {**default_state_paths(), **(state or {})}
    svc = vllm_service_dict(deployment)
    simulated = bool(svc.get('simulator'))
    if simulated:
        command = simulator_args(svc)
    elif svc['command']:
        # An image with its own launcher: it gets exactly this, nothing added.
        command = [fill(part, svc) for part in svc['command']]
    else:
        command = [
            deployment.spec['hf_model_id'],
            '--host',
            '0.0.0.0',
            '--port',
            '8000',
            *vllm_args(svc),
        ]
    environment: dict[str, str] = {'HF_TOKEN': '${HF_TOKEN:-}'}
    # Catalog mappings are semantically unordered.  A freshly resolved request
    # preserves YAML insertion order, while the same deployment reloaded from
    # sqlite has passed through JSON ``sort_keys=True``.  Render a canonical
    # order so admission preview and post-commit render are byte-identical; the
    # approval guard hashes the rendered files, not their parsed semantics.
    for key in sorted(svc['env'], key=str):
        value = svc['env'][key]
        # `$$` is a literal `$` to Compose: catalog values are never
        # interpolated, so they cannot pull secrets out of the managed .env.
        environment[str(key)] = fill(env_string(value), svc).replace('$', '$$')
    # Attention backend is a vLLM env var (VLLM_ATTENTION_BACKEND), not a CLI
    # flag; forward it verbatim when the endpoint sets one (e.g. TORCH_SDPA to
    # match a HuggingFace-eager deployment's numerics).
    if svc.get('attention_backend'):
        environment['VLLM_ATTENTION_BACKEND'] = str(svc['attention_backend'])
    service: dict[str, Any] = {
        # A runtime image override is structural (distinct deployments), so it
        # must also pick the container image — like _ollama_service does.
        'image': svc.get('image') or images['vllm'],
        'command': command,
        'environment': environment,
        # Weights AND compile artifacts persist across container recreations:
        # with `reclaim: stop`, every re-acquire cold-starts the container, and
        # without these mounts vLLM re-pays its full torch.compile / Triton /
        # CUDA-jit pass (~10-20 min on big models) on every lease. The state
        # dirs have existed in default_state_paths all along — they were simply
        # never mounted.
        #
        # The vLLM compile cache is keyed by a hash of the FULL serve config
        # (image + command + attention env): vLLM's own cache key omits at
        # least limit_mm_per_prompt, so a config change can silently reload a
        # graph traced under different inputs — observed as an
        # AttributeError('NoneType'.size) engine crash when the mm limits
        # changed, and the quiet failure mode would be wrong numerics. A
        # per-config subdir makes any arg change start a fresh cache while
        # identical configs keep the reuse. Weights (hf) and the triton/cuda
        # jit caches are content-addressed internally and stay shared.
        'volumes': [
            f'{state["hf_cache"]}:/root/.cache/huggingface',
            f'{state["vllm_cache"]}/cfg-{_serve_config_hash(svc, images, command, environment)}'
            ':/root/.cache/vllm',
            f'{state["torch_cache"]}:/root/.cache/torch',
            f'{state["triton_cache"]}:/root/.triton',
            f'{state["cuda_cache"]}:/root/.nv',
        ],
        'restart': 'unless-stopped',
        'labels': {DEPLOYMENT_LABEL: deployment.id, ENGINE_LABEL: deployment.engine},
        'healthcheck': {
            'test': ['CMD', 'curl', '-f', 'http://localhost:8000/health'],
            'interval': '30s',
            'timeout': '10s',
            'retries': 5,
            'start_period': '1800s',
        },
    }
    if svc['compose'] and not simulated:
        # launch_errors() restricts these options to the supported keys.
        # They are Compose-only; unsupported_runtime_fields rejects them on KubeAI.
        service.update(svc['compose'])
    if svc['mounts']:
        # An image that keeps prepared weights or caches outside vLLM's
        # /root/.cache layout persists them here, so a release and re-acquire
        # is a restart rather than a re-download and re-preparation. A custom
        # launcher gets only these; stock vLLM keeps its caches as well.
        mounts = [
            f'{state["runtime"]}/{svc["mounts"][target]}:{target}'
            for target in sorted(svc['mounts'], key=str)
        ]
        service['volumes'] = mounts if svc['command'] else [*service['volumes'], *mounts]
    # Only publish a host port when there's no gateway to front the upstream.
    # Behind LiteLLM the upstream is internal (reached by compose-network DNS at
    # :8000), and a published port would have to be unique across the live set,
    # which reintroduces the set-dependence this avoids. See render_compose.
    if host_port is not None:
        service['ports'] = [f'{host_port}:8000']
    if gpus:
        service['deploy'] = _gpu_reservation(gpus)
    if svc.get('shm_size') and not simulated:
        service['shm_size'] = str(svc['shm_size'])
    elif not simulated:
        _warn_small_shm(deployment, svc)
    if simulated:
        # A simulator downloads no weights and compiles no graphs, so the
        # caches above are dead weight -- and worse, the images ship
        # distroless and run as a non-root uid that cannot write /root, so
        # mounting them invites a permission failure for no benefit. The
        # healthcheck goes for the same reason: it shells out to `curl`,
        # which a distroless image does not contain, so it would mark a
        # perfectly healthy container unhealthy forever. Nothing depends on
        # it -- `probe_ready` gates on a real generation over HTTP, which is
        # a stronger signal and works against any image.
        service.pop('volumes', None)
        service['healthcheck'] = {'disable': True}
    return service


def _ollama_service(
    deployment: Deployment,
    gpus: list[int],
    host_port: int | None,
    images: dict[str, str],
    state: dict[str, str],
) -> dict[str, Any]:
    settings = deployment.spec.get('settings', {}) or {}
    env: dict[str, str] = {}
    if settings.get('keep_alive'):
        env['OLLAMA_KEEP_ALIVE'] = str(settings['keep_alive'])
    if settings.get('num_parallel') is not None:
        env['OLLAMA_NUM_PARALLEL'] = str(settings['num_parallel'])
    if settings.get('max_loaded_models') is not None:
        env['OLLAMA_MAX_LOADED_MODELS'] = str(settings['max_loaded_models'])
    if settings.get('context_length') is not None:
        env['OLLAMA_CONTEXT_LENGTH'] = str(settings['context_length'])
    # GPU pinning is done by the device reservation below (``device_ids``), which
    # exposes *only* those physical GPUs to the container — and the NVIDIA
    # runtime renumbers them to 0..n-1 inside it. So we must NOT also set
    # ``CUDA_VISIBLE_DEVICES`` to the host indices: pinning to host GPU 1 would
    # leave the container seeing one GPU as device 0 while CUDA_VISIBLE_DEVICES=1
    # points at nothing, and ollama silently falls back to CPU. vLLM relies on
    # the reservation alone; ollama does the same.
    service: dict[str, Any] = {
        'image': deployment.spec.get('image') or images['ollama'],
        'environment': env,
        'volumes': [f'{state["ollama"]}:/root/.ollama'],
        'restart': 'unless-stopped',
        'labels': {DEPLOYMENT_LABEL: deployment.id, ENGINE_LABEL: 'ollama'},
        'healthcheck': {
            'test': ['CMD', 'ollama', 'list'],
            'interval': '30s',
            'timeout': '10s',
            'retries': 5,
        },
    }
    # See _vllm_service: only publish a host port when there is no gateway.
    if host_port is not None:
        service['ports'] = [f'{host_port}:11434']
    if gpus:
        service['deploy'] = _gpu_reservation(gpus)
    return service


def render_compose(
    deployments: list[Deployment],
    assignments: dict[str, list[int]],
    *,
    images: dict[str, str],
    ports: dict[str, int],
    state: dict[str, str],
    litellm: bool = False,
    litellm_port: int = 14042,
    litellm_master_key: str | None = None,
    litellm_salt_key: bool = False,
    ui: bool = False,
    ui_port: int = 13000,
    reverse_proxy: bool = False,
    reverse_proxy_port: int = 80,
    reverse_proxy_config: str | None = None,
    aux_dir: str | Path | None = None,
    project: str = LEASING_PROJECT,
    catalog: Any = None,
    dynamic_routing: bool = False,
    routes: list[GatewayRoute] | None = None,
    dynamic_routes: list[GatewayRoute] | None = None,
    ui_run_as: str | None = None,
    anthropic_transport: str = 'auto',
) -> RenderedCompose:
    """Render a compose project for the placed deployments.

    Deployments absent from ``assignments`` (placement failures) are skipped. When
    ``litellm`` is set, a front-door service + config is added so every endpoint
    alias is reachable at one ``base_url``. When ``ui`` is also set, a managed
    Open WebUI is rendered in front of that gateway.

    The gateway's ``routes`` (static) or ``dynamic_routes`` are the caller's
    (:func:`~infer_stack.leasing.gateway.front_door_routes`); left out, they
    are derived from ``catalog`` and the placed deployments alone.

    The project name is baked into the file as a top-level ``name:`` so a plain
    ``docker compose -f docker-compose.yml up`` (infer-stack not involved) lands
    in the *same* project — same container names, same network — as
    ``infer-stack``'s own ``-p`` invocations. That makes "drop the tool and run
    docker yourself" a true equivalent of ``apply`` rather than a sibling
    project the tool can no longer see.
    """
    services: dict[str, Any] = {}
    service_map: dict[str, str] = {}
    # In-network upstreams Open WebUI can connect to directly when there is no
    # LiteLLM gateway (or, for Ollama, *in addition* to it — see below).
    vllm_v1_urls: list[str] = []      # OpenAI /v1 of each vLLM process
    ollama_native_urls: list[str] = []  # native Ollama API of each daemon
    unrenderable: set[str] = set()
    errors: list[str] = []
    ordered = sorted(deployments, key=lambda g: (g.created_at, g.id))
    breeze_workers = []
    breeze_deployments = [d for d in ordered if d.engine == breeze.ENGINE and d.id in assignments]
    incompatible_breeze = bool(breeze_deployments and any(
        breeze.pool_signature(d) != breeze.pool_signature(breeze_deployments[0])
        for d in breeze_deployments))
    vllm_i = 0
    ollama_i = 0
    for deployment in ordered:
        if deployment.id not in assignments:
            continue
        gpus = assignments[deployment.id]
        if deployment.engine in OPENAI_SERVER_ENGINES:
            # Unique-per-deployment names in dynamic-routing mode so same-model
            # --dedicated deployments don't collapse onto one container/GPU.
            name = openai_service_name(deployment, unique=dynamic_routing)
        elif deployment.engine == breeze.ENGINE:
            name = breeze.worker_name(deployment)
        elif deployment.engine == 'ollama':
            name = ollama_service_name(deployment)
        else:
            continue
        # Two live deployments can map to one service name (same served name in
        # static-superset mode — e.g. same-model --dedicated — or two Ollama
        # deployments on one host with different structural settings). Writing
        # both would silently drop the earlier one: its container never exists,
        # observe() never sees it, and its probes fail until lease timeout with
        # no error anywhere. The oldest deployment keeps the name; later ones
        # are excluded and reported like placement failures.
        if name in services:
            unrenderable.add(deployment.id)
            errors.append(
                f'{deployment.id}: compose service name {name!r} is already '
                f'used by deployment {service_map[name]} — simultaneously '
                'live deployments must have distinct served names '
                '(use dynamic routing for same-model dedicated deployments)'
            )
            continue
        # Host ports are published ONLY when there is no LiteLLM gateway. Behind
        # the gateway every upstream is reached by compose-network DNS, so a host
        # port is unnecessary — and harmful: it was assigned by position in the
        # live set (BASE + i), so adding/removing any deployment renumbered the
        # survivors' ports, which changed their service definitions and made
        # `docker compose up -d` recreate unrelated, in-flight containers (a blip
        # that killed readiness mid-request). Omitting it makes each upstream's
        # rendered service depend only on the deployment itself -> no churn, the
        # same no-blip property the static gateway config already has.
        if deployment.engine == breeze.ENGINE:
            if incompatible_breeze or len(gpus) != 1:
                unrenderable.add(deployment.id)
                errors.append(f'{deployment.id}: Breeze pool requires identical runtime/model settings and one GPU per worker')
                continue
            services[name] = breeze.worker_service(deployment, gpus)
            breeze_workers.append((name, gpus[0]))
        elif deployment.engine in OPENAI_SERVER_ENGINES:
            port = None if litellm else VLLM_HOST_PORT_BASE + vllm_i
            vllm_i += 0 if litellm else 1
            services[name] = _vllm_service(deployment, gpus, port, images, state)
            vllm_v1_urls.append(f'http://{name}:{VLLM_CONTAINER_PORT}/v1')
        else:
            base = ports.get('ollama', DEFAULT_PORTS['ollama'])
            port = None if litellm else base + ollama_i
            ollama_i += 0 if litellm else 1
            services[name] = _ollama_service(deployment, gpus, port, images, state)
            ollama_native_urls.append(f'http://{name}:{OLLAMA_CONTAINER_PORT}')
        service_map[name] = deployment.id

    if breeze_workers:
        services[breeze.GATEWAY] = breeze.gateway_service(
            breeze_workers, (state or {}).get('runtime') or default_state_paths()['runtime'],
            breeze_deployments[0].spec['runtime'])

    if routes is None and dynamic_routes is None:
        routes, dynamic_routes = front_door_routes(
            deployments, assignments, catalog=catalog, dynamic=dynamic_routing)
    front = render_front_door(
        routes or [],
        vllm_v1_urls=vllm_v1_urls, ollama_native_urls=ollama_native_urls,
        images=images, state=state,
        litellm=litellm, litellm_port=litellm_port,
        litellm_master_key=litellm_master_key, litellm_salt_key=litellm_salt_key,
        ui=ui, ui_port=ui_port,
        reverse_proxy=reverse_proxy, reverse_proxy_port=reverse_proxy_port,
        reverse_proxy_config=reverse_proxy_config, aux_dir=aux_dir,
        dynamic_routing=dynamic_routing, dynamic_routes=dynamic_routes,
        ui_run_as=ui_run_as, anthropic_transport=anthropic_transport,
    )
    services.update(front.services)
    litellm_config = front.litellm_config
    nginx_config = front.nginx_config
    litellm_routes = front.litellm_routes

    for name, svc in services.items():
        svc.setdefault('labels', {})[SERVICE_LABEL] = name

    return RenderedCompose(
        compose={'name': project, 'services': services},
        services=service_map,
        litellm_config=litellm_config,
        nginx_config=nginx_config,
        litellm_routes=litellm_routes,
        unrenderable=unrenderable,
        errors=errors,
    )


#: Wall-clock bounds for Docker commands, by kind (seconds). Controller
#: operations run these under a host-wide lock, so none may be unbounded.
#: Generous for now: ``up`` may still pull images. Tune from host measurements.
DOCKER_TIMEOUT_QUERY = 60.0        # ps, inspect, version, images
DOCKER_TIMEOUT_LIFECYCLE = 300.0   # stop, rm, start, unpause, exec
DOCKER_TIMEOUT_CONVERGE = 1800.0   # compose up / down
DOCKER_TIMEOUT_PULL = 3600.0       # pull, manifest inspect, in-container model pulls
DOCKER_TIMEOUT_BUILD = 7200.0      # cold native CUDA image compilation



def _docker_timeout(args: list[str]) -> float:
    """Pick the time bound for one ``docker`` invocation from its arguments.

    Example:
        >>> _docker_timeout(['docker', 'inspect', 'abc'])
        60.0
        >>> _docker_timeout(['docker', 'compose', '-p', 'x', '-f', 'y', 'up', '-d'])
        1800.0
        >>> _docker_timeout(['docker', 'compose', '-p', 'x', 'exec', '-T', 's', 'ollama', 'pull', 't'])
        3600.0
    """
    words = set(args[1:])
    if 'build' in words:
        return DOCKER_TIMEOUT_BUILD
    if 'pull' in words or 'manifest' in words:
        return DOCKER_TIMEOUT_PULL
    if 'up' in words or 'down' in words:
        return DOCKER_TIMEOUT_CONVERGE
    if words & {'stop', 'rm', 'start', 'unpause', 'exec', 'kill'}:
        return DOCKER_TIMEOUT_LIFECYCLE
    return DOCKER_TIMEOUT_QUERY


#: Caller environment variables Docker commands may inherit. Everything else,
#: notably ``HF_TOKEN`` and ``DOCKER_HOST``, is dropped: a variable exported in
#: one caller's shell must not change what Compose interpolates
#: (``${HF_TOKEN:-}`` would otherwise override the managed ``.env``) or which
#: daemon a recovery talks to. ``DOCKER_CONTEXT`` is then forced to
#: ``default``, because ``$HOME/.docker/config.json`` can select another.
DOCKER_ENV_ALLOWLIST = (
    'PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'TMPDIR',
    'XDG_RUNTIME_DIR', 'TERM',
)


def docker_environment(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The explicit process environment for every Docker command infer-stack runs.

    Example:
        >>> env = docker_environment({'PATH': '/bin', 'HF_TOKEN': 'x', 'DOCKER_HOST': 'tcp://y',
        ...                           'DOCKER_CONTEXT': 'remote'})
        >>> env
        {'PATH': '/bin', 'DOCKER_CONTEXT': 'default'}
    """
    import os

    source = os.environ if environ is None else environ
    env = {k: source[k] for k in DOCKER_ENV_ALLOWLIST if k in source}
    env['DOCKER_CONTEXT'] = 'default'
    return env


#: Read-only docker queries in flight (ps, inspect, ...). A long-running
#: process that is exiting (the TUI) kills these rather than wait for them;
#: nothing that changes state is ever in this set.
_RUNNING_QUERIES: set = set()


_READ_VERBS = frozenset({'ps', 'inspect', 'logs', 'version', 'images', 'ls',
                         'info', 'port', 'top', 'config'})
_MUTATING_VERBS = frozenset({'up', 'down', 'rm', 'create', 'pull', 'run', 'exec',
                             'start', 'stop', 'kill', 'pause', 'unpause', 'connect',
                             'disconnect', 'prune', 'build', 'push', 'tag', 'restart'})


def _read_only(args: list[str]) -> bool:
    """A docker command that only reads state, and so is safe to abandon.

    Example:
        >>> _read_only(['docker', 'compose', '-p', 'x', 'ps', '--format', 'json'])
        True
        >>> _read_only(['docker', 'network', 'create', 'n'])
        False
    """
    words = set(args)
    return bool(words & _READ_VERBS) and not words & _MUTATING_VERBS


def cancel_running_queries() -> int:
    """Kill every in-flight read-only docker query; how many were killed.

    For a process that is exiting: its background refresh would otherwise
    hold the exit until ``docker compose ps`` returns (measured 0.66 s on the
    guest, more on a loaded host). Mutations (up, rm, pull) are never killed.
    """
    import os
    import signal

    killed = 0
    for proc in list(_RUNNING_QUERIES):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            killed += 1
        except (ProcessLookupError, PermissionError):
            pass
    return killed


def _default_docker_run(
    args: list[str], *, timeout: float | None = None,
    stderr_lines: Callable[[str], None] | None = None,
    stdout_lines: Callable[[str], None] | None = None,
) -> str:
    """Run a docker command and return stdout, bounded in wall-clock time.

    Same contract as ``subprocess.check_output(args, text=True)`` -- stdout is
    returned, stderr is inherited, a non-zero exit raises ``CalledProcessError``
    -- plus a time bound. The command runs in its own process group so that, on
    timeout, the whole group (``docker compose`` spawns children) is killed and
    :class:`~infer_stack.leasing.backend.BackendTimeout` is raised.
    """
    import os
    import signal
    import subprocess

    from .backend import BackendTimeout

    bound = _docker_timeout(args) if timeout is None else timeout
    # With no stderr handler, stderr still reaches the terminal as it is
    # written (docker's progress), through a pipe of our own so its last lines
    # can also go into the error: "port is already allocated" belongs in the
    # message, not only scrolled past above it.
    # Always drain stderr concurrently, including when a TUI callback is
    # supplied. Native image compilation can produce a large stderr stream;
    # do not buffer it until completion or deadlock against the stdout reader.
    tee = _StderrTee(on_line=stderr_lines)
    proc = subprocess.Popen(
        args, stdout=subprocess.PIPE, text=True, start_new_session=True,
        env=docker_environment(),
        stderr=tee.write_end,
    )
    tee.start()
    query = _read_only(args)
    if query:
        _RUNNING_QUERIES.add(proc)
    def kill_group():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()

    try:
        if stdout_lines is None:
            out, err = proc.communicate(timeout=bound)
        else:
            out, err = _communicate_streaming(proc, bound, stdout_lines)
    except subprocess.TimeoutExpired:
        kill_group()
        raise BackendTimeout(
            f'{" ".join(args)} did not finish within {bound:g}s and was killed; '
            'runtime state is unknown until observed again'
        ) from None
    except BaseException:
        # Ctrl-C reaches only our process group; the command runs in its own
        # session, so without this it would keep running unattended.
        kill_group()
        raise
    finally:
        if query:
            _RUNNING_QUERIES.discard(proc)
    err = tee.finish()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, args, output=out, stderr=err)
    return out


class _StderrTee:
    """A child's stderr, echoed to ours as it arrives, with its last lines kept."""

    def __init__(self, keep: int = 20, on_line=None):
        import collections
        import os

        self._read_end, self.write_end = os.pipe()
        self._tail: collections.deque = collections.deque(maxlen=keep)
        self._thread = None
        self._on_line = on_line

    def start(self) -> None:
        import os
        import threading

        os.close(self.write_end)            # the child holds its copy

        def pump():
            import sys

            with os.fdopen(self._read_end, 'r', errors='replace') as stream:
                for line in stream:
                    self._tail.append(line)
                    try:
                        if self._on_line is None:
                            sys.stderr.write(line)
                            sys.stderr.flush()
                        elif line.strip():
                            self._on_line(line.rstrip())
                    except Exception:  # noqa: BLE001 - never fail the command
                        pass

        self._thread = threading.Thread(target=pump, daemon=True)
        self._thread.start()

    def finish(self) -> str:
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return ''.join(self._tail)


def _communicate_streaming(proc, bound: float, on_line) -> tuple[str, str | None]:
    """``proc.communicate(timeout=bound)``, handing each stdout line to ``on_line``.

    The callback runs on a reader thread and must not raise; a progress
    report that fails is not a reason to fail the command.
    """
    import threading

    lines: list[str] = []

    def read():
        for line in proc.stdout:
            lines.append(line)
            try:
                on_line(line.rstrip('\n'))
            except Exception:  # noqa: BLE001
                pass

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    proc.wait(timeout=bound)
    reader.join(timeout=5.0)
    if not reader.is_alive():
        proc.stdout.close()
    err = proc.stderr.read() if proc.stderr is not None else None
    return ''.join(lines), err


class PullProgress:
    """Turn non-TTY ``docker pull`` output into "N of M layers, X of Y GB".

    A pull that is not on a terminal prints one line per layer event
    (``<id>: Pulling fs layer`` ... ``Download complete`` ... ``Pull
    complete``) and no byte counts. Sizes come from the registry manifest,
    keyed by the same 12-character digest prefix the pull prints; without
    them the report is layers only.

    Example:
        >>> p = PullProgress('img', {'aaaaaaaaaaaa': 2 * 10**9, 'bbbbbbbbbbbb': 10**9})
        >>> p.feed('aaaaaaaaaaaa: Pulling fs layer')
        >>> p.feed('bbbbbbbbbbbb: Already exists')
        'pulling img: 1 of 2 layers downloaded, 1.0 GB of 3.0 GB'
        >>> p.feed('cccccccccccc: Download complete')   # not in the manifest: ignored
        >>> p.feed('aaaaaaaaaaaa: Download complete')
        'pulling img: 2 of 2 layers downloaded, 3.0 GB of 3.0 GB'
    """

    _DONE = ('Download complete', 'Pull complete', 'Already exists')

    def __init__(self, image: str, sizes: dict[str, int] | None = None):
        self.image = image
        self.sizes = dict(sizes or {})
        self.layers: set[str] = set(self.sizes)
        self.downloaded: set[str] = set()

    def feed(self, line: str) -> str | None:
        """A new report when a layer finished downloading, else ``None``."""
        layer, sep, event = line.partition(': ')
        if not sep or len(layer) != 12 or any(c not in '0123456789abcdef' for c in layer):
            return None
        if self.sizes and layer not in self.sizes:
            return None             # an attestation blob, not an image layer
        self.layers.add(layer)
        if event.strip() in self._DONE and layer not in self.downloaded:
            self.downloaded.add(layer)
            return self.report()
        return None

    def report(self) -> str:
        text = (f'pulling {self.image}: {len(self.downloaded)} of '
                f'{len(self.layers)} layers downloaded')
        if self.sizes:
            done = sum(self.sizes.get(layer, 0) for layer in self.downloaded)
            text += f', {_size(done)} of {_size(sum(self.sizes.values()))}'
        return text


def _size(n: int) -> str:
    return f'{n / 1e9:.1f} GB' if n >= 1e9 else f'{n / 1e6:.0f} MB'


def _parse_ps(out: str) -> set[str]:
    """Parse running service names from ``docker compose ps --format json``.

    Handles both a JSON array and newline-delimited JSON objects.
    """
    out = (out or '').strip()
    if not out:
        return set()
    rows: list[dict[str, Any]] = []
    try:
        data = json.loads(out)
        rows = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    running: set[str] = set()
    for row in rows:
        if str(row.get('State', '')).lower().startswith('running'):
            name = row.get('Service') or row.get('Name')
            if name:
                running.add(str(name))
    return running


class ComposeBackend(ConvergeScaffold):
    """Single-host docker compose backend (converge-style).

    Driven by the controller's ``converge`` path. ``run`` / ``http_get`` are the
    injected docker/HTTP seams; defaults shell out to ``docker compose`` and
    ``requests``. State-dir plumbing (atomic writes, the converge lock, the
    sidecar, diff-confirm) comes from :class:`ConvergeScaffold`.
    """

    _approve_title = 'infer-stack will update the compose project'
    _state_noun = 'compose project'

    def __init__(
        self,
        *,
        state_dir: str | Path,
        inventory: dict[str, Any] | None = None,
        run: Callable[..., str] | None = None,
        http: Any = None,
        images: dict[str, str] | None = None,
        ports: dict[str, int] | None = None,
        state: dict[str, str] | None = None,
        allowed_gpus: list[int] | None = None,
        reserved: list[int] | tuple[int, ...] = (),
        project: str = LEASING_PROJECT,
        skip_display: bool = False,
        litellm: bool = True,
        anthropic_transport: str = 'auto',
        ui: bool = True,
        reverse_proxy: bool = False,
        reverse_proxy_port: int = 80,
        reverse_proxy_config: str | None = None,
        assume_yes: bool = True,
        catalog: Any = None,
        dynamic_routing: bool = False,
        require_generation: bool | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.state_dir = Path(state_dir)
        # Constructing a backend must not touch the filesystem fatally. `doctor`
        # builds one before it runs a single check, so an unwritable state dir
        # used to kill the very command whose job is to say "the state dir is
        # unwritable" -- the preflight required the thing it was preflighting.
        # Record the failure instead and let doctor() report it; anything that
        # actually writes calls _ensure_state_dir() and gets a real error.
        self._state_dir_error: str | None = None
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        except OSError as ex:
            self._state_dir_error = str(ex)
        # None => detect lazily on first use (see the `inventory` property):
        # startup paths (notably the TUI) must never wait on nvidia-smi
        # before the first frame.
        self._inventory = inventory
        self.run = run or _default_docker_run
        # The front door: gateway settings, keys, routes. Created before the
        # settings below, which are stored on it.
        self.gateway = Gateway(
            self.state_dir,
            ports={**DEFAULT_PORTS, **(ports or {})},
            litellm=litellm, ui=ui, reverse_proxy=reverse_proxy,
            reverse_proxy_port=reverse_proxy_port, dynamic_routing=dynamic_routing,
            http=http, sleep=sleep, clock=clock,
        )
        # Called with a one-line message during long steps (image pulls); the
        # TUI sets it. Always also logged.
        self.progress: Callable[[str], None] | None = None
        anthropic_transport_env(anthropic_transport)  # validate before freezing
        self.anthropic_transport = anthropic_transport
        self.images = {**PINNED_IMAGES, **(images or {})}
        # Merge over the defaults (not replace) so a caller-supplied partial
        # state dict — tests, embedders — still resolves every cache-mount key.
        self.state = {**default_state_paths(), **(state or {})}
        self.allowed_gpus = allowed_gpus
        self.reserved = tuple(reserved)
        self.project = project
        self.skip_display = skip_display
        self.reverse_proxy_config = reverse_proxy_config
        # Set by use_profile(): the published proxy config content.
        self._profile_proxy_text: str | None = None
        self.assume_yes = assume_yes
        # Optional catalog: when present, the LiteLLM gateway is rendered with a
        # static superset route table (one route per catalog endpoint) so the
        # gateway is never recreated as models come and go. See render_compose.
        self.catalog = catalog
        # Compatibility only.  Readiness has required a real generation since
        # the controller made that invariant unconditional; keep accepting the
        # old constructor keyword so embedders do not break, but do not store a
        # second policy knob that cannot affect behavior.
        _ = require_generation
        # Dynamic routing: manage the gateway's routes live via the admin API
        # against a Postgres-backed model store, instead of a static config file.
        # Gives each deployment its own upstream (so same-model --dedicated
        # deployments land on distinct GPUs) with no gateway recreation/blip.
        self.last_errors: list[str] = []
        self.last_unplaced: set[str] = set()  # desired deployment ids placement skipped
        self.last_assignments: dict[str, list[int]] = {}  # deployment id -> GPU ids
        self._pulled: set[str] = set()  # (deployment:tag) pulled this process
        # VRAM facts (docs/planning/vram-aware-placement.md Phase 3): the
        # measured-requirement overlay + a per-process cache of weight-bytes
        # floors from the local HF hub cache.
        from .vram import Measurements

        self.measurements = Measurements(self.state_dir / 'measurements.json')
        self._floor_cache: dict[str, float | None] = {}

    @property
    def inventory(self) -> dict[str, Any]:
        """GPU inventory, detected lazily on first use.

        Startup paths (notably the TUI) construct the backend with
        ``inventory=None`` so nothing waits on the nvidia-smi subprocess before
        the first frame; the first placement (``plan``/``converge``) pays the
        detection instead — off the UI thread when driven from the TUI's
        workers. Tests and callers that pass an explicit inventory are
        unaffected.
        """
        if self._inventory is None:
            from ..hardware import detect_inventory

            self._inventory = detect_inventory()
        return self._inventory

    @inventory.setter
    def inventory(self, value: dict[str, Any] | None) -> None:
        self._inventory = value

    @property
    def compose_file(self) -> Path:
        return self.state_dir / COMPOSE_FILENAME

    #: The file a render writes, whatever the backend (``status`` shows it).
    rendered_file = compose_file

    #: Its engines are containers on this host.
    runs_engines = True

    def compose_project(self):
        """The Compose project on this host: this one."""
        return self

    def front_door(self) -> Gateway:
        """The gateway is the front-door authority; Compose only realizes it."""
        return self.gateway

    def compose_argv(self) -> list[str]:
        """``docker compose [--env-file ...] -p <project> -f <file>``: the one base.

        The managed ``.env`` beside the compose file resolves the master key
        and the other managed secrets; docker compose's own ``.env`` discovery
        keys off the caller's working directory, so it is passed explicitly,
        and only when present (a missing ``--env-file`` is a hard error).
        """
        cmd = ['docker', 'compose']
        if self.gateway._env_path.exists():
            cmd += ['--env-file', str(self.gateway._env_path)]
        return [*cmd, '-p', self.project, '-f', str(self.compose_file)]

    # -- the front door (leasing.gateway) ------------------------------------
    # Settings the gateway owns. Kept as attributes of the backend because
    # profiles and callers set them here; they are stored in one place.

    @property
    def http(self) -> Any:
        return self.gateway.http

    @http.setter
    def http(self, value: Any) -> None:
        self.gateway.http = value

    @property
    def _clock(self) -> Callable[[], float]:
        return self.gateway._clock

    @_clock.setter
    def _clock(self, value: Callable[[], float]) -> None:
        self.gateway._clock = value

    @property
    def _sleep(self) -> Callable[[float], None]:
        return self.gateway._sleep

    @_sleep.setter
    def _sleep(self, value: Callable[[float], None]) -> None:
        self.gateway._sleep = value

    @property
    def litellm(self) -> bool:
        return self.gateway.litellm

    @litellm.setter
    def litellm(self, value: bool) -> None:
        self.gateway.litellm = value

    @property
    def ui(self) -> bool:
        return self.gateway.ui

    @ui.setter
    def ui(self, value: bool) -> None:
        self.gateway.ui = value

    @property
    def dynamic_routing(self) -> bool:
        return self.gateway.dynamic_routing

    @dynamic_routing.setter
    def dynamic_routing(self, value: bool) -> None:
        self.gateway.dynamic_routing = value

    @property
    def reverse_proxy(self) -> bool:
        return self.gateway.reverse_proxy

    @reverse_proxy.setter
    def reverse_proxy(self, value: bool) -> None:
        self.gateway.reverse_proxy = value

    @property
    def reverse_proxy_port(self) -> int:
        return self.gateway.reverse_proxy_port

    @reverse_proxy_port.setter
    def reverse_proxy_port(self, value: int) -> None:
        self.gateway.reverse_proxy_port = value

    @property
    def ports(self) -> dict[str, int]:
        return self.gateway.ports

    @ports.setter
    def ports(self, value: dict[str, int]) -> None:
        self.gateway.ports = value

    @property
    def litellm_port(self) -> int:
        return self.gateway.litellm_port

    @property
    def ui_port(self) -> int:
        return self.gateway.ui_port

    def connection_info(self):
        """Where a client reaches these endpoints: the front door."""
        return self.gateway.connection_info()

    def request_names(self, endpoints: list[str]) -> dict[str, str]:
        """Behind LiteLLM a client sends the alias; without it, the served name."""
        return {ep: ep for ep in endpoints} if self.litellm else {}

    @property
    def _state_file(self) -> Path:
        return self.state_dir / STATE_FILENAME

    def _ensure_state_dir(self) -> None:
        """Raise a legible error if the state dir could not be created.

        The constructor records rather than raises (see ``__init__``), so the
        failure has to resurface at the first real write instead of turning
        into a confusing downstream error about a missing compose file.
        """
        if self._state_dir_error is None:
            return
        raise RuntimeError(
            f'infer-stack state dir is not usable: {self._state_dir_error}\n'
            f'  path: {self.state_dir}\n'
            '  Run `infer-stack doctor` for the full preflight, and check '
            'that the data dir from `infer-stack paths` is writable by you.'
        )

    # -- preflight -----------------------------------------------------------

    def doctor(self) -> list[tuple[str, bool, str]]:
        """Preflight everything ``acquire`` needs: ``(check, ok, detail)`` rows.

        Checked cheaply and in dependency order so a fresh host fails as a
        checklist instead of a mid-converge traceback, and — critically —
        *before* anything is placed or any lease is recorded. Never raises.

        The image check is the one that earns its keep. A converge brings up
        every enabled service at once, so an unpullable image belonging to a
        service that has nothing to do with serving (the Open WebUI frontend,
        say) aborts a model lease *after* placement has already succeeded, and
        the ledger is left describing containers that do not exist. Resolving
        the tags first turns that into one line here.
        """
        checks: list[tuple[str, bool, str]] = []

        # 1. State dir. Everything else writes here, so it comes first.
        if self._state_dir_error is None:
            probe = self.state_dir / '.doctor-write-probe'
            try:
                probe.touch()
                probe.unlink()
                checks.append(('state dir writable', True, str(self.state_dir)))
            except OSError as ex:
                checks.append((
                    'state dir writable', False,
                    f'{self.state_dir}: {ex} — chown/chgrp it to you; on a '
                    'shared box use a group with the setgid bit so the ledger '
                    'stays shared (that is how concurrent runs avoid placing '
                    'two models on one GPU)',
                ))
        else:
            checks.append((
                'state dir writable', False,
                f'{self.state_dir}: {self._state_dir_error} — create it and '
                'make it writable by you',
            ))

        # 2. Docker daemon, then compose. No point checking images without them.
        try:
            ver = self.run(['docker', 'version', '--format', '{{.Server.Version}}']).strip()
            checks.append(('docker daemon reachable', True, f'server {ver}'))
        except Exception as ex:  # noqa: BLE001 - report, don't raise
            checks.append((
                'docker daemon reachable', False,
                f'{ex} — is dockerd running, and are you in the docker group? '
                '(a fresh group membership needs a new login session)',
            ))
            return checks

        try:
            cver = self.run(['docker', 'compose', 'version', '--short']).strip()
            checks.append(('docker compose available', True, f'v{cver}'))
        except Exception as ex:  # noqa: BLE001
            checks.append((
                'docker compose available', False,
                f'{ex} — the compose v2 plugin is required (docker-compose v1 '
                'is not enough)',
            ))
            return checks

        # 3. Every image this configuration would actually bring up. Checking
        #    the full PINNED_IMAGES set would fail on services that are off.
        # A gateway-only project (kubeai's) runs no engine here.
        wanted: dict[str, str] = ({} if self.fronts_elsewhere
                                  else {'vllm': self.images['vllm']})
        if self.litellm:
            wanted['litellm'] = self.images['litellm']
            if self.dynamic_routing:
                wanted['postgres'] = self.images['postgres']
        if self.ui:
            wanted['open_webui'] = self.images['open_webui']
        if self.reverse_proxy:
            wanted['nginx'] = self.images['nginx']

        for role, image in sorted(wanted.items()):
            try:
                # `images -q` prints the id or nothing and always exits 0.
                # `image inspect` would work too but writes "No such image" to
                # stderr, which is alarming noise in a preflight that is about
                # to report the same fact calmly.
                if self.run(['docker', 'images', '-q', image]).strip():
                    checks.append((f'image {role}', True, f'{image} (local)'))
                    continue
            except Exception:  # noqa: BLE001 - fall through to the remote check
                pass
            try:
                self.run(['docker', 'manifest', 'inspect', image])
                checks.append((f'image {role}', True, f'{image} (pullable)'))
            except Exception as ex:  # noqa: BLE001
                hint = 'not present locally and could not be resolved'
                if 'denied' in str(ex).lower():
                    # A public image answering `denied` almost always means a
                    # stale credential is being sent: docker will not fall back
                    # to anonymous once it has an auth entry for the registry.
                    registry = image.split('/')[0]
                    hint += (
                        f' — `denied` on a public image usually means a stale '
                        f'credential; try `docker logout {registry}`'
                    )
                checks.append((f'image {role}', False, f'{image}: {hint}'))

        # 4. GPUs. Last because a CPU-only stack is legitimate (mock endpoints,
        #    the null backend), so this is informational rather than fatal.
        #    Not for a gateway-only project: its engines are elsewhere.
        if self.fronts_elsewhere:
            return checks
        try:
            gpus = self.inventory.get('gpus') or []
            if gpus:
                checks.append(('GPUs visible', True, f'{len(gpus)} device(s)'))
            else:
                checks.append((
                    'GPUs visible', True,
                    'none detected — fine for mock/simulator endpoints, but a '
                    'real vLLM endpoint will not place',
                ))
        except Exception as ex:  # noqa: BLE001
            checks.append(('GPUs visible', False, f'inventory failed: {ex}'))

        return checks

    def _compose(self, args: list[str]) -> str:
        self._ensure_state_dir()
        return self.run([*self.compose_argv(), *args])

    def plan(self, desired: list[Deployment], placement=None):
        """Compute GPU placement for ``desired`` without writing or applying.

        Read-only and side-effect free: it honors the persisted pins, so the
        result reflects where deployments are (for running ones) or *would* be (for
        not-yet-started ones) placed. ``leases`` uses it to show actual/slated
        GPUs; ``converge`` uses it as the first step of render.
        """
        pinned = self._load_sidecar().get('assignments', {})
        desired = list(desired)
        self._enrich_placement(desired)
        keywords: dict[str, Any] = {}
        if placement is not None:
            # Admission mode: committed allocations and residency decide; the
            # sidecar's pins only keep unresolved LIVE deployments stable.
            keywords = dict(
                required_ids=set(placement.required_ids),
                hard=dict(placement.hard),
                optional_hints=dict(placement.optional_hints),
            )
        result = plan_placement(
            desired,
            self.inventory,
            allowed_gpus=self.allowed_gpus,
            reserved=self.reserved,
            pinned=pinned,
            skip_display=self.skip_display,
            **keywords,
        )
        for deployment in desired:
            constraints = deployment.spec.get('placement') or {}
            if constraints.get('node') or constraints.get('pool'):
                result.assignments.pop(deployment.id, None)
                result.errors.append(f'{deployment.id}: node/pool placement requires the Kubernetes backend')
            from .serving_policy import identity
            if identity(deployment.spec.get('runtime') or {}):
                result.assignments.pop(deployment.id, None)
                result.errors.append(f'{deployment.id}: replica/autoscaling policy requires the Kubernetes backend')
        return result

    def preview(self, desired: list[Deployment], placement=None, *, approve: bool = False):
        """Place and render ``desired`` exactly as :meth:`converge` would; write nothing.

        Returns ``(plan, rendered)``. Admission uses it to decide, before any
        commit, whether a candidate lease is placeable **and** renderable. With
        ``approve``, the operator is shown the resulting diff now (raising
        :class:`ConvergeAborted` on decline); the render that follows the commit
        then does not ask again as long as it produces the same files.
        """
        with self.gateway.staging_secrets():       # a preview writes nothing
            docs = self._render_documents(list(desired), placement)
        self._preview_approval(docs['planned'], approve=approve)
        return docs['plan'], docs['rendered']

    def _render_documents(self, desired: list[Deployment], placement) -> dict[str, Any]:
        """Placement, render, generated files and fingerprints, in memory."""
        plan = self.plan(desired, placement)
        if self.litellm and self.dynamic_routing:
            # The DB secret must exist before rendering, so docker compose
            # --env-file can interpolate ${LITELLM_DB_PASSWORD} at apply time.
            self.gateway.db_password()
        ui_run_as = None
        if self.ui:
            from .gateway import open_webui_run_as

            self.gateway.webui_secret()         # interpolated at apply, likewise
            ui_run_as, why = open_webui_run_as(self.state['open_webui'])
            if ui_run_as is None and not getattr(self, '_ui_root_noted', False):
                from .._log import logger

                self._ui_root_noted = True
                logger.info('Open WebUI runs as root: {}', why)
        routes, dynamic_routes = self._front_door_routes(desired, plan.assignments)
        if self.litellm:
            # Before any approval or apply, whichever command is publishing.
            self.gateway.require_route_keys([*routes, *dynamic_routes])
        rendered = render_compose(
            desired, plan.assignments, images=self.images, ports=self.ports,
            state=self.state, litellm=self.litellm, litellm_port=self.litellm_port,
            litellm_master_key=self.gateway.master_key() if self.litellm else None,
            litellm_salt_key=SALT_KEY_ENV in parse_env_file(self.gateway._env_path),
            ui=self.ui, ui_port=self.ui_port, reverse_proxy=self.reverse_proxy,
            reverse_proxy_port=self.reverse_proxy_port,
            reverse_proxy_config=self.reverse_proxy_config, aux_dir=self.state_dir,
            project=self.project, catalog=self.catalog,
            dynamic_routing=self.dynamic_routing, routes=routes,
            dynamic_routes=dynamic_routes, ui_run_as=ui_run_as,
            anthropic_transport=self.anthropic_transport,
        )
        addresses = None
        if self.network is not None:
            from .network import allocate, stamp_network

            addresses = allocate(self.network['subnet'], self.network['addresses'],
                                 (rendered.compose.get('services') or {}).keys())
            stamp_network(rendered.compose, self.network['subnet'], addresses)
        planned: dict[Path, str] = {}
        if (
            self.reverse_proxy
            and self._profile_proxy_text is not None
            and self.reverse_proxy_config is not None
        ):
            planned[Path(self.reverse_proxy_config)] = self._profile_proxy_text
        if rendered.litellm_config is not None:
            planned[self.state_dir / LITELLM_CONFIG_FILENAME] = rendered.litellm_config
        if rendered.nginx_config is not None:
            planned[self.state_dir / NGINX_CONFIG_FILENAME] = rendered.nginx_config
        if rendered.litellm_routes is not None:
            planned[self.gateway._routes_file] = json.dumps(rendered.litellm_routes, indent=2)
        fingerprints = stamp_fingerprints(
            rendered.compose, files=planned, env_values=self.gateway.managed_env(),
        )
        planned[self.compose_file] = yaml.safe_dump(rendered.compose, sort_keys=False)
        return {'plan': plan, 'rendered': rendered, 'planned': planned,
                'fingerprints': fingerprints, 'addresses': addresses,
                'remember': self._remembered_rows(desired, plan.assignments)}

    #: Stable addressing (plan step P7), set by the controller once
    #: `network migrate` has run: ``{'subnet': ..., 'addresses': {service: ip}}``.
    network: dict[str, Any] | None = None
    #: Called with the full address table after an approved render, to persist
    #: newly allocated addresses (append-only).
    on_addresses: Any = None

    def pull_images(self, images) -> list[str]:
        """Prepare ``images``; ``config publish`` passes :func:`profile_images`."""
        from .._log import logger
        from ..runtime_images import IMAGE_RECIPES

        for image in sorted(set(images)):
            if image in IMAGE_RECIPES:
                self._pull_missing([image])
            else:
                logger.info('docker pull {}', image)
                self.run(['docker', 'pull', image])
        return sorted(set(images))

    def plan_on_idle_host(self, desired: list[Deployment]):
        """Placement for ``desired`` alone, as if nothing else were running.

        The question this answers is "could this request EVER be satisfied
        here", separate from "is there room right now". Same planner, same
        inventory and allow-list; the difference from :meth:`plan` is which
        pins survive, and that the caller passes only the deployments it is
        asking about. So an unplaced result means the host cannot serve the
        request at all, not that it is busy.

        "Idle" means *free of everything unrelated to this request*, not
        *empty*. Pins are kept for the requested deployments and dropped for
        everything else:

        * An unrelated deployment's pin is contention — precisely what the
          check exists to see past — so it goes.
        * A requested deployment that is ALREADY placed keeps its GPU. Under
          Slurm that GPU may sit outside this call's ``allowed_gpus``: a shared
          extractor another job started is reusable exactly as it is (see
          ``docs/slurm-compatibility.md``, and ``pin_pool_set`` in
          :func:`~infer_stack.leasing.placement.plan_placement`, which
          validates pins against the whole host). Dropping that pin would force
          the extractor back inside our own slice and count it against our
          budget, rejecting a lease that is merely waiting for a GPU to free.

        The distinction matters because the two failures look identical while
        waiting: an admission queue that waits out its timeout for capacity
        that could never exist is indistinguishable, from the outside, from one
        waiting on a GPU that is about to free.
        """
        desired = list(desired)
        requested = {deployment.id for deployment in desired}
        pinned = {
            gid: gpus
            for gid, gpus in self._load_sidecar().get('assignments', {}).items()
            if gid in requested
        }
        self._enrich_placement(desired)
        return plan_placement(
            desired,
            self.inventory,
            allowed_gpus=self.allowed_gpus,
            reserved=self.reserved,
            pinned=pinned,
            skip_display=self.skip_display,
        )

    def _enrich_placement(self, desired: list[Deployment]) -> None:
        """Attach VRAM facts to vLLM deployments before planning (in-memory).

        Resolution order (docs/planning/vram-aware-placement.md §3):
        a catalog-declared ``min_vram_gib`` wins; else a recorded measurement
        from the overlay fills it; the weight-bytes floor rides alongside
        (``max(declared-or-measured, floor)`` is applied by the planner, and
        a floor-only deployment keeps legacy index-order selection). Purely
        best-effort and never persisted — a missing overlay or an
        un-downloaded model just means placement runs exactly as before.
        """
        from .vram import measurement_key_for_spec, weight_floor_gib

        for deployment in desired:
            if deployment.engine not in OPENAI_SERVER_ENGINES:
                continue
            try:
                spec = deployment.spec
                placement = dict(spec.get('placement') or {})
                if not placement.get('min_vram_gib'):
                    measured = self.measurements.get_min_vram_gib(
                        measurement_key_for_spec(spec)
                    )
                    if measured:
                        placement['min_vram_gib'] = measured
                        placement['min_vram_source'] = 'measured'
                if placement.get('weight_floor', True) and not placement.get('floor_vram_gib'):
                    model_id = spec.get('hf_model_id') or ''
                    if model_id not in self._floor_cache:
                        self._floor_cache[model_id] = weight_floor_gib(
                            model_id, self.state.get('hf_cache')
                        )
                    floor = self._floor_cache[model_id]
                    if floor:
                        placement['floor_vram_gib'] = floor
                if placement:
                    spec['placement'] = placement
            except Exception:
                continue  # enrichment must never block placement

    def startup_failure(self, deployment: Deployment) -> str | None:
        """Diagnose an engine that cannot start, or ``None`` if it may still load.

        ``restart: unless-stopped`` makes a container that exits immediately
        restart forever, and the lenient ``observe()`` only counts *running*
        services -- so a model that can never start looks exactly like one that
        is still loading, and an acquire waits out its whole timeout holding a
        GPU. Docker's bookkeeping says a container crashed; its LOG says whether
        another attempt could ever work (:func:`classify_engine_log`):

        * an unrecoverable error -- a rejected config, an architecture this
          build does not implement, a gated repo, a CUDA OOM -- is fatal on the
          FIRST crash, because the restart reproduces it exactly;
        * a transient one -- an unreachable hub, a truncated download, a port
          still held by the container being replaced -- is never fatal here;
          that is what ``restart: unless-stopped`` is for;
        * an unrecognised crash keeps the blunt budget of
          :data:`CRASH_LOOP_RESTARTS` restarts, so a genuinely stuck engine
          still fails fast without a signature for every possible error.

        The returned string carries the engine's last words, because the cause
        is in its log and nowhere else ("set trust_remote_code=True", a CUDA
        OOM, an unsupported architecture).
        """
        try:
            residency = self.residency()
        except ResidencyUnknown:
            return None                      # cannot read Docker: say nothing
        return diagnose_startup(
            residency.units(deployment.id),
            lambda: self.deployment_logs(deployment, tail=200),
            replicated=residency.replicated,
        )

    def deployment_logs(self, deployment: Deployment, *, tail: int = 400) -> str:
        """Recent engine logs for a deployment's compose service.

        Fail-open to ``''`` — this feeds diagnosis paths (OOM classification,
        ``infer-stack measure``), which must degrade silently when the
        container is already gone.
        """
        try:
            if deployment.engine in OPENAI_SERVER_ENGINES:
                name = openai_service_name(
                    deployment, unique=self.dynamic_routing
                )
            elif deployment.engine == breeze.ENGINE:
                name = breeze.worker_name(deployment)
            elif deployment.engine == 'ollama':
                name = ollama_service_name(deployment)
            else:
                return ''
            return self._compose(
                ['logs', '--no-color', '--tail', str(tail), name]
            )
        except Exception:
            return ''

    @property
    def _effort_cache_path(self) -> Path:
        return self.state_dir / 'llama_cpp_efforts.json'

    def _discovered_efforts(self) -> dict[str, tuple[str, ...]]:
        """Host-local cache keyed by serving compatibility, not public alias."""
        try:
            data = json.loads(self._effort_cache_path.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {key: levels for key, raw in data.items()
                if (levels := parse_efforts(raw)) is not None}

    def _probe_llama_cpp_efforts(self, deployment: Deployment) -> tuple[str, ...] | None:
        """GET only the placed upstream's /props, with a bounded timeout.

        Engines have no host ports behind LiteLLM. Use its Python interpreter
        on the Compose network, not the gateway API (which has no /props).
        Only the capability subobject leaves the container. Older servers,
        access failures and malformed JSON are all unknown, not non-thinking.
        """
        service = openai_service_name(deployment, unique=self.dynamic_routing)
        url = f'http://{service}:{VLLM_CONTAINER_PORT}/props'
        script = (
            'import json,sys,urllib.request; '
            'opener=urllib.request.build_opener(urllib.request.ProxyHandler({})); '
            'r=opener.open(sys.argv[1],timeout=2); '
            'p=json.load(r); '
            'print(json.dumps({"chat_template_caps":p.get("chat_template_caps")}))'
        )
        from .._log import logger
        try:
            raw = self.run([*self.compose_argv(), 'exec', '-T', LITELLM_SERVICE,
                            'python', '-c', script, url], timeout=5)
            levels = llama_cpp_efforts(json.loads(raw))
        except Exception as ex:  # capability discovery must never gate readiness
            logger.warning('Reasoning discovery for {} could not read /props ({}); '
                           'keeping cached or declared metadata', service, type(ex).__name__)
            return None
        if levels is None:
            logger.warning('Reasoning discovery for {}: /props has no usable '
                           'effort metadata; keeping cached or declared metadata', service)
        elif not levels:
            logger.info('Reasoning discovery for {}: no distinct effort levels reported', service)
        else:
            logger.info('Reasoning discovery for {}: {}', service, ', '.join(levels))
        return levels

    def discover_reasoning_efforts(self, deployments: list[Deployment]) -> dict[str, tuple[str, ...]]:
        """Collect changed observations; no writes, no inference, no render.

        Called under the controller's global lock after readiness or manual
        apply. Explicit per-alias declarations win; only probe an undeclared
        chat alias of a uniquely resident llama.cpp deployment.
        """
        if not self.litellm or self.fronts_elsewhere:
            return {}
        candidates = [d for d in deployments if d.engine == 'llama.cpp' and any(
            (payload or {}).get('protocol', 'chat') == 'chat'
            and not deployment_declared_efforts(d, alias, self.catalog)
            for alias, payload in d.served.items())]
        if not candidates:
            return {}
        residency = self.residency()
        cached = self._discovered_efforts()
        changes = {}
        seen = set()
        for d in candidates:
            unit = residency.unique_unit(d.id)
            expected = openai_service_name(d, unique=self.dynamic_routing)
            if d.compat_key in seen:
                continue
            if unit is None or unit.service != expected:
                from .._log import logger
                logger.debug('Reasoning discovery skipped for {}: no unique expected engine service', expected)
                continue
            seen.add(d.compat_key)
            levels = self._probe_llama_cpp_efforts(d)
            if levels is not None and levels != cached.get(d.compat_key, ()):
                changes[d.compat_key] = levels
        return changes

    def remember_reasoning_efforts(self, changes: dict[str, tuple[str, ...]]) -> None:
        """Persist only changed observations before a normal publication."""
        data = self._discovered_efforts()
        data.update(changes)
        self._atomic_write(self._effort_cache_path, json.dumps(data, sort_keys=True) + '\n')

    def _front_door_routes(
        self, desired: list[Deployment], assignments: dict[str, list[int]]
    ) -> tuple[list[GatewayRoute], list[GatewayRoute]]:
        """``(static, dynamic)`` routes of a render: the published catalog
        union's endpoints and every placed deployment (``desired`` spans all
        runbooks via the shared ledger), over the route registry, under what
        the owner of engines elsewhere supplies."""
        if not self.litellm:
            return [], []
        return front_door_routes(
            desired, assignments, catalog=self.catalog, dynamic=self.dynamic_routing,
            registry=[] if self.dynamic_routing else self.gateway.registry_routes(),
            extra=self.extra_routes, extra_dynamic=self.extra_dynamic_routes,
            discovered_efforts=self._discovered_efforts())

    def _remembered_rows(self, desired, assignments) -> dict[str, dict[str, Any]]:
        """The registry rows an approved static render adds: its routed
        deployments' (and the owner's Models') aliases no published catalog
        defines."""
        if not self.litellm or self.dynamic_routing:
            return {}
        defined = set(getattr(self.catalog, 'endpoints', None) or {})
        return remembered_rows(desired, assignments, defined=defined,
                               extra=self.extra_routes,
                               discovered_efforts=self._discovered_efforts())

    #: Routes from the owner of engines this project does not run (the kubeai
    #: backend, whose gateway this is): static and dynamic, both pointing at
    #: its servers. Set before each render.
    extra_routes: list[GatewayRoute] = []
    extra_dynamic_routes: list[GatewayRoute] = []
    #: Set by an owner whose engines run elsewhere (kubeai): this project is
    #: only the front door.
    fronts_elsewhere = False

    def catalog_routes(self, catalog) -> list[GatewayRoute]:
        """The routes every endpoint of ``catalog`` gets here."""
        return catalog_routes(catalog)

    def routes(self, desired: list[Deployment], placement=None) -> list[GatewayRoute]:
        """The routes a render of ``desired`` gives the gateway (``routes list``):
        the static table, or the dynamic routes."""
        static, dynamic = self._front_door_routes(
            desired, self.plan(desired, placement).assignments)
        return dynamic if self.dynamic_routing else static

    def converge(self, desired: list[Deployment], *, apply: bool = True, placement=None):
        """Place + render the desired union, then optionally apply it.

        The work splits into *render* (decide placement, write the
        ``docker-compose.yml`` / LiteLLM config / placement sidecar to the state
        dir) and *apply* (``docker compose up -d`` / ``down``). With
        ``apply=False`` only the render half runs, so the on-disk project shows
        exactly what *would* execute — inspect it, or bring it up yourself
        (``infer-stack apply``). Either way the placement plan is returned and
        ``last_errors`` / ``last_unplaced`` / ``last_assignments`` are updated.
        """
        from .._log import logger

        desired = list(desired)
        with self._converge_lock():
            if self.fronts_elsewhere:
                # A gateway-only project (kubeai's): its owner narrates the
                # deployments, and "0 deployment(s)" read as a contradiction.
                logger.info('Converging the gateway project ({})', self.project)
            else:
                logger.info(
                    'Converging {} deployment(s): {}',
                    len(desired),
                    ', '.join(sorted(g.id for g in desired)) or '(none)',
                )
            docs = self._render_documents(desired, placement)
            plan, rendered, planned = docs['plan'], docs['rendered'], docs['planned']
            fingerprints = docs['fingerprints']
            self.last_assignments = dict(plan.assignments)
            for gid, gpus in sorted(plan.assignments.items()):
                logger.info('  placed {} {}', gid,
                            f'on GPU(s) {gpus}' if gpus else 'without a GPU')
            for err in plan.errors:
                logger.warning('  placement: {}', err)
            for note in plan.warnings:
                # Honored-but-suspect decisions (a pin/explicit index that
                # contradicts a declared min_vram_gib): never fail the plan,
                # never be silent either.
                logger.warning('  placement: {}', note)
            # A deployment the render excluded (service-name collision) is as
            # undeliverable as an unplaced one: fold it into last_unplaced /
            # last_errors so acquire fails loudly and rolls the lease back.
            self.last_errors = list(plan.errors) + list(rendered.errors)
            self.last_unplaced = {
                g.id for g in desired
                if g.id not in plan.assignments and g.id not in plan.displaced
            } | set(rendered.unrenderable)
            for err in rendered.errors:
                logger.warning('  render: {}', err)

            self.last_planned_digest = self._planned_digest(planned)
            self._approve_changes(planned)  # may raise ConvergeAborted
            # Only after approval: persist new addresses and remembered
            # routes, then the files.
            if docs['addresses'] is not None and self.on_addresses is not None:
                self.on_addresses(docs['addresses'])
            self.gateway.remember(docs['remember'])
            for path, text in planned.items():
                if path != self.compose_file:
                    self._atomic_write(path, text)
            self._atomic_write(self.compose_file, planned[self.compose_file])
            optional = set((placement.optional_hints if placement is not None else {}))
            self._save_sidecar({
                'assignments': plan.assignments,
                'services': rendered.services,
                # Selective apply (see apply()): what each service must look
                # like, which deployments are degraded (never started or
                # removed), and which services are optional residents (kept if
                # present, never started).
                'fingerprints': fingerprints,
                'degraded': list(plan.degraded),
                'displaced': list(plan.displaced),
                'optional_services': sorted(
                    svc for svc, gid in rendered.services.items() if gid in optional
                ),
            })
            services = rendered.compose.get('services')
            if not apply:
                # The caller applies next, or (--no-apply, render) says how.
                logger.info('rendered {} service(s) to {}',
                            len(services or {}), self.compose_file)
                return plan
        # Apply OUTSIDE the converge (render) lock: the controller coalesces and
        # serializes applies via its own apply-lock, so re-taking the render lock
        # here would needlessly serialize renders against this slow `up`.
        self.apply()
        return plan

    def apply(self) -> ApplyResult:
        """Bring the already-rendered compose project up; say how far it got.

        Reads the on-disk compose file last written by :meth:`converge` (render)
        and applies it -- it does NOT re-render. The controller serialises render
        and apply under its host-wide lock, so the file cannot change underneath
        this call. Idempotent: a no-op when reality already matches the file.

        An incomplete :class:`~infer_stack.leasing.backend.ApplyResult` keeps
        the change pending, and the controller retries it:

        * ``runtime`` false: the rendered file cannot be read, or predates
          fingerprints;
        * ``routes`` false: in dynamic-routing mode, the gateway's routes could
          not be reconciled and verified within budget. The budget is short
          when the gateway was already running (steady state), and long when
          this apply is bringing it up (bootstrap: it waits on Postgres health
          and runs DB migrations).

        Docker failures and timeouts raise, and leave the change pending too.
        """
        from .._log import logger

        if not self.compose_file.exists():
            return ApplyResult()
        try:
            doc = yaml.safe_load(self.compose_file.read_text()) or {}
        except Exception:  # noqa: BLE001 - reported as "not applied", never raised
            logger.warning('apply: rendered compose file is unreadable; change stays pending')
            return ApplyResult(runtime=False, detail='the rendered compose file is unreadable')
        services = doc.get('services') or {}
        sidecar = self._load_sidecar()
        fingerprints = sidecar.get('fingerprints')
        if fingerprints is None or set(fingerprints) != set(services):
            # A render from before fingerprints: re-render (any mutation) first.
            logger.warning('apply: the render predates fingerprints; re-render, then apply')
            return ApplyResult(runtime=False, detail='the render predates fingerprints')
        # A service that runs as a user needs its bind-mount sources made by
        # us, as that user: Docker would make a missing one as root.
        for svc in services.values():
            if not svc.get('user'):
                continue
            for volume in svc.get('volumes') or []:
                source = str(volume).split(':', 1)[0]
                if source.startswith('/') and not Path(source).exists():
                    Path(source).mkdir(parents=True, exist_ok=True)
        dynamic = bool(self.litellm and self.dynamic_routing)
        if dynamic and 'litellm' in services and not self.retire_routes():
            return ApplyResult(runtime=False, routes=False, detail=(
                'routes to departing upstreams could not be removed; '
                'nothing was torn down'))
        outcome = self.selective_apply(
            services, fingerprints,
            degraded=set(sidecar.get('degraded') or ()),
            optional=set(sidecar.get('optional_services') or ()),
            networks=doc.get('networks') or {},
        )
        if dynamic and 'litellm' in services:
            verified = self.gateway._reconcile_routes(
                deadline_s=ROUTE_RECONCILE_STEADY_S if 'litellm' in outcome.kept_services
                else ROUTE_RECONCILE_BOOTSTRAP_S,
            )
            if not verified:
                return ApplyResult(routes=False,
                                   detail='the gateway routes were not verified')
        return ApplyResult()

    #: Service-level ownership adopted at migration: container id ->
    #: {service, fingerprint}. Set by the controller from the ledger.
    adopted: dict[str, dict[str, str]] = {}

    #: This backend places on this host's GPUs and records them.
    allocates_gpus = True

    @property
    def recovery_profile(self) -> ComposeBackend:
        """This backend is its own :class:`~infer_stack.leasing.backend.RecoveryProfile`."""
        return self

    # -- HostRuntime: what only containers on this host have -----------------

    @property
    def host_runtime(self) -> ComposeBackend:
        """This backend is its own :class:`~infer_stack.leasing.backend.HostRuntime`."""
        return self

    def network_table(self) -> dict[str, Any] | None:
        return self.network

    def configure_network(self, table, *, on_addresses=None) -> None:
        self.network = table
        if on_addresses is not None:
            self.on_addresses = on_addresses

    def subnet_clashes(self, subnet: str) -> list[str]:
        from .network import overlapping_subnets

        return overlapping_subnets(subnet, self.run)

    def rendered_services(self) -> dict[str, tuple[str, str]]:
        sidecar = self._load_sidecar()
        fingerprints = sidecar.get('fingerprints') or {}
        services = sidecar.get('services') or {}
        return {name: (fp, str(services.get(name) or ''))
                for name, fp in fingerprints.items()}

    def set_adopted(self, table) -> None:
        self.adopted = dict(table)

    def remove_containers(self, container_ids: list[str]) -> None:
        if container_ids:
            self.run(['docker', 'rm', '-f', *container_ids])

    def reclaim_candidates(self, blocked: Deployment,
                           idle: list[Deployment]) -> list[str]:
        """None: admission already moves idle models aside when it places, so
        a Compose probe never reports ``needs_room``."""
        return []

    def retire_routes(self) -> bool:
        """Remove the gateway routes the last render dropped, before their
        upstreams go; whether none of them is left.

        Only dynamic routing publishes a route per upstream, and only a
        running gateway serves one: otherwise there is nothing to retire (a
        gateway that starts later reconciles its stored routes itself). The
        first phase of :meth:`apply`, and of KubeAI's apply for its host
        gateway, so an upstream is never torn down under a route that still
        points at it.
        """
        from .gateway import ROUTE_RECONCILE_STEADY_S

        if not (self.litellm and self.dynamic_routing):
            return True
        running = [c for c in self.residency().all_containers()
                   if c.service == 'litellm' and c.warm]
        if not running:
            return True
        # This phase talks to the gateway as it runs NOW, which is not yet
        # recreated: after a rotation it holds the old key, not the .env's.
        with self.gateway.live_credential(self._container_env(running[0], API_KEY_ENV)):
            return self.gateway._reconcile_routes(
                deadline_s=ROUTE_RECONCILE_STEADY_S, retire_only=True)

    def _container_env(self, container, name: str) -> str | None:
        """One variable of a running container's environment, as Docker
        started it; ``None`` when it cannot be read."""
        try:
            info = json.loads(self.run(['docker', 'inspect', container.container_id]) or '[]')
        except Exception:  # noqa: BLE001 - unknown: the caller keeps the managed value
            return None
        prefix = f'{name}='
        for item in ((info[0] if info else {}).get('Config') or {}).get('Env') or []:
            if str(item).startswith(prefix):
                return str(item)[len(prefix):]
        return None

    def _wait_until(self, predicate, *, deadline_s: float, what: str, interval: float = 1.0):
        """Poll strict residency until ``predicate(snapshot)``; abort at the deadline."""
        deadline = self._clock() + deadline_s
        while True:
            if predicate(self.residency()):
                return
            if self._clock() + interval > deadline:
                raise ApplyAborted(f'timed out after {deadline_s:g}s waiting for {what}')
            self._sleep(interval)

    def _network_state(self, name: str) -> tuple[str | None, list[str]] | None:
        """``(subnet, attached container ids)`` of a Docker network, or ``None`` if absent."""
        found = (self.run(['docker', 'network', 'ls', '-q', '--filter', f'name=^{name}$'])
                 or '').split()
        if not found:
            return None
        info = json.loads(self.run(['docker', 'network', 'inspect', name]) or '[]')
        item = info[0] if info else {}
        configs = ((item.get('IPAM') or {}).get('Config') or [])
        subnet = next((c.get('Subnet') for c in configs if c.get('Subnet')), None)
        return subnet, sorted((item.get('Containers') or {}).keys())

    def _reconcile_network(self, networks: dict[str, Any]) -> None:
        """Recreate the fixed network when its actual subnet differs from the render.

        Runs after departing containers are confirmed gone. Compose never
        changes an existing network's IPAM, so a subnet migration must remove
        the old network first; any container still attached (unmanaged, or a
        degraded deployment's) blocks it. Checked on every apply, so an
        interrupted migration is completed by the next one.
        """
        from .._log import logger
        from .network import NETWORK_NAME

        spec = networks.get(NETWORK_NAME)
        if not spec:
            return
        wanted = next((c.get('subnet') for c in (spec.get('ipam') or {}).get('config') or []), None)
        state = self._network_state(NETWORK_NAME)
        if state is None or wanted is None or state[0] == wanted:
            return
        actual, attached = state
        if attached:
            raise ApplyAborted(
                f'network {NETWORK_NAME} must move from {actual} to {wanted}, but '
                f'{len(attached)} container(s) are still attached '
                f'({", ".join(c[:12] for c in attached)}); remove them first'
            )
        logger.info('apply: recreating network {} ({} -> {})', NETWORK_NAME, actual, wanted)
        self.run(['docker', 'network', 'rm', NETWORK_NAME])

    def _report(self, message: str) -> None:
        """Progress for a long step: the log, and ``self.progress`` if set (the TUI)."""
        from .._log import logger

        logger.info(message)
        if self.progress is not None:
            try:
                self.progress(message)
            except Exception:  # noqa: BLE001 - a display failure must not fail an apply
                pass

    def _image_present(self, image: str) -> bool:
        from ..runtime_images import image_present

        return image_present(image, run=self.run)

    def _layer_sizes(self, image: str) -> dict[str, int]:
        """Layer sizes by 12-char digest prefix, for this host's platform. Best effort."""
        import platform

        arch = {'x86_64': 'amd64', 'aarch64': 'arm64'}.get(platform.machine(),
                                                           platform.machine())
        try:
            data = json.loads(self.run(['docker', 'manifest', 'inspect', '-v', image],
                                       timeout=30.0) or 'null')
        except Exception:  # noqa: BLE001 - sizes only improve the report
            return {}
        for entry in data if isinstance(data, list) else [data]:
            if not isinstance(entry, dict):
                continue
            plat = (entry.get('Descriptor') or {}).get('platform') or {}
            if plat and (plat.get('os'), plat.get('architecture')) != ('linux', arch):
                continue
            manifest = entry.get('OCIManifest') or entry.get('SchemaV2Manifest') or {}
            layers = manifest.get('layers') or []
            if layers:
                return {str(l['digest']).split(':', 1)[-1][:12]: int(l.get('size') or 0)
                        for l in layers if l.get('digest')}
        return {}

    def _pull_missing(self, images) -> None:
        """Prepare every missing image, building only shipped local recipes.

        ``docker compose up`` would pull them itself, silently: on a first
        use that is many minutes of an apply that looks hung. Pulling first
        also means a failed pull aborts before anything is removed.
        """
        from ..runtime_images import (
            IMAGE_RECIPES, RuntimeImageError, ensure_managed_image,
        )

        for image in sorted({str(i) for i in images if i}):
            if image in IMAGE_RECIPES:
                try:
                    ensure_managed_image(image, run=self.run, report=self._report,
                                         report_cached=False)
                except RuntimeImageError as exc:
                    raise ApplyAborted(str(exc)) from exc
                continue
            if self._image_present(image):
                continue
            progress = PullProgress(image, self._layer_sizes(image))
            size = f' ({_size(sum(progress.sizes.values()))})' if progress.sizes else ''
            self._report(f'pulling {image}{size}: not present locally')

            def on_line(line, progress=progress):
                message = progress.feed(line)
                if message:
                    self._report(message)

            self.run(['docker', 'pull', image], timeout=DOCKER_TIMEOUT_PULL,
                     stdout_lines=on_line)
            self._report(f'pulled {image}')

    def selective_apply(self, services, fingerprints, *, degraded=frozenset(),
                        optional=frozenset(), networks=None):
        """Make the project match the render, touching only what differs.

        * **keep** a managed container whose (service, fingerprint) is wanted,
          is the only one with that key, and is running, restarting or paused;
        * **remove** other managed containers, except those of degraded
          deployments;
        * **report** unmanaged containers (orphans), never remove them;
        * **start** each service with no kept container, except optional
          residents, which are never started;
        * **barrier**: nothing starts on a GPU still occupied by another
          container. A managed occupant is removed first; an unmanaged or
          degraded one aborts the apply.

        Services start with ``up -d --no-deps``, dependency level by level, so
        a fresh dynamic stack brings Postgres up before the gateway. Raises
        :class:`ApplyAborted` (the change stays pending) on ambiguity, a
        blocked GPU, or a container still being removed.
        """
        from .._log import logger

        res = self.residency()
        adopted = dict(self.adopted or {})
        wanted = {name: fingerprints[name] for name in services}

        def key(c):
            if c.labelled:
                return (c.service, c.fingerprint)
            if c.container_id in adopted:
                info = adopted[c.container_id]
                return (info['service'], info['fingerprint'])
            return None

        containers = res.all_containers()
        managed = [c for c in containers if key(c) is not None]
        orphans = [c for c in containers if key(c) is None]
        by_key: dict[tuple, list] = {}
        for c in managed:
            by_key.setdefault(key(c), []).append(c)
        for name, fp in wanted.items():
            if len(by_key.get((name, fp), ())) > 1:
                raise ApplyAborted(
                    f'service {name!r} has {len(by_key[(name, fp)])} containers with its '
                    'wanted configuration; refusing to guess which one serves'
                )
        keep = [
            c for c in managed
            if wanted.get(key(c)[0]) == key(c)[1]
            and c.state in {'running', 'restarting', 'paused'}
        ]
        kept_ids = {c.container_id for c in keep}
        kept_services = {key(c)[0] for c in keep}
        departing = [
            c for c in managed
            if c.container_id not in kept_ids and c.deployment_id not in degraded
        ]
        for c in departing:
            if c.state == 'removing':
                raise ApplyAborted(
                    f'container {c.container_id[:12]} ({key(c)[0]}) is still being '
                    'removed; retry when it is gone'
                )
        to_start = [
            name for name in services
            if name not in kept_services and name not in optional
        ]
        departing_ids = {c.container_id for c in departing}
        for name in to_start:
            for gpu in _stanza_gpus(services[name]):
                for c in res.occupants(gpu):
                    if c.container_id in kept_ids or c.container_id in departing_ids:
                        continue
                    who = 'an unmanaged' if key(c) is None else 'a degraded'
                    raise ApplyAborted(
                        f'{who} container {c.container_id[:12]} occupies GPU {gpu} '
                        f'needed by {name!r}' + (
                            '; see `infer-stack gc --orphans`' if key(c) is None else '')
                    )
                for c in res.occupants(gpu):
                    if c.container_id in kept_ids and key(c)[0] != name:
                        raise ApplyAborted(
                            f'GPU {gpu} is held by kept service {key(c)[0]!r} but '
                            f'rendered for {name!r}'
                        )
        for name in to_start:
            address = ((services[name].get('networks') or {}).get(_network_name()) or {}).get('ipv4_address')
            if not address:
                continue
            for c in containers:
                if address in c.ips and key(c) is None:
                    raise ApplyAborted(
                        f'an unmanaged container {c.container_id[:12]} holds address '
                        f'{address} of {name!r}; see `infer-stack gc --orphans`'
                    )
        if networks:
            # Preflight a subnet change BEFORE removing anything: a foreign
            # attachment would otherwise take the stack down and only then abort.
            from .network import NETWORK_NAME

            spec = networks.get(NETWORK_NAME) or {}
            wanted_subnet = next((c.get('subnet') for c in
                                  (spec.get('ipam') or {}).get('config') or []), None)
            state = self._network_state(NETWORK_NAME) if wanted_subnet else None
            if state is not None and state[0] != wanted_subnet:
                foreign = [cid for cid in state[1] if cid not in departing_ids]
                if foreign:
                    raise ApplyAborted(
                        f'network {NETWORK_NAME} must move from {state[0]} to '
                        f'{wanted_subnet}, but {len(foreign)} container(s) not managed '
                        f'for removal are attached ({", ".join(c[:12] for c in foreign)})'
                    )
        self._pull_missing(services[name].get('image') for name in to_start)
        if orphans:
            logger.warning(
                'apply: {} unmanaged container(s) in the project left alone ({}); '
                '`infer-stack gc --orphans` removes them',
                len(orphans), ', '.join(c.container_id[:12] for c in orphans),
            )
        if departing:
            logger.info('apply: removing {} container(s): {}', len(departing),
                        ', '.join(f'{key(c)[0]}' for c in departing))
            self.run(['docker', 'rm', '-f', *[c.container_id for c in departing]])
            # The barrier: confirm they are really gone before anything starts
            # on their GPUs or addresses.
            self._wait_until(
                lambda snap: not ({c.container_id for c in snap.all_containers()}
                                  & departing_ids),
                deadline_s=APPLY_REMOVAL_WAIT_S,
                what='removed containers to disappear',
            )
        if networks:
            self._reconcile_network(networks)
        paused = [c for c in keep if c.state == 'paused' and key(c)[0] not in optional]
        if paused:
            self.run(['docker', 'unpause', *[c.container_id for c in paused]])
        for level in _dependency_levels(services, to_start):
            # `--no-deps` keeps unrelated services untouched but also skips
            # Compose's `condition: service_healthy`, so wait for it here.
            healthy_deps = sorted({
                dep for name in level
                for dep, cond in _depends_on(services[name]).items()
                if cond.get('condition') == 'service_healthy'
            })
            if healthy_deps:
                logger.info('apply: waiting for {} to be healthy', ', '.join(healthy_deps))
                self._wait_until(
                    lambda snap, deps=healthy_deps: all(
                        any(c.service == dep and c.health == 'healthy'
                            for c in snap.all_containers())
                        for dep in deps),
                    deadline_s=APPLY_HEALTH_WAIT_S,
                    what=f'{", ".join(healthy_deps)} to become healthy',
                )
            logger.info('docker compose up -d --no-deps {}', ' '.join(level))
            self._compose(['up', '-d', '--no-deps', *level])
        return SelectiveApplyOutcome(
            kept_services=kept_services, removed=[c.container_id for c in departing],
            started=list(to_start), orphans=[c.container_id for c in orphans],
        )

    def _service_running(self, service: str) -> bool:
        """Whether a compose service of this project is running (best-effort)."""
        try:
            return service in _parse_ps(self._compose(['ps', '--format', 'json']))
        except Exception:  # noqa: BLE001 - unknown -> treat as a bootstrap (long budget)
            return False

    # -- dynamic routing (admin API) --------------------------------------

    # -- published profile (see leasing/profile.py) ---------------------------

    REVERSE_PROXY_SNAPSHOT = 'reverse-proxy.conf'

    def render_profile(self) -> dict[str, Any]:
        """This backend's current render inputs, as a publishable profile.

        ``allowed_gpus`` is deliberately absent: it is per-caller admission
        scope, not host configuration. A BYO reverse-proxy config is captured
        by content, so editing the file later cannot change a recovery.
        """
        from .profile import ANTHROPIC_TRANSPORT_KEY, PROFILE_VERSION, catalog_sources

        config_text = None
        if self.reverse_proxy_config:
            if self._profile_proxy_text is not None:
                config_text = self._profile_proxy_text
            else:
                path = Path(self.reverse_proxy_config).expanduser()
                try:
                    config_text = path.read_text()
                except OSError as ex:
                    raise RuntimeError(
                        f'reverse-proxy config {path} is unreadable: {ex}'
                    ) from ex
        return {
            'version': PROFILE_VERSION,
            'backend': 'compose',
            'project': self.project,
            'litellm': bool(self.litellm),
            **({ANTHROPIC_TRANSPORT_KEY: self.anthropic_transport}
               if self.litellm and self.anthropic_transport != 'auto' else {}),
            'ui': bool(self.ui),
            'dynamic_routing': bool(self.dynamic_routing),
            'skip_display': bool(self.skip_display),
            'reverse_proxy': {
                'enabled': bool(self.reverse_proxy),
                'port': int(self.reverse_proxy_port),
                'config_text': config_text,
            },
            'images': dict(sorted(self.images.items())),
            'ports': dict(sorted(self.ports.items())),
            'state': dict(sorted(self.state.items())),
            'catalogs': catalog_sources(self.catalog),
        }

    def use_profile(self, profile: dict[str, Any]) -> None:
        """Render from ``profile`` from now on, instead of this process's settings."""
        from .profile import ANTHROPIC_TRANSPORT_KEY, CatalogUnion

        if profile.get('backend') != 'compose':
            from .profile import ProfileMismatch

            raise ProfileMismatch(
                f"the active recovery snapshot is for the {profile.get('backend')!r} backend; "
                'quiesce the old backend (release leases and tear down workloads), then '
                'start a new ledger/recovery epoch with `infer-stack ledger rotate --yes` '
                'for the configured backend; stack down alone retains the old snapshot'
            )
        self.project = profile['project']
        self.litellm = profile['litellm']
        self.anthropic_transport = profile.get(ANTHROPIC_TRANSPORT_KEY, 'auto')
        anthropic_transport_env(self.anthropic_transport)
        self.ui = profile['ui']
        self.dynamic_routing = profile['dynamic_routing']
        self.skip_display = profile['skip_display']
        proxy = profile['reverse_proxy']
        self.reverse_proxy = proxy['enabled']
        self.reverse_proxy_port = proxy['port']
        self._profile_proxy_text = proxy.get('config_text')
        if self._profile_proxy_text is not None:
            # Applying a candidate profile must be pure: config-publish preview
            # can call use_profile() and then be declined or crash.  Point the
            # render at the stable managed path now; _render_documents() adds
            # the bytes to its planned files so converge writes them only after
            # approval.
            self.reverse_proxy_config = str(
                self.state_dir / self.REVERSE_PROXY_SNAPSHOT
            )
        else:
            self.reverse_proxy_config = None
        self.images = dict(profile['images'])
        self.ports = dict(profile['ports'])
        self.state = dict(profile['state'])
        sources = profile.get('catalogs') or []
        self.catalog = CatalogUnion.from_sources(sources) if sources else None

    def validate_requests(self, requests) -> None:
        """Refuse requests the published catalog union does not define identically."""
        from .profile import validate_requests_against

        validate_requests_against(self.catalog, requests)
        for request in requests:
            if request.engine == breeze.ENGINE:
                breeze.check_assets(request)

    def upstream_check(self) -> dict[str, dict[str, Any]]:
        """Probe each model upstream by name from inside the gateway's network.

        Returns ``{service: {'deployment', 'expected', 'status', 'answer'}}``
        with status ``healthy``, ``not-ready`` or ``routing-fault`` (the name
        answers, but with another model: the misroute signature). The gateway
        image has ``python3`` and no ``curl``.
        """
        from .network import UPSTREAM_CHECK_SCRIPT, classify_upstream

        doc = yaml.safe_load(self.compose_file.read_text()) if self.compose_file.exists() else {}
        services = (doc or {}).get('services') or {}
        by_service = self._load_sidecar().get('services') or {}
        out: dict[str, dict[str, Any]] = {}
        for name, gid in sorted(by_service.items()):
            svc = services.get(name) or {}
            expected = next((a.split('=', 1)[1] for a in svc.get('command') or []
                             if str(a).startswith('--served-model-name=')), None)
            if expected is None:
                continue
            url = f'http://{name}:{VLLM_CONTAINER_PORT}/v1/models'
            try:
                raw = self._compose(['exec', '-T', LITELLM_SERVICE, 'python3', '-c',
                                     UPSTREAM_CHECK_SCRIPT, url])
                answer = json.loads(raw.strip().splitlines()[-1])
            except Exception as ex:  # noqa: BLE001 - reported, never raised
                answer = {'error': str(ex)}
            out[name] = {'deployment': gid, 'expected': expected,
                         'status': classify_upstream(expected, answer), 'answer': answer}
        return out

    def settle_snapshot(self) -> tuple[tuple[str, str], ...]:
        """Every container of this Compose project as sorted ``(id, state)`` pairs.

        Used after an interrupted apply to wait until the daemon has finished
        work a killed client started. Covers infrastructure (gateway, database)
        as well as deployments. Raises ``ResidencyUnknown`` if Docker cannot be
        read.
        """
        try:
            out = self.run([
                'docker', 'ps', '-a', '--no-trunc',
                '--filter', f'label={COMPOSE_PROJECT_LABEL}={self.project}',
                '--format', '{{.ID}} {{.State}}',
            ])
        except Exception as ex:  # noqa: BLE001 - unknown, never "empty"
            raise ResidencyUnknown(f'docker ps failed: {ex}') from ex
        pairs = []
        for line in (out or '').splitlines():
            parts = line.split()
            if len(parts) != 2:
                raise ResidencyUnknown(f'unexpected docker ps line: {line!r}')
            pairs.append((parts[0], parts[1].lower()))
        return tuple(sorted(pairs))

    def instances(self):
        """Every container of this project, engines first (raises if unknown)."""
        from .instances import DOCKER, from_residency

        return from_residency(self.residency(), runtime=DOCKER)

    def residency(self) -> Residency:
        """Strict snapshot of this project's deployment containers and their GPUs.

        Unlike :meth:`observe`, this never reports "nothing" for "could not look":
        any Docker error, or output that cannot be parsed, raises
        :class:`~infer_stack.leasing.residency.ResidencyUnknown`. Containers are
        found by label (this Compose project and ``infer-stack.deployment``), in
        every state, so a container absent from the current render or sidecar is
        still seen. GPUs come from each container's device reservation. See
        :mod:`infer_stack.leasing.residency` for the ambiguity rules.

        A container removed between the listing and the inspect makes the inspect
        fail, which is reported as unknown; the caller retries.
        """
        try:
            listing = self.run([
                'docker', 'ps', '-a', '--no-trunc',
                '--filter', f'label={COMPOSE_PROJECT_LABEL}={self.project}',
                '--format', '{{.ID}}',
            ])
        except Exception as ex:  # noqa: BLE001 - any failure is "unknown", never "empty"
            raise ResidencyUnknown(f'docker ps failed: {ex}') from ex
        ids = [line.strip() for line in (listing or '').splitlines() if line.strip()]
        if not ids:
            return Residency({})
        try:
            raw = self.run(['docker', 'inspect', *ids])
        except Exception as ex:  # noqa: BLE001 - see above
            raise ResidencyUnknown(f'docker inspect failed: {ex}') from ex
        return residency_from_inspect(raw, project=self.project)

    def observe(self) -> set[str]:
        if not self.compose_file.exists():
            return set()
        try:
            out = self._compose(['ps', '--format', 'json'])
        except Exception:  # noqa: BLE001 - observe is best-effort
            # A stale/invalid compose file on disk (e.g. left by an older
            # version) or a transient docker error must not brick acquire:
            # `docker compose ps` validates the file, so a bad file would raise
            # here *before* converge gets to overwrite it. Treat as "nothing
            # observed" and let converge rewrite + reconcile.
            return set()
        running = _parse_ps(out)
        services = self._load_sidecar().get('services', {})
        return {services[name] for name in running if name in services}

    def _ensure_ollama_tag(
        self, deployment: Deployment, endpoint: str
    ) -> str | None:
        """Pull the endpoint's Ollama tag into its daemon (idempotent).

        An Ollama daemon loads tags lazily, so a tag must be present before it
        can serve. Returns an error reason if the pull failed (retry next poll),
        else ``None``.
        """
        tag = (deployment.served.get(endpoint) or {}).get('model')
        if not tag:
            return None
        key = f'{deployment.id}:{tag}'
        if key in self._pulled:
            return None
        try:
            # Exec into the daemon by the SAME name it is rendered/observed under
            # (ollama-<host>), not ollama-<deployment.id> — a host runs one daemon
            # that coalesces tags, so the service is keyed by host. Using the
            # deployment id targets a non-existent service ("is not running") and
            # the tag is never pulled, so the generation probe times out.
            service = ollama_service_name(deployment)
            self._compose(['exec', '-T', service, 'ollama', 'pull', tag])
        except Exception as ex:  # noqa: BLE001 - readiness is retryable
            return f'pulling {tag}: {ex}'
        self._pulled.add(key)
        return None

    def _published_v1_url(self, deployment: Deployment) -> str | None:
        """Host-reachable ``/v1`` of a deployment, from its published port.

        Used to probe a vLLM upstream directly when there is no gateway. Reads
        the rendered compose so it matches whatever port was actually published.
        """
        try:
            doc = yaml.safe_load(self.compose_file.read_text()) or {}
        except FileNotFoundError:
            return None
        for svc in (doc.get('services') or {}).values():
            if (svc.get('labels') or {}).get(DEPLOYMENT_LABEL) != deployment.id:
                continue
            for mapping in svc.get('ports') or []:
                host = str(mapping).split(':')[0]
                if host:
                    return f'http://127.0.0.1:{host}/v1'
        return None

    def probe_ready(
        self, deployment: Deployment, endpoint: str
    ) -> Readiness:
        """Ready == the model actually served a (protocol-aware) request.

        A real generation is the only trustworthy signal. A container can be
        ``running`` — even Docker-``healthy`` (the vLLM healthcheck has a long
        ``start_period`` grace) — and the gateway advertises every alias from its
        *static superset* route table, all long before vLLM has loaded the model
        and can serve. So we gate on the container existing, then require a
        successful generation, using the endpoint's protocol (a completions-only
        model never answers a chat probe). The probe goes through the gateway when
        present, else straight to the vLLM upstream's own published ``/v1``.
        """
        if is_reservation(deployment):
            # A reservation holds a GPU but runs no server, so there is nothing to
            # probe — it is "ready" the moment placement assigned it a GPU.
            return Readiness(True, 'gpu reserved (no server to probe)')
        if deployment.id not in self.observe():
            failure = self.startup_failure(deployment)
            if failure is not None:
                return Readiness(False, failure, fatal=True)
            return Readiness(False, 'container not running')
        if deployment.engine == breeze.ENGINE:
            ok, reason = breeze.ready(deployment, self.http)
            return Readiness(ok, reason)
        served = deployment.served.get(endpoint) or {}
        protocol = served.get('protocol') or 'chat'
        if deployment.engine == 'ollama':
            # An Ollama daemon loads tags lazily; make the declared tag present
            # first (this also confirms the daemon is up).
            error = self._ensure_ollama_tag(deployment, endpoint)
            if error:
                return Readiness(False, error)
            protocol = 'chat'  # Ollama's OpenAI surface is chat
        if self.litellm:
            # The alias must be routable (require_listed) AND actually serve
            # A real generation is required; listing alone is trivially true here.
            ok, reason = openai_ready(
                base_url=f'http://127.0.0.1:{self.litellm_port}/v1',
                headers={'Authorization': f'Bearer {self.gateway.master_key()}'},
                model=endpoint,
                protocol=protocol,
                require_listed=True,
                require_generation=True,
                http=self.http,
            )
            return Readiness(ok, reason)
        # No gateway: probe the engine's own published API. Ollama loads on first
        # request, so the pull above is the readiness we can confirm for it; an
        # OpenAI-compatible upstream we probe directly with a real generation.
        if deployment.engine == 'ollama':
            return Readiness(True, 'ollama tag pulled')
        base = self._published_v1_url(deployment)
        if base is None:
            return Readiness(False, f'{deployment.engine} upstream has no published port yet')
        ok, reason = openai_ready(
            base_url=base,
            model=served.get('served_model_name') or endpoint,
            protocol=protocol,
            require_listed=False,
            require_generation=True,
            http=self.http,
        )
        return Readiness(ok, reason)

    def down(self) -> None:
        """Tear the whole project down (for an explicit stop)."""
        if self.compose_file.exists():
            self._compose(['down', '--remove-orphans'])
