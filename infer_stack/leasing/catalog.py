"""The serving catalog: the declarative input to the leasing controller.

This is the new, version-controlled, lifecycle-free description of *what can be
served* (the redesign demotes the old "profiles" singleton; see
``dev/infer-stack-redesign-critique.md`` §9). It parses a ``catalog.yaml`` into
typed specs and resolves an endpoint or bundle name into the
:class:`~infer_stack.leasing.models.EndpointRequest` objects the ledger already
consumes — so the catalog never has to know about leases, demand, or backends.

Schema (all sections optional except as referenced)::

    models:                 # vLLM models (what exists)
      qwen-coder-32b:
        source: hf://Qwen/Qwen2.5-Coder-32B-Instruct
        revision: main
        quantization: null
        dtype: null

    endpoints:              # served API names (what users ask for)
      qwen-coder:
        model: qwen-coder-32b
        engine: vllm
        runtime: {tensor_parallel_size: 1, max_model_len: 32768}
        # attention_backend: forwarded as the VLLM_ATTENTION_BACKEND env var
        # (not a CLI flag); part of the compat key, so distinct backends don't
        # coalesce. e.g. TORCH_SDPA / XFORMERS / FLASH_ATTN / FLASHINFER.
        #   runtime: {attention_backend: TORCH_SDPA}
        # kubeai backend only: which KubeAI resourceProfiles entry serves this
        # endpoint (GPU count is appended automatically from tp*pp*dp); falls
        # back to `config set kubeai_resource_profile <name>`.
        #   runtime: {resource_profile: nvidia-gpu-rtx-4090, ...}
        # compose backend only: the container's /dev/shm (Docker's default is
        # 64 MiB; vLLM's workers share memory when a model spans GPUs). Not
        # set, nothing is rendered; KubeAI mounts a memory-backed /dev/shm.
        #   runtime: {tensor_parallel_size: 4, shm_size: 16g}
        # An image with its own launcher (Compose only), described in data;
        # see infer_stack/leasing/launch.py for the fields and templates.
        #   runtime: {image: ..., command: [single],
        #             env: {MAX_LEN: '{max_model_len}', SPEC: mtp},
        #             mounts: {/cache: my-model/cache}}
        sharing: {mode: shared-compatible}
        reclaim: {policy: stop}  # default; keep-warm is explicit opt-in
        protocol: chat        # 'chat' (default) or 'completions' — which OpenAI
                              # surface the readiness probe (and clients) use; a
                              # completions-only model needs protocol: completions
        # VRAM eligibility (docs/planning/vram-aware-placement.md): each GPU
        # this endpoint lands on must have at least this much memory (per tp
        # shard). Absent -> every GPU is eligible (legacy behavior). A best
        # guess is fine: too high wastes a small GPU, too low is caught by a
        # guided OOM error; the weight-bytes floor (Phase 3) clamps unsound
        # guesses.
        #   placement: {min_vram_gib: 24}
        # Optional exact local override (normally set from the TUI):
        #   placement: {gpu_indices: [1]}
        # For a specialized image that intentionally offloads most weights
        # into CPU RAM, the on-disk checkpoint size is NOT a VRAM lower bound.
        # Opt out of that heuristic while still declaring the real GPU floor:
        #   placement: {min_vram_gib: 23, weight_floor: false}
      qwen-small:
        engine: ollama
        host: local-ollama
        model: qwen3.5:4b
      # An OpenAI-compatible server that already runs elsewhere: no model
      # entry, no lease; the LiteLLM front door routes the alias to it, sending
      # the key held in the named variable (`infer-stack env NAME=...`).
      # Reached with `infer-stack access` or `run`, not `acquire`.
      qwen-remote:
        external:
          api_base: http://gpu-box:8000/v1
          model: Qwen/Qwen3-32B      # what that server expects as `model`
          api_key_env: REMOTE_QWEN_KEY
        protocol: chat

    runtime_hosts:          # Ollama daemons (one daemon, many tags)
      local-ollama:
        engine: ollama
        placement: {gpu_indices: [1]}
        settings: {keep_alive: 2m, num_parallel: 1, max_loaded_models: 2}
        storage: {model_store: shared-ollama-store}

    bundles:                # convenience: a named list of endpoints
      draft-and-verify: [draft-model, verifier-model]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import breeze
from .launch import (
    OPENAI_SERVER_ENGINES, VLLM, catalog_engine, effective_max_model_len,
    launch_identity, translate_legacy,
)
from .endpoints import ExternalTarget, ManagedTarget, ResolvedEndpoint, external_errors
from .models import (
    EndpointRequest,
    Sharing,
    ollama_structural,
    vllm_structural,
)

OLLAMA = 'ollama'

DEFAULT_RECLAIM = 'stop'


#: How many names a did-you-mean offers.
MAX_SUGGESTIONS = 5


def near_misses(name: str, known) -> list[str]:
    """Plausible intended names for ``name``, best first.

    Edit distance alone fails both ways. A name that is part of a longer one
    -- ``qwen3.8`` against ``qwen3.8-27b-dbirks-hyperqwen`` -- scores far below
    any useful cutoff because of the length gap, while unrelated short names in
    a uniformly named catalog can clear a low cutoff on shared punctuation. So
    containment (case-insensitive) comes first, then close matches at 0.75.

    Example:
        >>> known = ['qwen3.8-27b-dbirks-hyperqwen', 'qwen3.5-9b', 'gemma4-31b']
        >>> near_misses('Qwen3.8', known)
        ['qwen3.8-27b-dbirks-hyperqwen']
        >>> near_misses('gemma4-31', known)
        ['gemma4-31b']
        >>> near_misses('qwen3.5-9c', known)
        ['qwen3.5-9b']
        >>> near_misses('llama', known)
        []
    """
    import difflib

    known = list(known)
    lowered = name.lower()
    contained = [
        candidate for candidate in known
        if lowered and (lowered in candidate.lower() or candidate.lower() in lowered)
    ]
    close = difflib.get_close_matches(name, known, n=MAX_SUGGESTIONS, cutoff=0.75)
    ordered = contained + [c for c in close if c not in contained]
    return ordered[:MAX_SUGGESTIONS]


class CatalogError(ValueError):
    """Raised when a catalog is structurally invalid or has dangling refs."""


@dataclass
class ModelSpec:
    """A vLLM model: what exists, independent of how it is run."""

    name: str
    source: str
    revision: str | None = None
    quantization: str | None = None
    dtype: str | None = None

    @property
    def hf_model_id(self) -> str:
        """The Hugging Face id (``source`` minus any ``hf://`` scheme)."""
        if '://' in self.source:
            return self.source.split('://', 1)[1]
        return self.source


@dataclass
class RuntimeHostSpec:
    """A long-running engine instance. Today only Ollama needs an explicit one
    (one daemon serves many tags); vLLM hosts are synthesized per endpoint."""

    name: str
    engine: str
    gpu_indices: list[int] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    model_store: str | None = None
    image: str | None = None


@dataclass
class EndpointSpec:
    """A served API name → (model/tag, engine, runtime, sharing policy)."""

    name: str
    engine: str
    model: str
    host: str | None = None
    runtime: dict[str, Any] = field(default_factory=dict)
    sharing: str = Sharing.SHARED
    reclaim: str = DEFAULT_RECLAIM
    #: The upstream model name the engine serves (``--served-model-name``);
    #: YAML ``served_name`` or its older spelling ``public_name``. Defaults to
    #: the endpoint alias, which is the public name.
    served_name: str | None = None
    # OpenAI surface the readiness probe (and clients) should use: 'chat' hits
    # /chat/completions, 'completions' hits /completions. A completions-only
    # model never answers a chat probe, so this must match how it is served.
    protocol: str = 'chat'
    # Per-request wire levels understood by this endpoint's chat template.
    # This is metadata, not a model launch parameter.
    reasoning_efforts: tuple[str, ...] = ()
    # Placement constraints / operator overrides (vllm only; validated in
    # errors()). ``min_vram_gib`` is the portable eligibility declaration;
    # ``gpu_indices`` is an optional exact local pin from the TUI/CLI.
    placement: dict[str, Any] = field(default_factory=dict)
    #: An OpenAI-compatible server that already runs (``external:``), or
    #: ``None`` for a runtime infer-stack realizes. Ownership, not an engine.
    external: ExternalTarget | None = None
    #: The endpoint's mapping as written, for validating an external one.
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    # Optional client completion ceiling; not part of runtime capacity.
    max_output_tokens: int | None = None
    # Explicit client capability, not inferred from a model name.
    supports_vision: bool | None = None


def _parse_sharing(value: Any) -> str:
    if value is None:
        return Sharing.SHARED
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get('mode', Sharing.SHARED)
    raise CatalogError(f'invalid sharing spec: {value!r}')


def _parse_reclaim(value: Any) -> str:
    if value is None:
        return DEFAULT_RECLAIM
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get('policy', DEFAULT_RECLAIM)
    raise CatalogError(f'invalid reclaim spec: {value!r}')


def _parse_protocol(value: Any) -> str:
    if value is None:
        return 'chat'
    if value in ('chat', 'completions', 'speech'):
        return value
    raise CatalogError(
        f"invalid protocol {value!r} (use 'chat', 'completions' or 'speech')"
    )


#: Keys the endpoint-level ``placement`` block accepts. Deliberately strict —
#: an unknown key is a typo (min_vram_gb) that would otherwise silently mean
#: "no constraint", which on a heterogeneous host means an OOM later.
PLACEMENT_KEYS = frozenset({'min_vram_gib', 'gpu_indices', 'node', 'pool', 'weight_floor'})


def _placement_errors(ep: EndpointSpec) -> list[str]:
    """Validate placement for managed OpenAI-compatible endpoints."""
    if not ep.placement:
        return []
    errors: list[str] = []
    if ep.engine not in (*OPENAI_SERVER_ENGINES, breeze.ENGINE):
        errors.append(
            f"endpoint '{ep.name}': 'placement' is only supported on vllm or llama.cpp "
            f"endpoints (engine is '{ep.engine}'); Ollama daemons pin via "
            f"their runtime_host's placement.gpu_indices"
        )
        return errors
    unknown = sorted(set(ep.placement) - PLACEMENT_KEYS)
    if unknown:
        errors.append(
            f"endpoint '{ep.name}': unknown placement key(s) {unknown} "
            f"(supported: {sorted(PLACEMENT_KEYS)})"
        )
    value = ep.placement.get('min_vram_gib')
    from .cluster_placement import validate
    errors.extend(f"endpoint '{ep.name}': {e}" for e in validate(ep.placement))
    if value is not None:
        if not isinstance(value, (int, float)) or isinstance(value, bool) \
                or value <= 0:
            errors.append(
                f"endpoint '{ep.name}': placement.min_vram_gib must be a "
                f"positive number of GiB, got {value!r}"
            )
    weight_floor = ep.placement.get('weight_floor')
    if weight_floor is not None and type(weight_floor) is not bool:
        errors.append(
            f"endpoint '{ep.name}': placement.weight_floor must be a boolean"
        )
    indices = ep.placement.get('gpu_indices')
    if indices is not None:
        if not isinstance(indices, list) or not indices:
            errors.append(
                f"endpoint '{ep.name}': placement.gpu_indices must be a "
                "non-empty list of GPU indices (omit it for auto placement)"
            )
        elif any(
            not isinstance(i, int) or isinstance(i, bool) or i < 0
            for i in indices
        ):
            errors.append(
                f"endpoint '{ep.name}': placement.gpu_indices must contain "
                f"only non-negative integers, got {indices!r}"
            )
        elif len(indices) != len(set(indices)):
            errors.append(
                f"endpoint '{ep.name}': placement.gpu_indices contains "
                f"duplicates: {indices!r}"
            )
        else:
            rt = ep.runtime
            try:
                sizes = [
                    int(rt.get('tensor_parallel_size', 1) or 1),
                    int(rt.get('pipeline_parallel_size', 1) or 1),
                    int(rt.get('data_parallel_size', 1) or 1),
                ]
            except (TypeError, ValueError):
                sizes = []
            if sizes and all(n > 0 for n in sizes):
                required = sizes[0] * sizes[1] * sizes[2]
                if len(indices) != required:
                    errors.append(
                        f"endpoint '{ep.name}': placement.gpu_indices has "
                        f"{len(indices)} GPU(s), but its tp*pp*dp runtime "
                        f"requires exactly {required}"
                    )
    return errors


def _runtime_errors(ep: EndpointSpec) -> list[str]:
    """Validate the generic launch fields (see :mod:`.launch`) and ``shm_size``.

    >>> ep = EndpointSpec(name='e', engine='vllm', model='m', runtime={'shm_size': '16g'})
    >>> _runtime_errors(ep)
    []
    >>> ep.runtime['shm_size'] = 'lots'
    >>> _runtime_errors(ep)[0].split(':')[0]
    "endpoint 'e'"
    """
    import re

    from .launch import launch_errors

    errors = launch_errors(ep.name, ep.engine, ep.runtime)
    from .serving_policy import policy
    try:
        policy(ep.runtime)
    except ValueError as ex:
        errors.append(f"endpoint '{ep.name}': {ex}")
    shm = (ep.runtime or {}).get('shm_size')
    if shm is not None:
        if ep.engine not in OPENAI_SERVER_ENGINES:
            errors.append(f"endpoint '{ep.name}': runtime.shm_size is for managed OpenAI-compatible "
                          'endpoints')
        elif not re.fullmatch(r'\d+(\.\d+)?\s*[kmg]?b?', str(shm), re.IGNORECASE):
            errors.append(f"endpoint '{ep.name}': runtime.shm_size must be a size "
                          f"such as 16g or 8gb, not {shm!r}")
    return errors


def expand_endpoint_names(bundles: dict[str, list[str]], names: list[str]) -> list[str]:
    """Expand bundles, preserving first occurrence order."""
    ordered: list[str] = []
    for name in names:
        for member in bundles.get(name, [name]):
            if member not in ordered:
                ordered.append(member)
    return ordered


def resolve_endpoint_requests(resolve_endpoint, bundles: dict[str, list[str]],
                      names: list[str], sharing: str | None) -> list[EndpointRequest]:
    """One managed-endpoint -> ledger-request path for Catalog and unions."""
    try:
        return [
            resolve_endpoint(name).to_request(sharing_override=sharing)
            for name in expand_endpoint_names(bundles, names)
        ]
    except ValueError as ex:  # an external member has no lease request
        raise CatalogError(str(ex)) from ex


@dataclass
class Catalog:
    """A parsed, validated serving catalog."""

    models: dict[str, ModelSpec] = field(default_factory=dict)
    endpoints: dict[str, EndpointSpec] = field(default_factory=dict)
    hosts: dict[str, RuntimeHostSpec] = field(default_factory=dict)
    bundles: dict[str, list[str]] = field(default_factory=dict)
    #: The mapping it was parsed from, so it can be published into a profile
    #: (see leasing/profile.py). Set by :meth:`from_dict`; ignored by equality.
    source: dict[str, Any] | None = field(default=None, compare=False, repr=False)

    # -- construction ------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Catalog:
        """Parse and validate a catalog mapping.

        Example:
            >>> cat = Catalog.from_dict({
            ...     'models': {'m': {'source': 'hf://org/m'}},
            ...     'endpoints': {
            ...         'e': {'engine': 'vllm', 'model': 'm',
            ...               'runtime': {'max_model_len': 8192}}},
            ... })
            >>> req = cat.resolve_endpoint('e').to_request()
            >>> req.engine, req.capacity
            ('vllm', {'max_model_len': 8192})
        """
        data = data or {}
        models = {
            name: ModelSpec(
                name=name,
                source=spec['source'],
                revision=spec.get('revision'),
                quantization=spec.get('quantization'),
                dtype=spec.get('dtype'),
            )
            for name, spec in (data.get('models') or {}).items()
        }
        hosts = {}
        for name, spec in (data.get('runtime_hosts') or {}).items():
            spec = spec or {}
            hosts[name] = RuntimeHostSpec(
                name=name,
                engine=spec.get('engine', OLLAMA),
                gpu_indices=list((spec.get('placement') or {}).get('gpu_indices', [])),
                settings=dict(spec.get('settings') or {}),
                model_store=(spec.get('storage') or {}).get('model_store'),
                image=spec.get('image'),
            )
        endpoints = {}
        for name, spec in (data.get('endpoints') or {}).items():
            spec = spec or {}
            if 'external' in spec:
                ext = spec.get('external')
                endpoints[name] = EndpointSpec(
                    name=name, engine='', model='',
                    protocol=_parse_protocol(spec.get('protocol')),
                    external=(ExternalTarget(
                        api_base=str(ext.get('api_base') or ''),
                        model=str(ext.get('model') or ''),
                        api_key_env=ext.get('api_key_env'),
                        supports_vision=spec.get('supports_vision'))
                        if isinstance(ext, dict) else None),
                    raw=dict(spec),
                    supports_vision=spec.get('supports_vision'),
                )
                continue
            runtime = translate_legacy(dict(spec.get('runtime') or {}))
            endpoints[name] = EndpointSpec(
                name=name,
                engine=catalog_engine(spec.get('engine', VLLM), runtime),
                # Absent reads as empty, which is exactly what `errors()`
                # reports as "needs a 'model'".
                model=spec.get('model') or '',
                host=spec.get('host'),
                # A pre-generic `serve_recipe` is read as the fields it meant.
                runtime=runtime,
                sharing=_parse_sharing(spec.get('sharing')),
                reclaim=_parse_reclaim(spec.get('reclaim')),
                served_name=spec.get('served_name') or spec.get('public_name'),
                protocol=_parse_protocol(spec.get('protocol')),
                reasoning_efforts=tuple(spec.get('reasoning_efforts') or ())
                    if isinstance(spec.get('reasoning_efforts'), (list, tuple)) else (),
                placement=dict(spec.get('placement') or {}),
                raw=dict(spec),
                max_output_tokens=spec.get('max_output_tokens'),
                supports_vision=spec.get('supports_vision'),
            )
        bundles = {
            name: list(members or [])
            for name, members in (data.get('bundles') or {}).items()
        }
        catalog = cls(
            models=models, endpoints=endpoints, hosts=hosts, bundles=bundles
        )
        catalog.validate()
        import copy

        catalog.source = copy.deepcopy(data)
        return catalog

    @classmethod
    def load(cls, path: str | Path) -> Catalog:
        text = Path(path).expanduser().read_text()
        return cls.from_dict(yaml.safe_load(text))

    # -- validation --------------------------------------------------------

    def validate(self) -> None:
        """Check engine values and cross-references; raise if any are wrong."""
        errors = self.errors()
        if errors:
            raise CatalogError('; '.join(errors))

    def errors(self) -> list[str]:
        errors: list[str] = []
        for ep in self.endpoints.values():
            if ('served_name' in ep.raw and 'public_name' in ep.raw
                    and ep.raw.get('served_name') != ep.raw.get('public_name')):
                errors.append(
                    f"endpoint {ep.name!r} sets both 'served_name' and legacy "
                    f"'public_name' differently; keep only 'served_name'"
                )
            if ep.protocol == breeze.PROTOCOL and ep.engine != breeze.ENGINE:
                errors.append(f"endpoint '{ep.name}': speech currently requires engine: breeze")
            if 'external' in ep.raw:
                errors.extend(external_errors(ep.name, ep.raw, ep.raw.get('external')))
                continue
            if ep.engine in (*OPENAI_SERVER_ENGINES, breeze.ENGINE):
                if not ep.model:
                    errors.append(
                        f"endpoint '{ep.name}' ({ep.engine}) needs a 'model'"
                    )
                elif ep.model not in self.models:
                    errors.append(
                        f"endpoint '{ep.name}' ({ep.engine}) references unknown "
                        f"model '{ep.model}'"
                    )
            elif ep.engine == OLLAMA:
                if not ep.host:
                    errors.append(
                        f"endpoint '{ep.name}' (ollama) needs a 'host'"
                    )
                elif ep.host not in self.hosts:
                    errors.append(
                        f"endpoint '{ep.name}' (ollama) references unknown "
                        f"host '{ep.host}'"
                    )
                if not ep.model:
                    errors.append(
                        f"endpoint '{ep.name}' (ollama) needs a 'model' tag"
                    )
            else:
                errors.append(
                    f"endpoint '{ep.name}' has unknown engine '{ep.engine}'"
                )
            if ep.supports_vision is not None:
                from ..vision import projector_disabled
                if (type(ep.supports_vision) is not bool
                        or ep.engine not in OPENAI_SERVER_ENGINES or ep.protocol != 'chat'):
                    errors.append(f"endpoint '{ep.name}': supports_vision must be a boolean "
                                  'on an OpenAI-compatible chat endpoint')
                elif (ep.supports_vision and ep.engine == 'llama.cpp'
                      and projector_disabled(ep.runtime)):
                    errors.append(f"endpoint '{ep.name}': supports_vision conflicts with --no-mmproj")
            if ep.max_output_tokens is not None:
                limit = ep.max_output_tokens
                window = effective_max_model_len(ep.runtime)
                if (ep.engine not in OPENAI_SERVER_ENGINES
                        or type(limit) is not int or limit <= 0):
                    errors.append(
                        f"endpoint '{ep.name}': max_output_tokens must be a positive "
                        'integer on a managed OpenAI-compatible endpoint'
                    )
                elif type(window) is int and limit > window:
                    errors.append(
                        f"endpoint '{ep.name}': max_output_tokens ({limit}) exceeds "
                        f'the context window ({window})'
                    )
            if 'reasoning_efforts' in ep.raw:
                levels = ep.raw['reasoning_efforts']
                from .reasoning import EFFORT_LEVELS
                allowed = EFFORT_LEVELS
                if (ep.engine not in OPENAI_SERVER_ENGINES or ep.protocol != 'chat'
                    or not isinstance(levels, list) or not levels
                    or any(not isinstance(v, str) or v not in allowed for v in levels)
                    or len(set(levels)) != len(levels)):
                    errors.append(
                        f"endpoint '{ep.name}': reasoning_efforts must be a nonempty "
                        'list of distinct OpenAI reasoning effort levels '
                        '(none, minimal, low, medium, high, xhigh, max) '
                        'on a managed OpenAI-compatible chat endpoint; declare only levels your template supports'
                    )
            errors.extend(_placement_errors(ep))
            if ep.engine == breeze.ENGINE:
                errors.extend(breeze.errors(ep, self.models.get(ep.model)))
            else:
                errors.extend(_runtime_errors(ep))
        for bundle, members in self.bundles.items():
            for member in members:
                if member not in self.endpoints:
                    errors.append(
                        f"bundle '{bundle}' references unknown endpoint "
                        f"'{member}'"
                    )
        return errors

    # -- resolution --------------------------------------------------------

    def _unknown_endpoint_error(self, name: str) -> CatalogError:
        """A helpful error for a name that isn't an endpoint.

        You acquire *endpoints*, not models — a common slip is to pass a
        model name (``qwen05``) instead of one of its endpoints (``qwen05-1``).
        Recognize that case and point at the endpoints that run the model;
        otherwise fall back to a did-you-mean over the known endpoints/bundles.
        """
        if name in self.models:
            serving = sorted(
                n for n, ep in self.endpoints.items() if ep.model == name
            )
            if serving:
                return CatalogError(
                    f"'{name}' is a model, not an endpoint — you bring up an "
                    f"endpoint that runs it. Endpoints for '{name}': "
                    f"{', '.join(serving)}  (e.g. `infer-stack acquire "
                    f"{serving[0]}`)."
                )
            return CatalogError(
                f"'{name}' is a model with no endpoints yet — add one with "
                f"`infer-stack catalog endpoint add --model {name}` "
                f"(it defaults to the endpoint name '{name}-1')."
            )

        close = near_misses(name, list(self.endpoints) + list(self.bundles))
        if close:
            return CatalogError(
                f"unknown endpoint '{name}' — did you mean: "
                f"{', '.join(close)}?"
            )
        if self.endpoints:
            return CatalogError(
                f"unknown endpoint '{name}'. Available endpoints: "
                f"{', '.join(sorted(self.endpoints))}  "
                f"(`infer-stack catalog show` for details)."
            )
        return CatalogError(
            f"unknown endpoint '{name}' — the catalog has no endpoints yet "
            f"(add one with `infer-stack catalog endpoint add …`)."
        )

    def resolve_endpoint(
        self, name: str, *, sharing: str | None = None
    ) -> ResolvedEndpoint:
        """What endpoint ``name`` means: a :class:`ResolvedEndpoint`.

        A managed target carries the catalog's request; ``to_request`` gives
        the ledger's. ``sharing`` (from before ``to_request`` took the
        override) is applied to that request when given.
        """
        if name not in self.endpoints:
            raise self._unknown_endpoint_error(name)
        ep = self.endpoints[name]
        if ep.external is not None:
            return ResolvedEndpoint(ep.name, ep.protocol, ep.external)
        share = sharing or ep.sharing
        if ep.engine in OPENAI_SERVER_ENGINES:
            request = self._resolve_openai_server(ep, share)
        elif ep.engine == breeze.ENGINE:
            request = breeze.request(ep, self.models[ep.model], share)
        elif ep.engine == OLLAMA:
            request = self._resolve_ollama(ep, share)
        else:
            raise CatalogError(
                f"endpoint '{name}' has unknown engine '{ep.engine}'"
            )
        return ResolvedEndpoint(ep.name, ep.protocol, ManagedTarget(request))

    def expand(self, names: list[str]) -> list[str]:
        """Endpoint names for a mix of endpoint and bundle names."""
        return expand_endpoint_names(self.bundles, names)

    def resolve(self, names: list[str]) -> list[ResolvedEndpoint]:
        """The meanings of a mix of endpoint and bundle names."""
        return [self.resolve_endpoint(n) for n in self.expand(names)]

    def resolve_requests(
        self, names: list[str], *, sharing: str | None = None
    ) -> list[EndpointRequest]:
        """Ledger requests for endpoint/bundle names (managed members only)."""
        return resolve_endpoint_requests(self.resolve_endpoint, self.bundles, names, sharing)

    #: The name from before :meth:`resolve_requests`; kept for its callers.
    resolve_names = resolve_requests

    def _resolve_openai_server(
        self, ep: EndpointSpec, sharing: str
    ) -> EndpointRequest:
        model = self.models[ep.model]
        rt = ep.runtime
        served_name = ep.served_name or ep.name
        gpu_indices = ep.placement.get('gpu_indices')
        structural = vllm_structural(
            model_ref=model.source,
            revision=model.revision,
            quantization=model.quantization,
            dtype=model.dtype,
            tensor_parallel_size=rt.get('tensor_parallel_size', 1),
            pipeline_parallel_size=rt.get('pipeline_parallel_size', 1),
            data_parallel_size=rt.get('data_parallel_size', 1),
            image=rt.get('image'),
            chat_template=rt.get('chat_template'),
            trust_remote_code=rt.get('trust_remote_code', False),
            lora_adapters=rt.get('lora_adapters'),
            attention_backend=rt.get('attention_backend'),
            served_name=served_name,
            gpu_indices=gpu_indices,
            launch=launch_identity(rt),
        )
        structural['engine'] = ep.engine
        from .serving_policy import identity
        scaling = identity(rt)
        if scaling:
            structural['serving_policy'] = scaling
        cluster = {k: ep.placement[k] for k in ('node', 'pool') if k in ep.placement}
        if cluster:
            structural['cluster_placement'] = cluster
        capacity: dict[str, Any] = {}
        if rt.get('max_model_len') is not None:
            capacity['max_model_len'] = rt['max_model_len']
        spec = {
            'engine': ep.engine,
            'hf_model_id': model.hf_model_id,
            'served_model_name': served_name,
            # Model-level serving knobs: they are part of the compat key above
            # (they distinguish deployments), so they MUST also reach the
            # rendered command — a deployment keyed on quantization=awq that
            # serves the full-precision default would OOM with no warning.
            'revision': model.revision,
            'quantization': model.quantization,
            'dtype': model.dtype,
            'runtime': dict(rt),
            'reclaim': ep.reclaim,
        }
        if ep.placement:
            # Portable eligibility (min_vram_gib) is not deployment identity,
            # but an explicit gpu_indices override is (threaded into the
            # structural key above). Both ride the spec so the placer can
            # enforce them. Only set when non-empty so existing catalogs keep
            # byte-identical specs.
            spec['placement'] = dict(ep.placement)
        served: dict[str, Any] = {
            'served_model_name': served_name,
            'hf_model_id': model.hf_model_id,
            'protocol': ep.protocol,
            # Per-endpoint contract, not deployment capacity. Shared-compatible
            # acquisition may place this alias on a larger already-running
            # deployment, so keep the requested/effective window with the
            # alias instead of re-deriving it from the deployment later.
            'max_input_tokens': effective_max_model_len(rt),
        }
        if ep.max_output_tokens is not None:
            served['max_output_tokens'] = ep.max_output_tokens
        if ep.supports_vision is not None:
            served['supports_vision'] = ep.supports_vision
        if ep.reasoning_efforts:
            served['reasoning_efforts'] = list(ep.reasoning_efforts)
        return EndpointRequest(
            endpoint=ep.name,
            engine=ep.engine,
            structural=structural,
            capacity=capacity,
            sharing=sharing,
            spec=spec,
            served=served,
        )

    def _resolve_ollama(
        self, ep: EndpointSpec, sharing: str
    ) -> EndpointRequest:
        # `errors()` reports a hostless ollama endpoint, but resolution can be
        # reached without validating first, and a KeyError on None reads as an
        # infer-stack bug rather than a catalog one.
        if not ep.host:
            raise CatalogError(
                f"endpoint '{ep.name}' (ollama) needs a 'host'"
            )
        host = self.hosts[ep.host]
        settings = host.settings
        structural = ollama_structural(
            host=host.name,
            gpu_indices=host.gpu_indices,
            keep_alive=settings.get('keep_alive'),
            num_parallel=settings.get('num_parallel'),
            max_loaded_models=settings.get('max_loaded_models'),
            model_store=host.model_store,
        )
        spec = {
            'engine': OLLAMA,
            'host': host.name,
            'image': host.image,
            'gpu_indices': host.gpu_indices,
            'settings': dict(settings),
            'model_store': host.model_store,
            'reclaim': ep.reclaim,
        }
        served = {'model': ep.model}
        return EndpointRequest(
            endpoint=ep.name,
            engine=OLLAMA,
            structural=structural,
            capacity={},
            sharing=sharing,
            spec=spec,
            served=served,
            host=host.name,
        )
