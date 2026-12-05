"""Launch fields for a managed OpenAI-compatible server.

An image with its own launcher is configured through ``runtime``.
For llama.cpp, supply the image and command explicitly.

``command``
    The container command, replacing the stock ``MODEL --host --port <vLLM
    flags>``. With it set, infer-stack passes the engine nothing else: the
    image's launcher reads what it needs from ``command`` and ``env``.
``env``
    Container environment. Values are written as strings: numbers as
    written, booleans as ``true``/``false``. A ``$`` is literal (never Compose
    interpolation, so the managed ``.env`` secrets cannot leak in).
``mounts``
    ``{container path: subdirectory}`` persisted under infer-stack's runtime
    data directory, for an image that keeps prepared weights or caches
    outside vLLM's usual ``/root/.cache``. With ``command`` set they are the
    only mounts (such an image does not use vLLM's caches); on the stock
    command they are added to them.
``compose``
    Compose-only container options. ``init`` runs Docker's signal-forwarding,
    process-reaping init. ``ipc``, ``cap_add``, and ``ulimits`` configure host
    IPC, SYS_PTRACE, and memlock/stack limits. Kubernetes never inherits these
    Docker-specific settings.
``extra_args``
    Extra vLLM flags appended to the stock command (after infer-stack's own,
    so a repeated flag takes the extra value). Not allowed with ``command``.

``command`` and ``env`` values may use ``{max_model_len}``,
``{gpu_memory_utilization}``, ``{served_model_name}`` and ``{port}``. Those
are values infer-stack itself relies on -- capacity, routing, the port it
probes -- so a launcher that takes them through its own variables stays in
step when the endpoint is edited. Other braces are left alone.

Launch fields contribute to deployment identity so each distinct command
runs with its own configuration.
"""

from __future__ import annotations

import copy
import re
from pathlib import PurePosixPath
from typing import Any

VLLM = 'vllm'
LLAMA_CPP = 'llama.cpp'
OPENAI_SERVER_ENGINES = (VLLM, LLAMA_CPP)


def catalog_engine(engine: str, runtime: dict[str, Any]) -> str:
    """Recognize the official llama.cpp image in older custom-launch catalogs."""
    image = str(runtime.get('image') or '')
    repository = image.partition('@')[0].partition(':')[0]
    if engine == VLLM and runtime.get('command') and repository == 'ghcr.io/ggml-org/llama.cpp':
        return LLAMA_CPP
    return engine


#: The fields this module owns, in the order they are documented.
LAUNCH_FIELDS = ('command', 'env', 'mounts', 'extra_args', 'compose')

#: The port every engine container serves on (what routing and probes use).
ENGINE_PORT = 8000

#: Environment infer-stack sets or relies on itself. An endpoint may not set
#: these: the token is a managed secret, the attention backend has its own
#: field, and GPU visibility is decided by placement.
RESERVED_ENV = frozenset({
    'HF_TOKEN', 'VLLM_ATTENTION_BACKEND', 'CUDA_VISIBLE_DEVICES',
    'NVIDIA_VISIBLE_DEVICES',
})

#: vLLM flags infer-stack renders from fields it also acts on (routing, GPU
#: count, capacity). Repeating one in ``extra_args`` would make the process
#: disagree with the ledger, so it is refused rather than left to last-wins.
IDENTITY_FLAGS = frozenset({
    '--served-model-name', '--tensor-parallel-size', '-tp',
    '--pipeline-parallel-size', '-pp', '--data-parallel-size', '-dp',
    '--max-model-len',
})

#: vLLM serving defaults: what infer-stack launches with when an endpoint's
#: runtime does not set a knob. :func:`effective_max_model_len` is the one
#: derivation of the effective ``max_model_len``: it must equal the value
#: that ends up on the engine's command line, because it is also advertised
#: to clients (LiteLLM ``model_info.max_input_tokens``).
VLLM_DEFAULT_MAX_MODEL_LEN: int = 8192
VLLM_DEFAULTS = {
    'gpu_memory_utilization': 0.9,
    'max_model_len': VLLM_DEFAULT_MAX_MODEL_LEN,
    'max_num_batched_tokens': 8192,
    'max_num_seqs': 256,
}

_TEMPLATE = re.compile(r'\{(max_model_len|gpu_memory_utilization|served_model_name|port)\}')
_ENV_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

#: The one named recipe that existed before these fields, translated where a
#: catalog is read. Nothing new should produce ``serve_recipe``.
LEGACY_RECIPES = {
    'hyperqwen-3090-single': {
        'command': ['single'],
        'env': {
            'PORT': '{port}',
            'SPEC': 'dflash2',
            'CTX': 'fast',
            'MAX_LEN': '{max_model_len}',
            'GPU_UTIL': '{gpu_memory_utilization}',
            'EXTRA_ARGS': '--served-model-name={served_model_name}',
        },
        'mounts': {
            '/app/models': 'hyperqwen/qwen3.8-27b/models',
            '/cache': 'hyperqwen/qwen3.8-27b/cache',
        },
    },
}


def translate_legacy(runtime: dict[str, Any]) -> dict[str, Any]:
    """``runtime`` with a known ``serve_recipe`` replaced by the generic fields.

    Fields the catalog already sets win. ``PREFIX_CACHE`` follows
    ``enable_prefix_caching`` exactly as the recipe did. An unknown recipe is
    left in place for :func:`launch_errors` to report.
    """
    recipe = runtime.get('serve_recipe')
    if recipe not in LEGACY_RECIPES:
        return runtime
    out = {k: v for k, v in runtime.items() if k != 'serve_recipe'}
    for key, value in LEGACY_RECIPES[recipe].items():
        if key not in out:
            out[key] = dict(value) if isinstance(value, dict) else list(value)
    if 'env' in out and 'PREFIX_CACHE' not in out['env']:
        out['env'] = {**out['env'],
                      'PREFIX_CACHE': '1' if runtime.get('enable_prefix_caching') else '0'}
    return out


def effective_max_model_len(runtime: dict[str, Any] | None) -> int:
    """The ``--max-model-len`` a vLLM deployment runs with.

    The runtime's ``max_model_len`` when set (a legacy ``serve_recipe``
    translated first, exactly as the launch does; the translation is
    idempotent, so an already-translated runtime is fine), else the engine
    default. This is the single derivation of an endpoint/runtime's effective
    window: it launches a newly created deployment and seeds that endpoint's
    LiteLLM ``model_info.max_input_tokens`` contract. Capacity subsumption may
    later serve a smaller endpoint from a larger compatible deployment; in
    that case the endpoint correctly keeps the smaller contract. Nothing is
    coerced beyond the value itself.

    Example:
        >>> effective_max_model_len({'max_model_len': 262144})
        262144
        >>> effective_max_model_len({'tensor_parallel_size': 2})
        8192
        >>> effective_max_model_len(None)
        8192
    """
    value = (translate_legacy(runtime or {}) or {}).get('max_model_len')
    return VLLM_DEFAULT_MAX_MODEL_LEN if value is None else value


def launch_errors(name: str, engine: str, runtime: dict[str, Any]) -> list[str]:
    """Problems with an endpoint's launch fields, as catalog error strings."""
    where = f"endpoint '{name}'"
    errors: list[str] = []
    if 'serve_recipe' in runtime:
        errors.append(
            f"{where}: unknown runtime.serve_recipe {runtime['serve_recipe']!r}; "
            'describe the launch with runtime.command / env / mounts instead')
    present = [k for k in LAUNCH_FIELDS if runtime.get(k)]
    if present and engine not in OPENAI_SERVER_ENGINES:
        return errors + [f"{where}: runtime.{present[0]} requires a managed OpenAI-compatible "
                         f"engine (engine is '{engine}')"]
    command = runtime.get('command')
    if engine == LLAMA_CPP and (not runtime.get('image') or not command):
        errors.append(f'{where}: llama.cpp requires runtime.image and runtime.command')
    if command is not None and (not isinstance(command, list) or not command
                                or not all(isinstance(c, (str, int, float)) for c in command)):
        errors.append(f'{where}: runtime.command must be a non-empty list of strings')
    env = runtime.get('env')
    if env is not None:
        if not isinstance(env, dict):
            errors.append(f'{where}: runtime.env must be a mapping of NAME: value')
        else:
            for key, value in env.items():
                if not _ENV_NAME.match(str(key)):
                    errors.append(f'{where}: runtime.env name {key!r} is not a valid '
                                  'environment variable name')
                elif key in RESERVED_ENV:
                    errors.append(f'{where}: runtime.env may not set {key} '
                                  '(infer-stack manages it)')
                if isinstance(value, (dict, list)) or value is None:
                    errors.append(f'{where}: runtime.env.{key} must be a string, '
                                  'number or boolean')
    mounts = runtime.get('mounts')
    if mounts is not None:
        if not isinstance(mounts, dict):
            errors.append(f'{where}: runtime.mounts must map a container path to '
                          'a subdirectory')
        else:
            for target, sub in mounts.items():
                sub_path = PurePosixPath(str(sub))
                if not str(target).startswith('/'):
                    errors.append(f'{where}: runtime.mounts container path {target!r} '
                                  'must be absolute')
                if sub_path.is_absolute() or '..' in sub_path.parts or not str(sub):
                    errors.append(f'{where}: runtime.mounts.{target} must be a '
                                  'subdirectory of the runtime data dir, not '
                                  f'{sub!r}')
    compose = runtime.get('compose')
    if compose is not None:
        if not isinstance(compose, dict):
            errors.append(f'{where}: runtime.compose must be a mapping')
        else:
            unknown = sorted(set(compose) - {'init', 'ipc', 'cap_add', 'ulimits'}, key=str)
            if unknown:
                errors.append(f'{where}: unknown runtime.compose fields {unknown}')
            if 'ipc' in compose and compose['ipc'] != 'host':
                errors.append(f"{where}: runtime.compose.ipc only supports 'host'")
            if compose.get('ipc') == 'host' and runtime.get('shm_size'):
                errors.append(f'{where}: runtime.shm_size and runtime.compose.ipc '
                              'cannot both be set')
            if 'cap_add' in compose and (not isinstance(compose['cap_add'], list)
                    or not compose['cap_add']
                    or any(v != 'SYS_PTRACE' for v in compose['cap_add'])
                    or len(set(compose['cap_add'])) != len(compose['cap_add'])):
                errors.append(f'{where}: runtime.compose.cap_add currently '
                              'supports only [SYS_PTRACE]')
            if 'ulimits' in compose:
                limits = compose['ulimits']
                if (not isinstance(limits, dict) or not limits
                        or set(limits) - {'memlock', 'stack'}
                        or any(type(v) is not int or v < -1 or v == 0
                               for v in limits.values())):
                    errors.append(f'{where}: runtime.compose.ulimits must map '
                                  'memlock/stack to positive integers or -1')
    extra = runtime.get('extra_args') or []
    if extra and command:
        errors.append(f'{where}: runtime.extra_args apply to the stock vLLM command; '
                      "with runtime.command, pass flags through the image's launcher")
    for arg in extra if isinstance(extra, list) else []:
        flag = str(arg).split('=', 1)[0]
        if flag in IDENTITY_FLAGS:
            errors.append(f'{where}: runtime.extra_args repeats {flag}, which '
                          'infer-stack sets from its own field (use that field)')
    return errors


def launch_identity(runtime: dict[str, Any]) -> dict[str, Any]:
    """The launch fields that are set, for the deployment's structural key.

    Unset fields are omitted, so an endpoint using none of them keeps the
    compatibility key it had before they existed.
    """
    out: dict[str, Any] = {}
    for key in LAUNCH_FIELDS:
        value = runtime.get(key)
        if value:
            if key == 'compose':
                # Nested container options are part of the deployment identity.
                # JSON serialization of the structural key canonicalizes keys.
                out[key] = copy.deepcopy(value)
            else:
                out[key] = ({str(k): env_string(v) for k, v in value.items()}
                            if isinstance(value, dict) else [str(v) for v in value])
    return out


def env_string(value: Any) -> str:
    """How an env value is written: ``true``/``false`` for booleans, else ``str``."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)


def fill(value: str, service: dict[str, Any]) -> str:
    """Substitute the documented ``{...}`` names in ``value``.

    Example:
        >>> fill('--served-model-name={served_model_name} {x}', {'served_model_name': 'm'})
        '--served-model-name=m {x}'
    """
    values = {
        'max_model_len': service.get('max_model_len'),
        'gpu_memory_utilization': service.get('gpu_memory_utilization'),
        'served_model_name': service.get('served_model_name'),
        'port': ENGINE_PORT,
    }
    return _TEMPLATE.sub(lambda m: str(values[m.group(1)]), str(value))
