"""Configured serving facts for measurement identity, without credential values.

These describe the launch specification, not an attestation of loaded weights.
Catalog resolution and lease descriptors use the same projection; the latter
projects the deployment actually assigned, including any coalesced capacity.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .endpoints import ExternalTarget
from .launch import OPENAI_SERVER_ENGINES, VLLM_DEFAULTS

SCHEMA = 'infer-stack-serving-provenance/1'

_VLLM_KV_CACHE_DTYPES = {
    'auto', 'bfloat16', 'float16', 'fp8', 'fp8_e4m3', 'fp8_e5m2',
    'fp8_inc', 'fp8_ds_mla', 'nvfp4',
}


def _configured_properties(engine: str, extra_args: list[str]) -> dict[str, Any]:
    """Select public scientific launch settings without exposing arbitrary arguments."""
    if engine != 'vllm':
        return {}
    value = None
    for index, argument in enumerate(extra_args):
        flag, separator, inline = str(argument).partition('=')
        if flag == '--kv-cache-dtype':
            value = inline if separator else next(iter(extra_args[index + 1:index + 2]), None)
    return {'kv_cache_dtype': value if value in _VLLM_KV_CACHE_DTYPES else None}


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return 'sha256:' + hashlib.sha256(encoded.encode()).hexdigest()


def _envelope(payload, reasons):
    payload = {'schema': SCHEMA, **payload}
    return {'schema': SCHEMA, 'payload': payload, 'digest': _digest(payload),
            'immutable': not reasons, 'unknown_reasons': reasons}


def managed_provenance(engine: str, spec: dict[str, Any], served: dict[str, Any]):
    """Project either a resolved request or its assigned deployment.

    Hash all launch options conservatively, including environment and custom
    commands, instead of publishing them in logs. Placement, reclaim policy,
    aliases, ports and credentials used by the gateway are not model identity.
    """
    runtime: dict[str, Any] = {
        **(VLLM_DEFAULTS if engine in OPENAI_SERVER_ENGINES else {}),
        **spec.get('runtime', {}),
    }
    revision = spec.get('revision')
    image = runtime.get('image')
    reasons = []
    if engine != 'vllm':
        reasons.append('serving engine has no immutable model provenance projection')
    if not re.fullmatch(r'[0-9a-fA-F]{40}', str(revision or '')):
        reasons.append('serving model revision is not a pinned commit')
    if not re.search(r'@sha256:[0-9a-fA-F]{64}$', str(image or '')):
        reasons.append('serving image is not pinned by digest')
    if runtime.get('command') or runtime.get('mounts'):
        reasons.append('custom serving command or mounts may supply mutable artifacts')
    if runtime.get('chat_template') or runtime.get('lora_adapters'):
        reasons.append('serving template or adapter artifacts are not content-pinned')
    args = runtime.get('extra_args') or []
    if any(str(a).split('=')[0] in {
        '--model', '--revision', '--tokenizer', '--tokenizer-revision',
        '--chat-template', '--lora-modules', '--code-revision',
    } for a in args):
        reasons.append('extra serving arguments override model artifacts')
    payload = {
        'engine': engine,
        'model_ref': spec.get('hf_model_id'),
        'revision': revision,
        'quantization': spec.get('quantization'),
        'dtype': spec.get('dtype'),
        'image': image,
        'protocol': served.get('protocol', 'chat'),
        'runtime_digest': _digest(runtime),
    }
    # Expose an additive readout of options already covered by runtime_digest.
    # The v1 payload and digest stay stable for existing native result stores.
    return {**_envelope(payload, reasons),
            'configured': _configured_properties(engine, args)}


def endpoint_provenance(endpoint):
    """Resolve facts without acquiring a lease or downloading model artifacts."""
    if isinstance(endpoint.target, ExternalTarget):
        return _envelope({'engine': 'external', 'model_ref': endpoint.target.model,
                          'protocol': endpoint.protocol},
                         ['external serving weights and runtime are not attested'])
    request = endpoint.to_request()
    return managed_provenance(request.engine, request.spec, request.served)
