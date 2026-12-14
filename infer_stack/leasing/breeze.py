"""Compose-only Breeze TTS 2 worker and its job-affine speech gateway.

One deployment is one GPU replica. All placed replicas on a host share one
speech API; the ordinary lease ledger and Compose selective apply own their
lifetime. There is intentionally no LiteLLM chat route for these worker claims.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..runtime_images import BREEZE_IMAGE, BREEZE_MODEL_REF, BREEZE_SOURCE_REF
from ..runtime_images.breeze_settings import (
    DEFAULTS, MODEL_ALIAS, base_url, runtime_settings, settings_errors,
)
from ..runtime_images.breeze_tts2.reference_voices import default_voice, usable_voices
from .models import EndpointRequest
from .naming import openai_service_name

ENGINE = 'breeze'
PROTOCOL = 'speech'
MODEL_ID = 'BreezeBlue/Breeze-TTS-2'
GATEWAY = 'breeze-gateway'
HOST_PORT = DEFAULTS['port']
CONTAINER_PORT = 8000
BASE_URL = base_url({})
MODEL_FILES = ('config.json', 'generation_config.json', 'model.safetensors.index.json',
               'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors')


def errors(ep, model) -> list[str]:
    """Validate the narrow first engine recipe, without inspecting the host."""
    where = f"endpoint '{ep.name}':"
    problems = []
    if ep.protocol != PROTOCOL:
        problems.append('Breeze requires protocol: speech')
    if ep.host is not None or ep.served_name is not None:
        problems.append('Breeze worker names are claim aliases; use runtime.model_alias to set the API model')
    if model is not None and (model.source != f'hf://{MODEL_ID}' or
                              model.revision != BREEZE_MODEL_REF or
                              model.quantization is not None or
                              model.dtype not in (None, 'auto', 'float32', 'float16', 'bfloat16')):
        problems.append('Breeze requires the bundled pinned model revision and a supported dtype (no quantization)')
    rt = ep.runtime
    unknown = sorted(set(rt) - {'model_dir', 'voices_dir'} - set(DEFAULTS))
    if unknown:
        problems.append(f'unsupported Breeze runtime fields: {unknown}')
    for key in ('model_dir', 'voices_dir'):
        value = rt.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute() or '$' in value or '\n' in value:
            problems.append(f'runtime.{key} must be an absolute local directory without interpolation')
    problems.extend(settings_errors(rt))
    if ep.placement.get('node') or ep.placement.get('pool'):
        problems.append('Breeze is Compose-only; use local GPU placement')
    if ep.reclaim != 'stop':
        problems.append('Breeze currently requires reclaim: stop')
    if ep.max_output_tokens is not None:
        problems.append('Breeze does not expose a token output limit')
    return [f'{where} {p}' for p in problems]


def request(ep, model, sharing: str) -> EndpointRequest:
    # A separately named worker is a separately claimable replica, even when
    # both workers use the same model/voice directories and settings.
    rt = {**runtime_settings(ep.runtime), 'image': BREEZE_IMAGE}
    spec = {'engine': ENGINE, 'hf_model_id': MODEL_ID, 'revision': model.revision,
            'dtype': model.dtype or 'bfloat16', 'runtime': rt, 'reclaim': ep.reclaim,
            'placement': dict(ep.placement), 'served_model_name': rt['model_alias']}
    structural = {'worker': ep.name, 'revision': spec['revision'], 'dtype': spec['dtype'],
                  'runtime': rt, 'gpu_indices': ep.placement.get('gpu_indices')}
    return EndpointRequest(ep.name, ENGINE, structural, sharing=sharing, spec=spec,
                           served={'served_model_name': rt['model_alias'], 'protocol': PROTOCOL,
                                   'hf_model_id': MODEL_ID})


def check_assets(req: EndpointRequest) -> None:
    """Fail before admission instead of letting Docker create empty model dirs.

    The revision marker is a provisioning record, not weight attestation.
    """
    rt = req.spec['runtime']
    model, voices = Path(rt['model_dir']), Path(rt['voices_dir'])
    missing = [str(model / f) for f in MODEL_FILES if not (model / f).is_file()]
    try:
        default_voice(usable_voices(voices))
    except ValueError as ex:
        missing.append(f'{voices} ({ex})')
    try:
        marker = (model / '.local-ai-revision').read_text().strip()
    except OSError:
        marker = None
    if marker != req.spec['revision']:
        missing.append(f'{model}/.local-ai-revision (expected {req.spec["revision"]})')
    if missing:
        raise ValueError(f'{req.endpoint}: provision the pinned Breeze bundle and reference voice first; missing/mismatched: ' + ', '.join(missing))


def worker_name(deployment) -> str:
    # Never reuse a removed deployment's job-routing identity for a new one.
    return openai_service_name(deployment, unique=True)


def pool_signature(deployment) -> dict[str, Any]:
    return {'revision': deployment.spec['revision'], 'dtype': deployment.spec['dtype'],
            'runtime': runtime_settings(deployment.spec['runtime'])}


def _readonly(source: str, target: str) -> dict:
    return {'type': 'bind', 'source': source, 'target': target, 'read_only': True,
            'bind': {'create_host_path': False}}


def worker_service(deployment, gpus: list[int]) -> dict:
    from .compose import _gpu_reservation
    from .residency import DEPLOYMENT_LABEL, ENGINE_LABEL

    rt = runtime_settings(deployment.spec['runtime'])
    return {
        'image': rt['image'],
        'init': True,
        'environment': {
            'NVIDIA_DRIVER_CAPABILITIES': 'compute,utility',
            'TTS_CANDIDATE_BACKEND': MODEL_ALIAS, 'TTS_MODEL_ALIAS': rt['model_alias'],
            'TTS_MODEL_DIR': '/models', 'TTS_VOICES_DIR': '/voices',
            'TTS_DTYPE': deployment.spec['dtype'], 'TTS_BREEZE_FAST': '1' if rt['fast'] else '0',
            'TTS_BREEZE_LONGFORM_MAX_SECONDS': str(rt['longform_max_seconds']),
            'TTS_SOURCE_REVISION': BREEZE_SOURCE_REF, 'TTS_MODEL_REVISION': deployment.spec['revision'],
            'TTS_HOST': '0.0.0.0', 'TTS_PORT': str(CONTAINER_PORT),
            'TTS_INFER_STACK_STARTUP_PROBE': '1', 'PYTHONUNBUFFERED': '1',
        },
        'volumes': [_readonly(rt['model_dir'], '/models'), _readonly(rt['voices_dir'], '/voices')],
        'deploy': _gpu_reservation(gpus),
        'restart': 'unless-stopped',
        'labels': {DEPLOYMENT_LABEL: deployment.id, ENGINE_LABEL: ENGINE},
        'healthcheck': {'test': ['CMD', 'python', '-c',
                                f"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{CONTAINER_PORT}/health', timeout=3).read()"],
                        'interval': '30s', 'timeout': '5s', 'retries': 3, 'start_period': f"{rt['start_timeout']}s"},
    }


def gateway_service(workers: list[tuple[str, int]], runtime_dir: str, runtime: dict) -> dict:
    rt = runtime_settings(runtime)
    workers = sorted(workers, key=lambda w: (w[1], w[0]))
    return {
        'image': rt['image'],
        'entrypoint': ['python', '/opt/local-ai/breeze_gateway.py'],
        'init': True,
        'environment': {
            'BREEZE_WORKERS': ','.join(f'http://{name}:{CONTAINER_PORT}' for name, _ in workers),
            'BREEZE_GPU_IDS': ','.join(str(gpu) for _, gpu in workers),
            'BREEZE_GATEWAY_HOST': '0.0.0.0', 'BREEZE_GATEWAY_PORT': str(CONTAINER_PORT),
            'BREEZE_GATEWAY_DB': '/state/routes.sqlite3',
            'BREEZE_GATEWAY_TIMEOUT': str(rt['gateway_timeout']),
        },
        'ports': [f"{rt['bind_address']}:{rt['port']}:{CONTAINER_PORT}"],
        'volumes': [f'{runtime_dir}/breeze-gateway:/state'],
        'restart': 'unless-stopped',
    }


def ready(deployment, http) -> tuple[bool, str]:
    """Each worker has synthesized a WAV before listening; check its own route."""
    expected = f'http://{worker_name(deployment)}:{CONTAINER_PORT}'
    try:
        response = http.get(base_url(deployment.spec['runtime']).removesuffix('/v1') + '/health', timeout=10)
        if response.status_code != 200:
            return False, f'Breeze pool returned HTTP {response.status_code}'
        workers = response.json()['workers']
        if any(w.get('endpoint') == expected and w.get('ready') is True for w in workers):
            return True, 'Breeze worker generated startup audio and is routed by the speech gateway'
    except Exception as ex:  # ordinary network/JSON failure is retryable
        return False, f'Breeze gateway not ready: {ex}'
    return False, f'Breeze worker {expected} is not ready in the speech gateway'


def catalog_fragment(gpus: list[int], model_dir: str, voices_dir: str, *,
                     qwen: str | None = None, fast: bool = False) -> dict:
    """A small, mergeable catalog fragment, no changes to the Qwen endpoint."""
    if len(gpus) != 2 or len(set(gpus)) != 2 or any(type(g) is not int or g < 0 for g in gpus):
        raise ValueError('Breeze profiles require exactly two distinct GPU indices')
    names = [f'breeze-gpu{g}' for g in gpus]
    bundles = {'tts-dual': names, 'tts-single': names[:1]}
    if qwen:
        bundles.update({'tts-chat': [names[0], qwen], 'chat-only': [qwen]})
    return {'models': {MODEL_ALIAS: {'source': f'hf://{MODEL_ID}', 'revision': BREEZE_MODEL_REF,
                                     'dtype': 'bfloat16'}},
            'endpoints': {name: {'engine': ENGINE, 'model': MODEL_ALIAS, 'protocol': PROTOCOL,
                                 'reclaim': 'stop', 'placement': {'gpu_indices': [gpu]},
                                 'runtime': {'model_dir': model_dir, 'voices_dir': voices_dir, 'fast': fast}}
                          for name, gpu in zip(names, gpus)}, 'bundles': bundles}
