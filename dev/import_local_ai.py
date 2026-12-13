#!/usr/bin/env python3
"""Import an existing Local AI service recipe into the local serving catalog.

For now only Breeze TTS 2 is supported. Import exactly one endpoint, not a
workload or a lease. Never start, stop, download, or reconfigure a service.
Run in the Inferstack checkout with its dependencies plus python-dotenv:

    uv run --with python-dotenv python -m dev.import_local_ai
    uv run --with python-dotenv python -m dev.import_local_ai --apply

The default checkout is ../local-ai; --local-ai and --voices-dir override it.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path


from infer_stack.runtime_images.breeze_settings import MODEL_ALIAS, DEFAULTS, base_url, settings_errors


def _effective_settings(root: Path, service: Path, manifest: dict) -> dict:
    # Same persisted layer precedence and dotenv grammar as Local AI's setup
    # helper. Do not source a shell file or import transient TTS_* overrides.
    from dotenv import dotenv_values

    settings = {}
    for path in (root / '.env', service / '.env'):
        if not path.is_file():
            raise ValueError(f'Missing {path}; provision Local AI first')
        settings.update({k: v for k, v in dotenv_values(path).items() if v is not None})
    for key, value in manifest.get('defaults', {}).items():
        if not settings.get(key):
            settings[key] = str(value)
    return settings


def _expand(text: str, settings: dict, *, field: str) -> str:
    pattern = re.compile(r'\{([A-Za-z_][A-Za-z_0-9]*)\}')
    for _ in range(8):
        if not pattern.search(text):
            if '${' in text:
                raise ValueError(f'Unresolved environment reference in {field}')
            return text

        def replace(match):
            key = match[1]
            if key not in settings:
                raise ValueError(f'Missing {key} while resolving {field}')
            return settings[key]

        text = pattern.sub(replace, text)
    raise ValueError(f'Too many expansion rounds in {field}')


def _absolute_dir(value: str, field: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f'{field} must be an absolute directory: {value!r}')
    return str(path.resolve())


def build_fragment(local_ai: Path, *, endpoint: str = MODEL_ALIAS,
                   voices_dir: Path | None = None, gpu: int | None = None) -> dict:
    """Resolve a single Breeze recipe from its TOML manifest and private env."""
    from infer_stack.runtime_images import BREEZE_MODEL_REF, BREEZE_SOURCE_REF

    root = local_ai.expanduser().resolve()
    service = root / 'services' / 'tts'
    with (service / 'service.toml').open('rb') as stream:
        manifest = tomllib.load(stream)
    entries = [m for m in manifest.get('models', []) if m.get('name') == MODEL_ALIAS]
    if len(entries) != 1:
        raise ValueError(f'{service}/service.toml must define exactly one {MODEL_ALIAS} model')
    model = entries[0]
    settings = _effective_settings(root, service, manifest)

    def setting(key, default=''):
        return _expand(settings.get(key) or default, settings, field=key)

    def model_field(key):
        return _expand(str(model[key]), settings, field=f'model.{key}')

    if model.get('source') != 'huggingface' or model_field('repository') != 'BreezeBlue/Breeze-TTS-2':
        raise ValueError('Only the packaged BreezeBlue/Breeze-TTS-2 recipe is supported')
    revision = model_field('revision')
    if revision != BREEZE_MODEL_REF or setting('TTS_BREEZE_SOURCE_REVISION') != BREEZE_SOURCE_REF:
        raise ValueError('Local AI uses a different Breeze model or source revision; '
                         'the bundled Inferstack recipe must match before importing')
    # Build inputs belong to the versioned image, not the local endpoint.
    # Refuse a different image recipe rather than silently substitute it.
    fixed = {
        'TTS_EXPERIMENT_TORCH_VERSION': '2.7.1',
        'TTS_EXPERIMENT_TORCHAUDIO_VERSION': '2.7.1',
        'TTS_EXPERIMENT_TORCHVISION_VERSION': '0.22.1',
        'TTS_EXPERIMENT_TORCH_CUDA_TAG': 'cu126',
    }
    for key, expected in fixed.items():
        if setting(key, expected) != expected:
            raise ValueError(f'{key} differs from the bundled Breeze recipe ({expected}); '
                             'support that setting explicitly before importing')
    dtype = setting('TTS_BREEZE_DTYPE', 'bfloat16').lower()
    dtype = {'bf16': 'bfloat16', 'fp16': 'float16', 'f16': 'float16',
             'fp32': 'float32', 'f32': 'float32'}.get(dtype, dtype)
    if dtype not in ('auto', 'bfloat16', 'float16', 'float32'):
        raise ValueError(f'Unsupported TTS_BREEZE_DTYPE: {dtype}')
    fast = setting('TTS_BREEZE_FAST', '0')
    if fast not in ('0', '1'):
        raise ValueError('TTS_BREEZE_FAST must be 0 or 1')
    def integer_setting(key, default):
        try:
            return int(setting(key, str(default)))
        except ValueError as ex:
            raise ValueError(f'{key} must be an integer') from ex

    runtime = {
        'model_dir': _absolute_dir(model_field('destination'), 'model.destination'),
        'voices_dir': str((voices_dir or service / 'voice-references').expanduser().resolve()),
        'fast': fast == '1',
        'longform_max_seconds': integer_setting('TTS_BREEZE_LONGFORM_MAX_SECONDS', DEFAULTS['longform_max_seconds']),
        'bind_address': setting('TTS_BIND_ADDRESS', setting('LOCAL_AI_BIND_ADDRESS', DEFAULTS['bind_address'])),
        'port': integer_setting('TTS_BREEZE_PORT', DEFAULTS['port']),
        'model_alias': setting('TTS_BREEZE_MODEL_ALIAS', MODEL_ALIAS),
        'gateway_timeout': integer_setting('TTS_BREEZE_GATEWAY_TIMEOUT', DEFAULTS['gateway_timeout']),
        'start_timeout': integer_setting('TTS_BREEZE_START_TIMEOUT', DEFAULTS['start_timeout']),
    }
    problems = settings_errors(runtime)
    if problems:
        raise ValueError('; '.join(problems))
    if not re.fullmatch(r'[A-Za-z0-9._-]+', endpoint):
        raise ValueError('Endpoint name must contain only letters, numbers, dots, underscores or hyphens')
    if gpu is not None and (type(gpu) is not int or gpu < 0):
        raise ValueError('GPU index must be nonnegative')

    entry = {
        'engine': 'breeze', 'model': MODEL_ALIAS, 'protocol': 'speech', 'reclaim': 'stop',
        'runtime': runtime,
    }
    # Do not import TTS_BREEZE_GPUS: that was a pool topology, not a single
    # lease. Default placement deliberately finds a free GPU next to Qwen.
    if gpu is not None:
        entry['placement'] = {'gpu_indices': [gpu]}
    return {
        'models': {MODEL_ALIAS: {'source': 'hf://' + model_field('repository'),
                                'revision': revision, 'dtype': dtype}},
        'endpoints': {endpoint: entry},
    }


def register(fragment: dict, path: Path, *, apply: bool = False) -> list[str]:
    """Use the normal catalog writer; reject collisions and check local assets."""
    from infer_stack.leasing import Catalog, breeze
    from infer_stack.leasing.catalog_edit import (
        load_catalog_source, merge_catalog_fragment, write_catalog_source,
    )

    existing = load_catalog_source(path)
    endpoint, = fragment['endpoints']
    if endpoint in existing['bundles']:
        raise ValueError(f'Bundle {endpoint!r} would shadow the endpoint; choose --endpoint')
    updated, added = merge_catalog_fragment(existing, fragment)
    # Catch absent/mismatched weights and missing usable reference pairs BEFORE writing.
    request, = Catalog.from_dict(updated).resolve_requests([endpoint])
    breeze.check_assets(request)
    if apply and added:
        write_catalog_source(path, updated)
    return added


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-ai', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'local-ai')
    parser.add_argument('--endpoint', default=MODEL_ALIAS)
    parser.add_argument('--voices-dir', type=Path, help='Override Local AI voice-references directory')
    parser.add_argument('--gpu', type=int, help='Optional physical GPU pin (default: automatic)')
    parser.add_argument('--catalog', type=Path, help='Override the local Inferstack catalog path')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true', help='Register the endpoint; never acquire it')
    mode.add_argument('--dry-run', action='store_true', help='Validate and preview only (default)')
    args = parser.parse_args(argv)
    try:
        import yaml
        from infer_stack.paths import config_root

        fragment = build_fragment(args.local_ai, endpoint=args.endpoint,
                                  voices_dir=args.voices_dir, gpu=args.gpu)
        path = Path(args.catalog or os.environ.get('INFER_STACK_CATALOG', '').strip()
                    or config_root() / 'catalog.yaml').expanduser().resolve()
        added = register(fragment, path, apply=args.apply)
    except (OSError, ValueError, KeyError, ImportError) as ex:
        parser.exit(2, f'import_local_ai: {ex}\n')
    # Do not print the existing catalog: it may contain unrelated configuration.
    print(yaml.safe_dump(fragment, sort_keys=False), end='')
    action = ('registered' if added else 'already registered') if args.apply else 'preview (no write)'
    print(f'{action}: {path}', file=sys.stderr)
    runtime = fragment['endpoints'][args.endpoint]['runtime']
    print(f'One Breeze replica; loopback speech API {base_url(runtime)}; '
          'no lease or service changed.', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
