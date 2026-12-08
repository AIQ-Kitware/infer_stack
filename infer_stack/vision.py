"""Explicit vision capabilities, llama.cpp projector edits, and image inputs.

A declared capability is not a health check. Only a real multimodal request
can establish that the server accepts an image and uses its contents.
"""
from __future__ import annotations

import base64
import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MAX_IMAGE_BYTES = 20 * 1024 * 1024
VISION_QUESTION = 'What is the dominant color of this image? Reply with just the English color name.'
VISION_WORKLOAD = 'synthetic-code-review-with-image-v1'
_DISABLE = {'--no-mmproj', '--no-mmproj-auto'}
_PROJECTOR_VALUES = {'-mm', '--mmproj', '-mmu', '--mmproj-url', '-mmdev', '--mmproj-device'}
_PROJECTOR_FLAGS = _DISABLE | {'--mmproj-auto', '--mmproj-offload', '--no-mmproj-offload'}
_PROJECTOR_ENV = {'LLAMA_ARG_MMPROJ', 'LLAMA_ARG_MMPROJ_URL', 'LLAMA_ARG_MMPROJ_AUTO',
                  'LLAMA_ARG_MMPROJ_OFFLOAD', 'MTMD_BACKEND_DEVICE'}


def declared_vision(value: Any) -> bool | None:
    """Do not interpret strings, integers or missing metadata as booleans."""
    return value if type(value) is bool else None


def projector_disabled(runtime: dict | None) -> bool:
    """Recognize explicit llama.cpp opt-outs, not guesses from model names."""
    rt = runtime or {}
    command = rt.get('command') or []
    env = rt.get('env') or {}
    if isinstance(env, dict) and str(env.get('LLAMA_ARG_MMPROJ_AUTO', '')).lower() in ('0', 'off', 'false', 'no'):
        # An explicit projector is still usable when auto discovery is off.
        explicit = (env.get('LLAMA_ARG_MMPROJ') or env.get('LLAMA_ARG_MMPROJ_URL')
                    or (isinstance(command, list) and any(
                        str(arg).split('=', 1)[0] in {'-mm', '--mmproj', '-mmu', '--mmproj-url'}
                        for arg in command)))
        if not explicit:
            return True
    if not isinstance(command, list):
        return False  # launch validation reports malformed commands
    return any(isinstance(arg, str) and arg.split('=', 1)[0] in _DISABLE
               for arg in command)


def projector_edit(entry: dict, projector: str | None, *, cpu: bool = False) -> dict:
    """Return an endpoint with vision enabled by an explicit projector, or disabled.

    Use the existing launcher command so projector placement and source are part
    of the deployment compatibility key. Paths refer to the container, not the
    host. Do not mutate the original catalog entry or unrelated arguments.
    """
    from copy import deepcopy
    from .leasing.launch import LLAMA_CPP, catalog_engine

    out = deepcopy(entry)
    rt = out.get('runtime') or {}
    if ('external' in out or catalog_engine(out.get('engine', 'vllm'), rt) != LLAMA_CPP
            or out.get('protocol', 'chat') not in ('chat', None)):
        raise ValueError('projector editing requires a managed llama.cpp chat endpoint')
    command = rt.get('command')
    if not isinstance(command, list) or not command:
        raise ValueError('projector editing requires runtime.command')
    if cpu and projector is None:
        raise ValueError('CPU projector placement requires a projector')
    args = []
    i = 0
    while i < len(command):
        arg = command[i]
        flag, sep, _ = str(arg).partition('=')
        i += 1
        if flag in _PROJECTOR_VALUES:
            if not sep:
                if i == len(command) or str(command[i]).startswith('-'):
                    raise ValueError(f'missing value for {flag}')
                i += 1
        elif flag not in _PROJECTOR_FLAGS:
            args.append(arg)
    if projector is None:
        args.append('--no-mmproj')
    else:
        if not isinstance(projector, str) or not projector.strip() or projector.startswith('-'):
            raise ValueError('projector must be a URL or a nonempty container file path')
        if '://' in projector:
            parts = urlsplit(projector)
            if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password:
                raise ValueError('projector URL must be HTTP(S) without embedded credentials')
            args += ['--mmproj-url', projector]
        else:
            args += ['--mmproj', projector]
        if cpu:
            args.append('--no-mmproj-offload')
    rt['command'] = args
    if 'env' in rt:
        rt['env'] = {k: v for k, v in rt['env'].items() if k not in _PROJECTOR_ENV}
    out['runtime'] = rt
    out['supports_vision'] = projector is not None
    return out


@dataclass(frozen=True)
class ImageInput:
    """An immutable local image. Never persist its bytes or local path in reports."""
    data: bytes = field(repr=False)
    mime: str

    @classmethod
    def from_bytes(cls, data: bytes) -> ImageInput:
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise ValueError('image must be nonempty and at most 20 MiB')
        if data.startswith(b'\x89PNG\r\n\x1a\n'):
            mime = 'image/png'
        elif data.startswith(b'\xff\xd8\xff'):
            mime = 'image/jpeg'
        elif data[:4] == b'RIFF' and data[8:12] == b'WEBP':
            mime = 'image/webp'
        else:
            raise ValueError('expected PNG, JPEG or WebP image bytes')
        return cls(data, mime)

    @classmethod
    def load(cls, path: str | Path) -> ImageInput:
        # Bound the read itself, not just a preliminary stat (file can change).
        with Path(path).expanduser().open('rb') as f:
            return cls.from_bytes(f.read(MAX_IMAGE_BYTES + 1))

    def metadata(self) -> dict:
        out = {'mime': self.mime, 'bytes': len(self.data),
               'sha256': hashlib.sha256(self.data).hexdigest()}
        if self.mime == 'image/png' and self.data[12:16] == b'IHDR' and len(self.data) >= 24:
            out['width'], out['height'] = struct.unpack('>II', self.data[16:24])
        return out

    def content(self, text: str) -> list[dict]:
        # Image first keeps its serialized representation identical across
        # fresh/exact/extended prefix requests. Do not send the path or URL.
        url = f'data:{self.mime};base64,' + base64.b64encode(self.data).decode('ascii')
        return [{'type': 'image_url', 'image_url': {'url': url}},
                {'type': 'text', 'text': text}]


def solid_color(color: str, *, size: int = 224) -> ImageInput:
    """Generate a deterministic RGB PNG using only the standard library."""
    rgb = {'red': b'\xff\x00\x00', 'blue': b'\x00\x00\xff'}[color]
    if not 32 <= size <= 2048:
        raise ValueError('synthetic image size must be between 32 and 2048')

    def chunk(tag, body):
        return struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag + body))

    data = b'\x89PNG\r\n\x1a\n'
    data += chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
    data += chunk(b'IDAT', zlib.compress((b'\x00' + rgb * size) * size))
    data += chunk(b'IEND', b'')
    return ImageInput.from_bytes(data)


def matches_answer(reply: str, expected: str) -> bool:
    """Deliberately strict: a vague or reasoning-only response is not a pass."""
    return reply.strip().casefold().rstrip('.!') == expected.strip().casefold().rstrip('.!')


def probe_image(base_url: str, key: str | None, model: str, image: ImageInput,
                prompt: str, *, expected: str | None = None,
                max_tokens: int = 512, timeout: float = 120,
                effort: str | None = None) -> dict:
    """Send an actual multimodal completion; return a sanitized observation.

    Metadata discovery alone is not a vision test. Never include HTTP error
    bodies (which can echo the base64 request), headers or input bytes.
    """
    import time
    import requests

    headers = {'Authorization': f'Bearer {key}'} if key else {}
    body = {'model': model, 'messages': [{'role': 'user', 'content': image.content(prompt)}],
            'max_tokens': max_tokens, 'temperature': 0.0, 'stream': False}
    if effort is not None:
        body['reasoning_effort'] = effort
    started = time.monotonic()
    result = {'image': image.metadata(), 'expected': expected, 'ok': False}
    try:
        resp = requests.post(base_url.rstrip('/') + '/chat/completions',
                             headers=headers, json=body, timeout=timeout)
        if resp.status_code >= 400:
            result['reason'] = f'HTTP {resp.status_code}'
        else:
            parsed = resp.json()
            choice = parsed['choices'][0]
            reply = choice['message'].get('content')
            if not isinstance(reply, str) or not reply.strip():
                result['reason'] = 'no final text answer (try a larger output budget)'
            elif expected is not None and not matches_answer(reply, expected):
                result.update(reply=reply.strip(), reason='unexpected image answer')
            else:
                result.update(reply=reply.strip(), ok=True)
            result['finish_reason'] = choice.get('finish_reason')
            if isinstance(parsed.get('usage'), dict):
                result['usage'] = {k: parsed['usage'][k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                                   if type(parsed['usage'].get(k)) is int}
    except requests.exceptions.RequestException as ex:
        result['reason'] = type(ex).__name__
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        result['reason'] = 'invalid chat response'
    result['seconds'] = round(time.monotonic() - started, 3)
    return result
