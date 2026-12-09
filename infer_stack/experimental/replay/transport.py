"""Native chat/messages transport shared by the recorder and serial trial runner."""
from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlsplit

import requests
from urllib3.exceptions import HTTPError

from .protocol import RequestRoute
from .store import SCHEMA, StorageLimit, TraceWriter
from .stream import Observation, payload_from_bytes


def validate_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or
            parsed.username is not None or parsed.password is not None or
            parsed.query or parsed.fragment):
        raise ValueError('base URL must be HTTP(S), without credentials, query or fragment')
    return url.rstrip('/')


@dataclass(frozen=True)
class ChatEndpoint:
    """Explicit, already-running endpoint. Never owns a production lease."""
    base_url: str
    auth: str | None = field(default=None, repr=False)
    timeout: float = 3600

    def __post_init__(self):
        object.__setattr__(self, 'base_url', validate_url(self.base_url))
        if self.timeout <= 0:
            raise ValueError('timeout must be positive')

    @contextmanager
    def request(self, method, route, data=None, *, auth=None, api_key=None, protocol_headers=None):
        headers = {'Accept-Encoding': 'identity', **(protocol_headers or {})}
        if data is not None:
            headers['Content-Type'] = 'application/json'
        key = self.auth if self.auth is not None else auth
        if key:
            headers['Authorization'] = key
        if self.auth is None and api_key:
            headers['x-api-key'] = api_key
        with requests.Session() as client:
            # Never send private traces through ambient proxies or netrc.
            client.trust_env = False
            with client.request(method, self.base_url + route, data=data, headers=headers,
                                stream=True, timeout=(15, self.timeout), allow_redirects=False) as response:
                yield response


def response_chunks(response):
    # Read available bytes, not a full buffer, on a slowly generating stream.
    read1 = getattr(response.raw, 'read1', None)
    if read1 is None:
        yield from response.iter_content(chunk_size=1)
    else:
        while True:
            chunk = read1(65536, decode_content=True)
            if not chunk:
                break
            yield chunk


def storage_error(exc):
    return 'quota_exceeded' if isinstance(exc, StorageLimit) else 'storage_error'


def stream_exchange(endpoint: ChatEndpoint, request_bytes, trace: TraceWriter | None,
                    *, capture_status='recorded', metadata=None, auth=None, api_key=None,
                    route=RequestRoute(), on_headers=None, on_chunk=None, expected_tool=None):
    """Observe an exchange; no tool execution and no production state changes.

    Forward bytes before experimental analysis/writes. If capture fails,
    stop recording/observing but continue forwarding. The caller decides
    whether failed capture is an experiment failure (replay) or a warning
    (recorder). A missing/partial observation is never a successful trial.
    """
    payload = payload_from_bytes(request_bytes)
    streaming = payload.get('stream') is True
    obs = Observation(payload, route=route) if trace is not None and streaming else None
    start = time.monotonic()
    meta = {**(metadata or {}), **route.metadata(), 'schema': SCHEMA,
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'base_url': endpoint.base_url,
            'request_sha256': hashlib.sha256(request_bytes).hexdigest(),
            'model': payload.get('model'), 'status': 'incomplete',
            'capture_status': capture_status}
    try:
        with endpoint.request('POST', route.path, request_bytes, auth=auth, api_key=api_key,
                              protocol_headers=route.headers) as response:
            meta['http_status'] = response.status_code
            content_type = response.headers.get('Content-Type', '')
            success = 200 <= response.status_code < 300
            is_sse = 'text/event-stream' in content_type.lower() and success
            if on_headers:
                on_headers(response.status_code, content_type)
            if not is_sse:
                if on_chunk:
                    for chunk in response.iter_content(chunk_size=65536):
                        on_chunk(chunk)
                meta['status'] = ('not_sse' if streaming else 'request_only') if success else 'http_error'
            else:
                for chunk in response_chunks(response):
                    elapsed = time.monotonic() - start
                    if on_chunk:
                        on_chunk(chunk)
                    if obs is None or trace is None or meta['capture_status'] != 'recorded':
                        continue
                    try:
                        trace.append(chunk)
                    except OSError as exc:
                        meta['capture_status'] = storage_error(exc)
                        continue
                    try:
                        obs.feed(chunk, elapsed)
                    except (ValueError, TypeError, AttributeError):
                        obs.errors += 1
                if obs is None or meta['capture_status'] != 'recorded':
                    meta['status'] = 'not_observed'
                else:
                    meta['status'] = 'complete' if obs.complete else 'incomplete'
    except (requests.RequestException, HTTPError, OSError) as exc:
        # Never persist exception strings, which can contain secrets.
        meta['status'] = 'transport_error'
        meta['error_type'] = type(exc).__name__
    finally:
        meta['elapsed_seconds'] = time.monotonic() - start
        meta['metrics'] = obs.metrics(expected_tool) if obs is not None else None
        if trace is not None:
            try:
                trace.finish(meta)
            except OSError as exc:
                meta['capture_status'] = storage_error(exc)
    return meta


def interesting(meta):
    metrics = meta.get('metrics') or {}
    return (meta['capture_status'] != 'recorded' or meta['status'] != 'complete'
            or metrics.get('finish_reason') == 'length'
            or metrics.get('reasoning_repetition', {}).get('repetition_flag', False))
