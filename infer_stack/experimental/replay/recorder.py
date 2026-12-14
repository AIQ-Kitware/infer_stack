"""Explicit loopback-only recorder; never installed into a production server."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

from ..._log import logger
from .protocol import BETA, CHAT, COUNT_TOKENS, MESSAGES, PROTOCOL_HEADERS, RequestRoute
from .store import TraceStore
from .stream import payload_from_bytes
from .transport import ChatEndpoint, interesting, storage_error, stream_exchange

MAX_REQUEST_BYTES = 64 * 1024 * 1024


class RecorderServer(ThreadingHTTPServer):
    # Drain in-flight requests on graceful shutdown before closing the store.
    daemon_threads = False


def make_recorder(endpoint: ChatEndpoint, store: TraceStore, *, port=0,
                  keep='interesting', label=None):
    if keep not in ('all', 'interesting'):
        raise ValueError('keep must be all or interesting')

    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.0 closes each response. Never copy upstream transfer encoding.
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _credentials(self):
            return {'auth': self.headers.get('Authorization'),
                    'api_key': self.headers.get('x-api-key')}

        def _protocol_headers(self):
            return {name: self.headers[name] for name in PROTOCOL_HEADERS if name in self.headers}

        def _headers(self, status, content_type):
            self.send_response(status)
            if content_type:
                self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.headers_sent = True

        def _chunk(self, chunk):
            self.wfile.write(chunk)
            self.wfile.flush()

        def _passthrough(self, method, route, data=None, protocol_headers=None):
            self.headers_sent = False
            try:
                with endpoint.request(method, route, data, protocol_headers=protocol_headers,
                                      **self._credentials()) as response:
                    self._headers(response.status_code, response.headers.get('Content-Type', ''))
                    for chunk in response.iter_content(chunk_size=65536):
                        self._chunk(chunk)
            except Exception:
                if not self.headers_sent:
                    self.send_error(502, 'upstream request failed')

        def _local_request(self):
            # Reject browser-originated requests and DNS rebinding. This is
            # still a trusted single-user experiment, not an auth boundary.
            hosts = {'127.0.0.1', 'localhost'}
            server = cast(RecorderServer, self.server)
            hosts |= {f'{h}:{server.server_port}' for h in hosts}
            if self.headers.get('Origin') is not None or self.headers.get('Host') not in hosts:
                self.send_error(403)
                return False
            return True

        def do_GET(self):
            if not self._local_request():
                return
            if self.path == '/v1/models':
                self._passthrough('GET', '/models')
            else:
                self.send_error(404)

        def do_POST(self):
            if not self._local_request():
                return
            allowed = (CHAT, MESSAGES, MESSAGES + BETA, COUNT_TOKENS, COUNT_TOKENS + BETA)
            if not self.path.startswith('/v1/') or self.path[3:] not in allowed:
                self.send_error(404)
                return
            path = self.path[3:]
            protocol_headers = self._protocol_headers() if path.startswith(MESSAGES) else {}
            if self.headers.get_content_type() != 'application/json':
                self.send_error(415)
                return
            try:
                length = int(self.headers.get('Content-Length', '-1'))
            except ValueError:
                length = -1
            if length < 0 or self.headers.get('Transfer-Encoding'):
                self.send_error(411)
                return
            if length > MAX_REQUEST_BYTES:
                self.send_error(413)
                return
            data = self.rfile.read(length)
            if len(data) != length:
                self.send_error(400, 'incomplete body')
                return
            try:
                payload = payload_from_bytes(data)
            except (ValueError, UnicodeError):
                self.send_error(400, 'expected request JSON with messages')
                return
            if path.startswith(COUNT_TOKENS) or (payload.get('stream') is not True and keep != 'all'):
                self._passthrough('POST', path, data, protocol_headers=protocol_headers)
                return
            try:
                route = RequestRoute(path, protocol_headers)
            except ValueError:
                self.send_error(400, 'invalid protocol headers')
                return
            self.headers_sent = False
            trace = None
            capture_status = 'recorded'
            try:
                trace = store.begin(data, route=route)
            except OSError as exc:
                capture_status = storage_error(exc)
            try:
                meta = stream_exchange(
                    endpoint, data, trace, route=route, **self._credentials(),
                    capture_status=capture_status,
                    metadata={'kind': 'capture', 'label': label},
                    on_headers=self._headers, on_chunk=self._chunk)
                if not self.headers_sent:
                    self.send_error(502, 'upstream stream failed')
                if meta['capture_status'] != 'recorded':
                    logger.warning('Replay capture incomplete ({}); response forwarding continued',
                                   meta['capture_status'])
                if trace is not None:
                    if keep == 'all' or interesting(meta):
                        logger.info('Retained agent trace {} ({})', trace.path.name, meta['status'])
                    else:
                        store.discard(trace.path)
            except Exception as exc:
                logger.error('Recorder failed ({})', type(exc).__name__)
                if not self.headers_sent:
                    self.send_error(502, 'recorder failed')

    return RecorderServer(('127.0.0.1', port), Handler)
