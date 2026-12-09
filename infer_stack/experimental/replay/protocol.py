"""Small allowlist for the two native message protocols used by local agents.

A capture may retain only noncredential protocol headers and a fixed route;
never replay an arbitrary URL or credentials from a manifest.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CHAT = '/chat/completions'
MESSAGES = '/messages'
COUNT_TOKENS = '/messages/count_tokens'
BETA = '?beta=true'
PROTOCOL_HEADERS = ('anthropic-version', 'anthropic-beta')


@dataclass(frozen=True)
class RequestRoute:
    path: str = CHAT
    headers: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.path not in (CHAT, MESSAGES, MESSAGES + BETA):
            raise ValueError('unsupported replay request route')
        headers = dict(self.headers)
        if (set(headers) - set(PROTOCOL_HEADERS) or
                (headers and self.path == CHAT) or
                any(not isinstance(v, str) or not v or '\r' in v or '\n' in v for v in headers.values())):
            raise ValueError('invalid protocol headers')
        object.__setattr__(self, 'headers', headers)

    @property
    def anthropic(self):
        return self.path.startswith(MESSAGES)

    @classmethod
    def for_protocol(cls, protocol):
        if protocol == 'chat':
            return cls()
        if protocol == 'messages':
            return cls(MESSAGES, {'anthropic-version': '2023-06-01'})
        raise ValueError('protocol must be chat or messages')

    @classmethod
    def from_manifest(cls, manifest):
        # Old captures were always Chat Completions. Do not infer a protocol
        # from messages alone: both formats can contain simple user text.
        return cls(manifest.get('request_route', CHAT), manifest.get('protocol_headers', {}))

    def metadata(self):
        return {'request_route': self.path, 'protocol_headers': dict(self.headers)}
