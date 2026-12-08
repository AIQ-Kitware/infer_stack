"""SSE framing and chat-completion observations. No HTTP or filesystem policy."""
from __future__ import annotations

import json
from pathlib import Path

from .metrics import repetition, words


def payload_from_bytes(data):
    def invalid_constant(value):
        raise ValueError('nonfinite JSON constant')
    payload = json.loads(data, parse_constant=invalid_constant)
    if not isinstance(payload, dict) or not isinstance(payload.get('messages'), list):
        raise ValueError('expected a chat-completions JSON object with messages')
    return payload


class SSEDecoder:
    """Yield complete SSE data events regardless of HTTP chunk boundaries.

    OpenAI streams use LF or CRLF lines. Ignore non-data fields and comments.
    An unfinished event is not silently treated as a completed event.
    """

    def __init__(self):
        self.pending = bytearray()
        self.data = []

    @property
    def partial(self):
        return bool(self.pending or self.data)

    def feed(self, chunk):
        self.pending.extend(chunk)
        while True:
            end = self.pending.find(b'\n')
            if end < 0:
                break
            line = bytes(self.pending[:end]).rstrip(b'\r')
            del self.pending[:end + 1]
            if not line and self.data:
                raw = b'\n'.join(self.data)
                self.data.clear()
                yield raw
            elif line.startswith(b'data:'):
                value = line[5:]
                self.data.append(value[1:] if value.startswith(b' ') else value)
            elif line == b'data':
                self.data.append(b'')


class Observation:
    """Incrementally parse OpenAI SSE, independent of HTTP chunk boundaries."""
    def __init__(self, payload):
        self.decoder = SSEDecoder()
        self.reasoning = []
        self.text = []
        self.tools = {}
        tools = payload.get('tools')
        self.offered = {t['function']['name'] for t in tools
                        if isinstance(t, dict) and isinstance(t.get('function'), dict)
                        and isinstance(t['function'].get('name'), str)} if isinstance(tools, list) else set()
        self.finish = None
        self.usage = {}
        self.done = False
        self.errors = 0
        self.first_output = None
        self.first_tool = None
        self.reasoning_before_tool = None
        self.extra_choices = False

    def feed(self, chunk, elapsed=None):
        for raw in self.decoder.feed(chunk):
            self._event(raw, elapsed)

    def _event(self, raw, elapsed):
        if raw == b'[DONE]':
            self.done = True
            return
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeError):
            self.errors += 1
            return
        if not isinstance(event, dict) or event.get('error'):
            self.errors += 1
            return
        if isinstance(event.get('usage'), dict):
            self.usage = event['usage']
        choices = event.get('choices') or []
        if not isinstance(choices, list):
            self.errors += 1
            return
        for choice in choices:
            if not isinstance(choice, dict):
                self.errors += 1
                continue
            if choice.get('index', 0) != 0:
                self.extra_choices = True
                continue
            delta = choice.get('delta') or {}
            if not isinstance(delta, dict):
                self.errors += 1
                continue
            reason = delta.get('reasoning_content')
            if reason is None:
                reason = delta.get('reasoning')
            content = delta.get('content')
            calls = delta.get('tool_calls') or []
            if not isinstance(calls, list):
                self.errors += 1
                calls = []
            if isinstance(reason, str):
                self.reasoning.append(reason)
            if isinstance(content, str):
                self.text.append(content)
            if self.first_output is None and (reason or content or calls):
                self.first_output = elapsed
            if calls and self.reasoning_before_tool is None:
                self.first_tool = elapsed
                self.reasoning_before_tool = len(''.join(self.reasoning))
            for call in calls:
                if not isinstance(call, dict) or not isinstance(call.get('index', 0), int):
                    self.errors += 1
                    continue
                entry = self.tools.setdefault(call.get('index', 0), {'name': '', 'arguments': ''})
                function = call.get('function') or {}
                if not isinstance(function, dict):
                    self.errors += 1
                    continue
                for key in entry:
                    if isinstance(function.get(key), str):
                        entry[key] += function[key]
            if isinstance(choice.get('finish_reason'), str):
                self.finish = choice['finish_reason']

    def metrics(self, expected_tool=None):
        reasoning = ''.join(self.reasoning)
        text = ''.join(self.text)
        valid = 0
        expected = None if expected_tool is None else False
        for call in self.tools.values():
            try:
                args = json.loads(call['arguments'])
            except ValueError:
                continue
            if call['name'] in self.offered and isinstance(args, dict):
                valid += 1
                if expected_tool == call['name']:
                    expected = True
        details = self.usage.get('completion_tokens_details') or {}
        if not isinstance(details, dict):
            details = {}
        def count(value):
            return value if type(value) is int and value >= 0 else None
        return {
            'finish_reason': self.finish, 'done_seen': self.done,
            'stream_errors': self.errors, 'partial_event': self.decoder.partial,
            'additional_choices_not_scored': self.extra_choices,
            'prompt_tokens': count(self.usage.get('prompt_tokens')),
            'completion_tokens': count(self.usage.get('completion_tokens')),
            'reasoning_tokens': count(details.get('reasoning_tokens')),
            'reasoning_chars': len(reasoning), 'text_chars': len(text),
            'reasoning_observed': bool(reasoning),
            'reasoning_repetition': repetition(reasoning),
            'text_repetition': repetition(text),
            'tool_calls_observed': len(self.tools),
            'well_formed_offered_tool_calls': valid,
            'expected_tool_name_matched': expected,
            'reasoning_chars_before_tool': self.reasoning_before_tool,
            'reasoning_words_before_tool': (len(words(reasoning[:self.reasoning_before_tool]))
                                            if self.reasoning_before_tool is not None else None),
            'ttft_seconds': self.first_output,
            'first_tool_delta_seconds': self.first_tool,
        }


def analyze(payload, path, expected_tool=None):
    obs = Observation(payload)
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(65536), b''):
            obs.feed(chunk)
    return obs.metrics(expected_tool)
