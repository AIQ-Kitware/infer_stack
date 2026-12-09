"""SSE framing and native chat/messages observations. No HTTP or filesystem policy."""
from __future__ import annotations

import json
from pathlib import Path

from .metrics import repetition, words
from .protocol import RequestRoute


def payload_from_bytes(data):
    def invalid_constant(value):
        raise ValueError('nonfinite JSON constant')
    payload = json.loads(data, parse_constant=invalid_constant)
    if not isinstance(payload, dict) or not isinstance(payload.get('messages'), list):
        raise ValueError('expected a JSON request object with messages')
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
    """Incrementally observe a native SSE stream without translating the bytes."""
    def __init__(self, payload, *, route=RequestRoute()):
        self.decoder = SSEDecoder()
        self.route = route
        self.message_starts = 0
        self.message_stops = 0
        self.open_blocks = {}
        self.seen_blocks = set()
        self.native_stop_reason = None
        self.reasoning = []
        self.text = []
        self.tools = {}
        tools = payload.get('tools')
        if route.anthropic:
            self.offered = {t['name'] for t in tools if isinstance(t, dict)
                            and isinstance(t.get('name'), str)} if isinstance(tools, list) else set()
        else:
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
        if self.route.anthropic:
            self._messages_event(event, elapsed)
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

    def _append_output(self, value, destination, elapsed):
        if isinstance(value, str):
            destination.append(value)
            if value and self.first_output is None:
                self.first_output = elapsed

    def _messages_event(self, event, elapsed):
        kind = event.get('type')
        if kind == 'error':
            self.errors += 1
        elif kind == 'message_start':
            self.message_starts += 1
            usage = (event.get('message') or {}).get('usage')
            if isinstance(usage, dict):
                self.usage.update(usage)
        elif kind == 'content_block_start':
            index = event.get('index')
            block = event.get('content_block') or {}
            if (type(index) is not int or index < 0 or index in self.seen_blocks or
                    self.message_starts != 1 or self.message_stops):
                self.errors += 1
                return
            block_type = block.get('type')
            self.seen_blocks.add(index)
            self.open_blocks[index] = block_type
            if block_type == 'thinking':
                self._append_output(block.get('thinking'), self.reasoning, elapsed)
            elif block_type == 'text':
                self._append_output(block.get('text'), self.text, elapsed)
            elif block_type == 'tool_use':
                if self.first_output is None:
                    self.first_output = elapsed
                if self.reasoning_before_tool is None:
                    self.first_tool = elapsed
                    self.reasoning_before_tool = len(''.join(self.reasoning))
                initial = block.get('input')
                self.tools[index] = {'name': block.get('name'), 'arguments': '',
                                     'initial_input': initial}
        elif kind == 'content_block_delta':
            index = event.get('index')
            delta = event.get('delta') or {}
            if index not in self.open_blocks:
                self.errors += 1
                return
            if delta.get('type') == 'thinking_delta':
                if self.open_blocks[index] != 'thinking':
                    self.errors += 1
                else:
                    self._append_output(delta.get('thinking'), self.reasoning, elapsed)
            elif delta.get('type') == 'text_delta':
                if self.open_blocks[index] != 'text':
                    self.errors += 1
                else:
                    self._append_output(delta.get('text'), self.text, elapsed)
            elif delta.get('type') == 'input_json_delta' and index in self.tools:
                fragment = delta.get('partial_json')
                if isinstance(fragment, str):
                    self.tools[index]['arguments'] += fragment
                else:
                    self.errors += 1
        elif kind == 'content_block_stop':
            index = event.get('index')
            if index not in self.open_blocks:
                self.errors += 1
                return
            del self.open_blocks[index]
            if index in self.tools:
                call = self.tools[index]
                initial = call.pop('initial_input')
                if not call['arguments'] and isinstance(initial, dict):
                    call['arguments'] = json.dumps(initial)
                elif call['arguments'] and initial not in (None, {}):
                    self.errors += 1
        elif kind == 'message_delta':
            usage = event.get('usage')
            if isinstance(usage, dict):
                self.usage.update(usage)
            reason = (event.get('delta') or {}).get('stop_reason')
            if isinstance(reason, str):
                self.native_stop_reason = reason
                self.finish = {'max_tokens': 'length', 'end_turn': 'stop',
                               'tool_use': 'tool_calls'}.get(reason, reason)
        elif kind == 'message_stop':
            self.message_stops += 1
            self.done = True

    @property
    def complete(self):
        return (self.finish is not None and not self.errors and not self.decoder.partial
                and (not self.route.anthropic or (self.message_starts == self.message_stops == 1
                                                  and not self.open_blocks)))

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
            if isinstance(call['name'], str) and call['name'] in self.offered and isinstance(args, dict):
                valid += 1
                if expected_tool == call['name']:
                    expected = True
        details = self.usage.get('completion_tokens_details') or {}
        if not isinstance(details, dict):
            details = {}
        def count(value):
            return value if type(value) is int and value >= 0 else None
        prompt_tokens = count(self.usage.get('prompt_tokens'))
        completion_tokens = count(self.usage.get('completion_tokens'))
        if self.route.anthropic:
            # Anthropic input_tokens excludes separately reported cache reads
            # and cache creation. Do not mistake cached input for a short prompt.
            prompt_tokens = count(self.usage.get('input_tokens'))
            if prompt_tokens is not None:
                prompt_tokens += sum(count(self.usage.get(k)) or 0 for k in
                                     ('cache_read_input_tokens', 'cache_creation_input_tokens'))
            completion_tokens = count(self.usage.get('output_tokens'))
        return {
            'finish_reason': self.finish, 'done_seen': self.done,
            'native_stop_reason': self.native_stop_reason,
            'message_starts': self.message_starts if self.route.anthropic else None,
            'message_stops': self.message_stops if self.route.anthropic else None,
            'stream_errors': self.errors, 'partial_event': self.decoder.partial,
            'additional_choices_not_scored': self.extra_choices,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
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


def analyze(payload, path, expected_tool=None, *, route=RequestRoute()):
    obs = Observation(payload, route=route)
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(65536), b''):
            obs.feed(chunk)
    return obs.metrics(expected_tool)
