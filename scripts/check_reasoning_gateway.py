#!/usr/bin/env python3
"""Explicit live reasoning-translation smoke test (no leases or config changes).

Use a ready, reasoning-capable chat endpoint. This checks what the client
receives, not the exact request forwarded to the engine; verify the latter
with gateway/engine logs if testing a new image.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import time

import requests


def query(name):
    value = subprocess.check_output(['infer-stack', 'env', name], text=True).strip()
    if not value or '\n' in value:
        raise ValueError(f'infer-stack env {name} did not return one value')
    return value


def sse_data(lines):
    """Yield complete SSE data records, rejecting a truncated last record."""
    data = []
    for line in lines:
        if not line:
            if data:
                yield '\n'.join(data)
                data.clear()
        elif line.startswith('data:'):
            data.append(line[5:].removeprefix(' '))
    if data:
        raise ValueError('incomplete SSE event')


def read_anthropic_stream(lines):
    """Reassemble replayable Messages content, including signatures and tool input.

    Retain the actual content returned by the API. Constructing a new thinking
    block from text alone would not test history round-tripping.
    """
    message = {}
    blocks = {}
    open_blocks = set()
    tool_json = collections.defaultdict(list)
    starts = stops = 0
    for raw in sse_data(lines):
        if raw == '[DONE]':
            continue
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise ValueError('SSE event is not an object')
        typ = event.get('type')
        if event.get('error') or typ == 'error':
            raise ValueError(f'stream error: {event.get("error")}')
        if typ == 'message_start':
            starts += 1
            if starts != 1:
                raise ValueError('expected one message_start')
            message = dict(event['message'])
            message['usage'] = dict(message.get('usage') or {})
        elif typ == 'content_block_start':
            index = event['index']
            if index in blocks or not isinstance(index, int) or index < 0:
                raise ValueError(f'invalid or repeated content block index {index!r}')
            blocks[index] = dict(event['content_block'])
            open_blocks.add(index)
        elif typ == 'content_block_delta':
            index = event['index']
            if index not in open_blocks:
                raise ValueError(f'delta outside open content block {index!r}')
            delta = event['delta']
            kind = delta.get('type')
            if kind in ('thinking_delta', 'text_delta', 'signature_delta'):
                field = kind.removesuffix('_delta')
                blocks[index][field] = (blocks[index].get(field) or '') + delta[field]
            elif kind == 'input_json_delta':
                tool_json[index].append(delta['partial_json'])
            else:
                raise ValueError(f'unsupported content block delta {kind!r}')
        elif typ == 'content_block_stop':
            index = event['index']
            if index not in open_blocks:
                raise ValueError(f'stop outside open content block {index!r}')
            if index in tool_json:
                value = json.loads(''.join(tool_json.pop(index)))
                if not isinstance(value, dict):
                    raise ValueError('tool input JSON is not an object')
                blocks[index]['input'] = value
            open_blocks.remove(index)
        elif typ == 'message_delta':
            message.update(event.get('delta') or {})
            message.setdefault('usage', {}).update(event.get('usage') or {})
        elif typ == 'message_stop':
            stops += 1
    if starts != 1 or stops != 1:
        raise ValueError(f'expected one message_start and message_stop, got {starts} and {stops}')
    if open_blocks or sorted(blocks) != list(range(len(blocks))):
        raise ValueError('incomplete or noncontiguous content blocks')
    message['content'] = [blocks[i] for i in sorted(blocks)]
    return message


def observe_stream(lines, anthropic):
    if anthropic:
        return observe_json(read_anthropic_stream(lines), True)
    reasoning, text = [], []
    usage = {}
    stop = None
    done = False
    for raw in sse_data(lines):
        if raw == '[DONE]':
            done = True
            continue
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise ValueError('SSE event is not an object')
        if event.get('error') or event.get('type') == 'error':
            raise ValueError(f'stream error: {event.get("error")}')
        for choice in event.get('choices') or []:
            delta = choice.get('delta') or {}
            reasoning.append(delta.get('reasoning_content') or delta.get('reasoning') or '')
            text.append(delta.get('content') or '')
            stop = choice.get('finish_reason') or stop
        usage.update(event.get('usage') or {})
    if not done:
        raise ValueError('stream missing terminal event')
    return ''.join(reasoning), ''.join(text), stop, usage


def observe_json(event, anthropic):
    if not isinstance(event, dict):
        raise ValueError('response is not an object')
    if event.get('error') or event.get('type') == 'error':
        raise ValueError(f'response error: {event.get("error")}')
    if anthropic:
        blocks = event['content']
        reasoning = ''.join(b.get('thinking') or '' for b in blocks if b['type'] == 'thinking')
        text = ''.join(b.get('text') or '' for b in blocks if b['type'] == 'text')
        stop = event.get('stop_reason')
    else:
        choice, = event['choices']
        message = choice['message']
        reasoning = message.get('reasoning_content') or message.get('reasoning') or ''
        text = message.get('content') or ''
        stop = choice.get('finish_reason')
    return reasoning, text, stop, event.get('usage') or {}


def check_result(result):
    reasoning, text, stop, _ = result
    if stop not in ('stop', 'end_turn', 'stop_sequence'):
        raise ValueError(f'generation did not complete normally (stop={stop!r})')
    if not reasoning.strip() or not text.strip():
        raise ValueError(f'empty reasoning or answer ({len(reasoning)}, {len(text)} chars)')


def cases(model, max_tokens, *, effort='medium', budget=2048, stream=True):
    common = dict(model=model, stream=stream, max_tokens=max_tokens,
                  messages=[{'role': 'user', 'content': 'Calculate 137 * 283 + 197 * 43 carefully.'}])
    chat = {**common, **({'stream_options': {'include_usage': True}} if stream else {})}
    return [
        ('OpenAI default', '/chat/completions', chat),
        (f'OpenAI {effort}', '/chat/completions', {**chat, 'reasoning_effort': effort}),
        ('Anthropic default', '/messages', common),
        (f'Anthropic budget {budget}', '/messages',
         {**common, 'thinking': {'type': 'enabled', 'budget_tokens': budget}}),
    ]


def request_case(session, base, path, body, opts):
    """Return observed output and the unmodified/reassembled Messages blocks."""
    anthropic = path == '/messages'
    stream = body['stream']
    headers = {'anthropic-version': '2023-06-01'} if anthropic else {}
    with session.post(base + path, json=body, headers=headers, stream=stream, **opts) as response:
        if response.status_code != 200:
            raise ValueError(f'HTTP {response.status_code}: {response.text}')
        if stream:
            response.encoding = 'utf-8'
            lines = response.iter_lines(decode_unicode=True)
            if not anthropic:
                return observe_stream(lines, False), None
            event = read_anthropic_stream(lines)
        else:
            event = response.json()
        return observe_json(event, anthropic), event['content'] if anthropic else None


PROBE_TOOL = {
    'name': 'lookup_probe',
    'description': 'Return a stored probe value for a given key.',
    'input_schema': {
        'type': 'object',
        'properties': {'key': {'type': 'string'}},
        'required': ['key'],
    },
}
PROBE_VALUE = 'probe-value-73df19'


def history_cases(first_body, first_blocks, run):
    """Exercise actual returned thinking history and a complete tool round trip.

    `run(label, body, check)` executes a Messages request and returns its
    content blocks, or None on failure. The synthetic tool result has no side
    effects; no model-generated commands are executed.
    """
    history = [*first_body['messages'], {'role': 'assistant', 'content': first_blocks}]

    def followup(result, blocks):
        check_result(result)
        if not re.search(r'(?<!\d)47,?243(?!\d)', result[1]):
            raise ValueError('follow-up did not return 47243')

    run('Anthropic reasoning history', {
        **first_body, 'messages': [*history, {
            'role': 'user', 'content': 'Add one to your previous final answer. What is the new value?',
        }],
    }, followup)

    def check_tool(result, blocks):
        calls = [b for b in blocks if b.get('type') == 'tool_use']
        if (result[2] != 'tool_use' or len(calls) != 1
                or calls[0].get('name') != PROBE_TOOL['name']
                or calls[0].get('input') != {'key': 'alpha'}
                or not isinstance(calls[0].get('id'), str) or not calls[0]['id']):
            raise ValueError('expected one lookup_probe tool call with key alpha')

    body = {**first_body, 'tools': [PROBE_TOOL], 'messages': [*history, {
        'role': 'user', 'content': ('Use the lookup_probe tool once with key alpha. '
                                    'Then tell me the exact stored value it returns. Do not guess.'),
    }]}
    tool_blocks = run('Anthropic tool call with thinking history', body, check_tool)
    if tool_blocks is None:
        return
    call = next(b for b in tool_blocks if b['type'] == 'tool_use')
    body = {**body, 'messages': [*body['messages'],
        {'role': 'assistant', 'content': tool_blocks},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': call['id'],
                                     'content': PROBE_VALUE}]},
    ]}

    def check_tool_result(result, blocks):
        if result[2] not in ('end_turn', 'stop_sequence') or PROBE_VALUE not in result[1]:
            raise ValueError('final answer did not return the supplied tool result')

    run('Anthropic tool result with thinking history', body, check_tool_result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='Ready infer-stack endpoint alias')
    parser.add_argument('--effort', default='medium',
                        choices=['minimal', 'low', 'medium', 'high', 'xhigh', 'max'],
                        help='Positive OpenAI effort to test')
    parser.add_argument('--budget', type=int, default=2048)
    parser.add_argument('--max-tokens', type=int, default=8192)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--single-turn-only', action='store_true', help='Skip history and tool round-trip checks')
    parser.add_argument('--nonstream', action='store_true', help='Test JSON instead of SSE')
    parser.add_argument('--show-thinking', action='store_true', help='Print all received reasoning')
    args = parser.parse_args(argv)
    if not 0 < args.budget < args.max_tokens or args.timeout <= 0:
        parser.error('require 0 < budget < max-tokens and positive timeout')
    base = query('OPENAI_BASE_URL').rstrip('/').removesuffix('/v1') + '/v1'
    key = query('LITELLM_MASTER_KEY')
    stream = not args.nonstream
    failed = False
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Authorization'] = f'Bearer {key}'
        opts = dict(timeout=(10, args.timeout), allow_redirects=False)
        try:
            with session.get(base + '/model/info', **opts) as response:
                if response.status_code != 200:
                    raise ValueError(f'HTTP {response.status_code}: {response.text}')
                rows = [r for r in response.json()['data'] if r.get('model_name') == args.model]
            if not rows:
                raise ValueError('alias absent from gateway model info')
            for row in rows:
                info = row.get('model_info') or {}
                levels = info.get('reasoning_effort_levels')
                print('Native levels:', levels)
                if not isinstance(levels, list) or not levels:
                    raise ValueError('route lacks native effort declaration; run infer-stack apply')
                if args.effort in levels:
                    print('Note: requested effort is native; this is not a rounding test for this route.')
        except (ValueError, KeyError, TypeError, requests.RequestException) as exc:
            print('Metadata check FAILED:', str(exc).replace(key, '[REDACTED]'))
            return 1
        def run(label, path, body, check):
            nonlocal failed
            start = time.monotonic()
            try:
                result, blocks = request_case(session, base, path, body, opts)
                check(result, blocks)
                reasoning, text, _, usage = result
                print(f'{label}: PASS ({time.monotonic() - start:.2f}s; '
                      f'{len(reasoning)} reasoning chars, {len(text)} answer chars)')
                print('Usage:', json.dumps(usage))
                if args.show_thinking:
                    print('Reasoning:', reasoning.replace(key, '[REDACTED]'))
                    print('Answer:', text.replace(key, '[REDACTED]'))
                return blocks
            except (ValueError, KeyError, TypeError, requests.RequestException) as exc:
                failed = True
                print(f'{label}: FAIL ({time.monotonic() - start:.2f}s): '
                      + str(exc).replace(key, '[REDACTED]'))
                return None

        first_body = first_blocks = None
        for label, path, body in cases(args.model, args.max_tokens, effort=args.effort,
                                       budget=args.budget, stream=stream):
            blocks = run(label, path, body, lambda result, _: check_result(result))
            if path == '/messages' and 'thinking' in body:
                first_body, first_blocks = body, blocks
        if not args.single_turn_only:
            if first_blocks is None:
                print('History checks skipped: the initial Anthropic budget request failed.')
                failed = True
            else:
                history_cases(first_body, first_blocks,
                              lambda label, body, check: run(label, '/messages', body, check))
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
