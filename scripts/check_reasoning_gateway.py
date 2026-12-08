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


def observe_stream(lines, anthropic):
    reasoning, text = [], []
    events = collections.Counter()
    usage = {}
    stop = None
    done = False
    for raw in sse_data(lines):
        if raw == '[DONE]':
            if not anthropic:
                done = True
            continue
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise ValueError('SSE event is not an object')
        if event.get('error') or event.get('type') == 'error':
            raise ValueError(f'stream error: {event.get("error")}')
        if anthropic:
            typ = event.get('type')
            events[typ] += 1
            delta = event.get('delta') or {}
            block = event.get('content_block') or {}
            if typ == 'content_block_start':
                reasoning.append(block.get('thinking') or '')
                text.append(block.get('text') or '')
            elif typ == 'content_block_delta':
                reasoning.append(delta.get('thinking') or '')
                text.append(delta.get('text') or '')
            elif typ == 'message_start':
                usage.update((event.get('message') or {}).get('usage') or {})
            elif typ == 'message_delta':
                stop = delta.get('stop_reason') or stop
            elif typ == 'message_stop':
                done = True
            if delta.get('type'):
                events[delta['type']] += 1
        else:
            for choice in event.get('choices') or []:
                delta = choice.get('delta') or {}
                reasoning.append(delta.get('reasoning_content') or delta.get('reasoning') or '')
                text.append(delta.get('content') or '')
                stop = choice.get('finish_reason') or stop
        usage.update(event.get('usage') or {})
    if anthropic and (events['message_start'] != 1 or events['message_stop'] != 1):
        raise ValueError(f'expected one message_start and message_stop, got {dict(events)}')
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='Ready infer-stack endpoint alias')
    parser.add_argument('--effort', default='medium',
                        choices=['minimal', 'low', 'medium', 'high', 'xhigh', 'max'],
                        help='Positive OpenAI effort to test')
    parser.add_argument('--budget', type=int, default=2048)
    parser.add_argument('--max-tokens', type=int, default=8192)
    parser.add_argument('--timeout', type=float, default=180)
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
        for label, path, body in cases(args.model, args.max_tokens, effort=args.effort,
                                       budget=args.budget, stream=stream):
            start = time.monotonic()
            try:
                anthropic = path == '/messages'
                headers = {'anthropic-version': '2023-06-01'} if anthropic else {}
                with session.post(base + path, json=body, headers=headers, stream=stream, **opts) as response:
                    if response.status_code != 200:
                        raise ValueError(f'HTTP {response.status_code}: {response.text}')
                    if stream:
                        response.encoding = 'utf-8'
                        result = observe_stream(response.iter_lines(decode_unicode=True), anthropic)
                    else:
                        result = observe_json(response.json(), anthropic)
                check_result(result)
                reasoning, text, _, usage = result
                print(f'{label}: PASS ({time.monotonic() - start:.2f}s; '
                      f'{len(reasoning)} reasoning chars, {len(text)} answer chars)')
                print('Usage:', json.dumps(usage))
                if args.show_thinking:
                    print('Reasoning:', reasoning.replace(key, '[REDACTED]'))
                    print('Answer:', text.replace(key, '[REDACTED]'))
            except (ValueError, KeyError, TypeError, requests.RequestException) as exc:
                failed = True
                print(f'{label}: FAIL ({time.monotonic() - start:.2f}s): '
                      + str(exc).replace(key, '[REDACTED]'))
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
