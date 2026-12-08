"""Ephemeral multi-turn chat state and cancellable OpenAI SSE transport.

No Textual dependencies, lease operations, persistence, or tool execution.
Only successfully completed text turns are replayed as conversation history.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChatTurn:
    prompt: str
    effort: str | None = None
    answer: str = ''
    reasoning: str = ''
    status: str = 'streaming'
    error: str = ''
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    started: float = field(default_factory=time.monotonic)
    first_output: float | None = None
    last_output: float | None = None
    elapsed: float | None = None

    def receive(self, event: dict) -> None:
        if event.get('error'):
            error = event['error']
            raise RuntimeError(str(error.get('message', error) if isinstance(error, dict) else error)[:500])
        if isinstance(event.get('usage'), dict):
            self.usage = event['usage']
        # Request one choice; never concatenate different candidates.
        for choice in event.get('choices') or []:
            if choice.get('index', 0) != 0:
                continue
            delta = choice.get('delta') or {}
            if delta.get('tool_calls') or delta.get('function_call'):
                raise RuntimeError('Tool execution is not supported by this chat interface.')
            answer = delta.get('content')
            reasoning = delta.get('reasoning_content') or delta.get('reasoning')
            if isinstance(answer, str) and answer:
                self.answer += answer
            if isinstance(reasoning, str) and reasoning:
                self.reasoning += reasoning
            if answer or reasoning:
                now = time.monotonic()
                if self.first_output is None:
                    self.first_output = now
                self.last_output = now
            if choice.get('finish_reason') is not None:
                self.finish_reason = choice['finish_reason']

    def finish(self, status: str, error: str = '') -> None:
        self.status = status
        self.error = error
        self.elapsed = time.monotonic() - self.started

    def stats(self, context_limit: int | None = None) -> str:
        parts = [self.status.capitalize()]
        elapsed = self.elapsed if self.elapsed is not None else time.monotonic() - self.started
        parts.append(f'{elapsed:.1f}s')
        if self.first_output is not None:
            parts.append(f'TTFT {self.first_output - self.started:.2f}s')
        n = self.usage.get('completion_tokens')
        p = self.usage.get('prompt_tokens')
        if isinstance(n, int):
            parts.append(f'{n:,} output tokens')
            if self.first_output is not None and self.last_output is not None:
                duration = self.last_output - self.first_output
                if n > 1 and duration > 0:
                    parts.append(f'{(n - 1) / duration:.1f} tok/s (est.)')
        if isinstance(p, int):
            total = p + (n if isinstance(n, int) else 0)
            parts.append(f'context {total:,}' + (f' / {context_limit:,}' if context_limit else ''))
        details = self.usage.get('prompt_tokens_details') or {}
        if isinstance(details, dict) and isinstance(details.get('cached_tokens'), int):
            parts.append(f'{details["cached_tokens"]:,} cached')
        if self.finish_reason and self.finish_reason != 'stop':
            parts.append(f'finish: {self.finish_reason}')
        return ' · '.join(parts)


@dataclass
class ChatSession:
    turns: list[ChatTurn] = field(default_factory=list)
    draft: str = ''
    effort: str | None = None

    def start(self, prompt: str, *, retry: bool = False) -> ChatTurn:
        if self.turns and self.turns[-1].status == 'streaming':
            raise RuntimeError('A response is already streaming.')
        if retry:
            if not self.turns:
                raise RuntimeError('Nothing to regenerate.')
            prompt = self.turns.pop().prompt
        if not prompt.strip():
            raise ValueError('Enter a message first.')
        turn = ChatTurn(prompt, self.effort)
        self.turns.append(turn)
        return turn

    def messages(self) -> list[dict[str, str]]:
        messages = []
        for turn in self.turns:
            if turn.status == 'complete' or turn.status == 'streaming':
                messages.append({'role': 'user', 'content': turn.prompt})
                if turn.status == 'complete':
                    messages.append({'role': 'assistant', 'content': turn.answer})
        return messages

    def transcript(self) -> str:
        sections = []
        for turn in self.turns:
            parts = ['User:\n' + turn.prompt]
            if turn.reasoning:
                parts.append('Reasoning:\n' + turn.reasoning)
            parts.append('Assistant:\n' + turn.answer)
            if turn.status != 'complete':
                parts.append(f'[{turn.status}] {turn.error}'.rstrip())
            sections.append('\n\n'.join(parts))
        return '\n\n---\n\n'.join(sections)


async def stream_chat(client, base: str, key: str | None, model: str,
                      messages: list[dict], turn: ChatTurn, *, max_tokens: int = 4096) -> None:
    """Read SSE using an async HTTP client. Cancellation exits the response context.

    Do not retry generation automatically: partial output may already exist.
    Report actual usage only; do not equate SSE chunks with tokens.
    """
    body = {'model': model, 'messages': messages, 'max_tokens': max_tokens,
            'stream': True, 'stream_options': {'include_usage': True}}
    if turn.effort is not None:
        body['reasoning_effort'] = turn.effort
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    async with client.stream('POST', base.rstrip('/') + '/chat/completions',
                             json=body, headers=headers) as response:
        if not response.is_success:
            # No raw headers/keys or arbitrary server body in exceptions/logs.
            raise RuntimeError(f'Gateway returned HTTP {response.status_code}. Check the engine logs.')
        async for line in response.aiter_lines():
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            if data:
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise RuntimeError('Invalid SSE event.')
                turn.receive(event)
    if turn.finish_reason is None:
        raise RuntimeError('Incomplete stream (no finish reason).')
    if turn.finish_reason in ('tool_calls', 'function_call', 'content_filter'):
        raise RuntimeError(f'Unsupported response finish reason: {turn.finish_reason}')
    if not turn.answer.strip():
        raise RuntimeError('No text answer returned. Try a larger output limit or lower reasoning effort.')


def route_metadata(payload: Any) -> dict[str, dict]:
    """Extract only client-facing capability metadata; never retain credentials.

    When dynamic routing has several entries per alias, offer only efforts
    common to every entry, and the smallest advertised context window.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
        raise ValueError('Invalid gateway model metadata.')
    result: dict[str, dict] = {}
    allowed = {'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'}
    for row in payload['data']:
        if not isinstance(row, dict) or not isinstance(row.get('model_name'), str):
            continue
        name = row['model_name']
        info = row.get('model_info') or {}
        if not isinstance(info, dict):
            info = {}
        raw = info.get('reasoning_effort_levels')
        levels = tuple(dict.fromkeys(v for v in raw if isinstance(v, str) and v in allowed)) if isinstance(raw, list) else ()
        if info.get('supports_reasoning') is False:
            levels = ()
        context = info.get('max_input_tokens')
        context = context if type(context) is int and context > 0 else None
        if name in result:
            prior = result[name]
            levels = tuple(v for v in prior['efforts'] if v in levels)
            limits = [v for v in (prior['context'], context) if v is not None]
            context = min(limits) if limits else None
        result[name] = {'efforts': levels, 'context': context}
    return result
