"""Conversation and wire protocol tests without a TUI, GPU or gateway."""
from __future__ import annotations

import asyncio
import json

import pytest

from infer_stack.chat import ChatSession, route_metadata, stream_chat


def _event(**data):
    return 'data: ' + json.dumps(data) + '\n\n'


def _delta(**fields):
    return _event(choices=[{'index': 0, 'delta': fields}])


FINISH = _event(choices=[{'index': 0, 'delta': {}, 'finish_reason': 'stop'}])
USAGE = _event(choices=[], usage={'prompt_tokens': 100, 'completion_tokens': 5,
                                 'prompt_tokens_details': {'cached_tokens': 80}})


def test_history_uses_only_completed_turns_and_regenerate_replaces_last():
    session = ChatSession(effort='high')
    first = session.start('hello')
    first.answer = 'hi'
    first.reasoning = 'private reasoning from model'
    first.finish('complete')
    second = session.start('second')
    second.answer = 'partial'
    second.finish('stopped')
    third = session.start('third')
    assert session.messages() == [
        {'role': 'user', 'content': 'hello'},
        {'role': 'assistant', 'content': 'hi'},
        {'role': 'user', 'content': 'third'},
    ]
    assert 'partial' in session.transcript()
    assert 'private reasoning' in session.transcript()
    third.finish('error', 'broken stream')
    retry = session.start('', retry=True)
    assert retry.prompt == 'third' and retry.effort == 'high'
    assert retry.answer == '' and retry is not third
    assert len(session.turns) == 3
    assert not any(m['content'] == 'partial' for m in session.messages())
    with pytest.raises(RuntimeError, match='already streaming'):
        session.start('duplicate')


def test_gateway_metadata_intersects_dynamic_routes_and_ignores_credentials():
    rows = {'data': [
        {'model_name': 'a', 'litellm_params': {'api_key': 'secret'},
         'model_info': {'reasoning_effort_levels': ['none', 'high', 'xhigh', 'invalid'],
                        'max_input_tokens': 131072}},
        {'model_name': 'a', 'model_info': {'reasoning_effort_levels': ['none', 'high'],
                                          'max_input_tokens': 65536}},
        {'model_name': 'b', 'model_info': {'supports_reasoning': False,
                                          'reasoning_effort_levels': ['high']}},
        {'model_name': 'c', 'model_info': {'reasoning_effort_levels': 'high'}},
    ]}
    assert route_metadata(rows) == {
        'a': {'efforts': ('none', 'high'), 'context': 65536},
        'b': {'efforts': (), 'context': None},
        'c': {'efforts': (), 'context': None},
    }


def test_stream_text_reasoning_usage_auth_and_effort():
    httpx = pytest.importorskip('httpx')
    captured = []

    def serve(request):
        captured.append((str(request.url), request.headers.get('authorization'), json.loads(request.content)))
        data = _delta(reasoning_content='think') + _delta(content='hello') + _delta(content=' world') + FINISH + USAGE + 'data: [DONE]\n\n'
        return httpx.Response(200, text=data, headers={'Content-Type': 'text/event-stream'})

    async def run():
        session = ChatSession(effort='none')
        turn = session.start('test')
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            await stream_chat(client, 'http://gateway/v1', 'key', 'qwen', session.messages(), turn, max_tokens=123)
        turn.finish('complete')
        assert turn.answer == 'hello world'
        assert turn.reasoning == 'think'
        assert turn.finish_reason == 'stop'
        assert turn.first_output is not None
        assert '5 output tokens' in turn.stats(1024)
        assert 'context 105 / 1,024' in turn.stats(1024)
        assert '80 cached' in turn.stats()

    asyncio.run(run())
    assert captured == [('http://gateway/v1/chat/completions', 'Bearer key', {
        'model': 'qwen', 'messages': [{'role': 'user', 'content': 'test'}],
        'max_tokens': 123, 'stream': True, 'stream_options': {'include_usage': True},
        'reasoning_effort': 'none',
    })]


@pytest.mark.parametrize('data,match', [
    (_delta(content='partial'), 'Incomplete stream'),
    (_event(error={'message': 'engine broke'}), 'engine broke'),
    (_delta(tool_calls=[{'index': 0}]), 'Tool execution'),
    (_delta(reasoning='thinking only') + FINISH, 'No text answer'),
])
def test_stream_failure_is_not_a_success(data, match):
    httpx = pytest.importorskip('httpx')

    async def run():
        def serve(request):
            assert 'reasoning_effort' not in json.loads(request.content)
            return httpx.Response(200, text=data)

        session = ChatSession()
        turn = session.start('test')
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            with pytest.raises(RuntimeError, match=match):
                await stream_chat(client, 'http://gateway/v1', None, 'qwen', session.messages(), turn)

    asyncio.run(run())


def test_cancel_stream_closes_http_response_while_waiting():
    httpx = pytest.importorskip('httpx')

    async def run():
        waiting = asyncio.Event()
        closed = asyncio.Event()

        class SlowStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield _delta(content='partial').encode()
                waiting.set()
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        def serve(request):
            return httpx.Response(200, stream=SlowStream())

        session = ChatSession()
        turn = session.start('test')
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            task = asyncio.create_task(stream_chat(client, 'http://gateway/v1', None, 'qwen', session.messages(), turn))
            await asyncio.wait_for(waiting.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            assert closed.is_set()
        turn.finish('stopped')
        assert turn.answer == 'partial'
        assert session.messages() == []

    asyncio.run(run())
