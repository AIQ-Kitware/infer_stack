"""Exercise diagnostic checks without a gateway, model, network or lease."""
import json

import pytest

from scripts.check_reasoning_gateway import cases, check_result, observe_json, observe_stream


def frames(events, *, done=False):
    for event in events:
        yield 'data: ' + json.dumps(event)
        yield ''
    if done:
        yield 'data: [DONE]'
        yield ''


def anthropic_events():
    return [
        {'type': 'message_start', 'message': {'usage': {'input_tokens': 25}}},
        {'type': 'content_block_start', 'content_block': {'type': 'thinking', 'thinking': ''}},
        {'type': 'content_block_delta', 'delta': {'type': 'thinking_delta', 'thinking': 'compute'}},
        {'type': 'content_block_stop'},
        {'type': 'content_block_start', 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': '47242'}},
        {'type': 'content_block_stop'},
        {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 8}},
        {'type': 'message_stop'},
    ]


def test_anthropic_stream_reasoning_and_usage():
    result = observe_stream(frames(anthropic_events()), True)
    assert result == ('compute', '47242', 'end_turn', {'input_tokens': 25, 'output_tokens': 8})
    check_result(result)


def test_anthropic_duplicate_start_and_missing_terminal_fail():
    events = anthropic_events()
    with pytest.raises(ValueError, match='one message_start'):
        observe_stream(frames(events[:1] + events), True)
    with pytest.raises(ValueError, match='message_stop'):
        observe_stream(frames(events[:-1]), True)


def test_empty_thinking_block_is_not_a_pass():
    events = anthropic_events()
    del events[2]
    with pytest.raises(ValueError, match='empty reasoning'):
        check_result(observe_stream(frames(events), True))


def test_openai_stream_reasoning_and_usage():
    events = [
        {'choices': [{'delta': {'reasoning_content': 'compute'}}]},
        {'choices': [{'delta': {'content': '47242'}, 'finish_reason': 'stop'}]},
        {'choices': [], 'usage': {'completion_tokens': 8}},
    ]
    result = observe_stream(frames(events, done=True), False)
    assert result == ('compute', '47242', 'stop', {'completion_tokens': 8})
    check_result(result)
    with pytest.raises(ValueError, match='terminal'):
        observe_stream(frames(events), False)


def test_nonstream_response():
    result = observe_json({'content': [{'type': 'thinking', 'thinking': 'compute'},
                                      {'type': 'text', 'text': '47242'}],
                           'stop_reason': 'end_turn'}, True)
    check_result(result)
    assert result[:2] == ('compute', '47242')
    check_result(observe_json({'choices': [{'message': {'reasoning_content': 'compute',
                                                       'content': '47242'},
                                            'finish_reason': 'stop'}]}, False))


def test_requested_medium_and_budget_are_not_changed_by_diagnostic():
    _, chat, _, messages = cases('q', 8192)
    assert chat[2]['reasoning_effort'] == 'medium'
    assert messages[2]['thinking'] == {'type': 'enabled', 'budget_tokens': 2048}
    assert chat[2]['stream_options'] == {'include_usage': True}
    assert 'stream_options' not in messages[2]
    for _, _, body in cases('q', 8192, stream=False):
        assert not body['stream'] and 'stream_options' not in body
