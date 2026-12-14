"""Exercise diagnostic checks without a gateway, model, network or lease."""
import json

import pytest

from scripts.check_reasoning_gateway import (
    PROBE_VALUE, cases, check_result, history_cases, observe_json,
    observe_stream, read_anthropic_stream,
)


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
        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'thinking', 'thinking': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'thinking_delta', 'thinking': 'compute'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'content_block_start', 'index': 1, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'text_delta', 'text': '47242'}},
        {'type': 'content_block_stop', 'index': 1},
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



def test_reassemble_thinking_signature_and_tool_json():
    events = anthropic_events()[:3] + [
        {'type': 'content_block_delta', 'index': 0,
         'delta': {'type': 'signature_delta', 'signature': 'sig'}},
        {'type': 'content_block_delta', 'index': 0,
         'delta': {'type': 'signature_delta', 'signature': 'nature'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'content_block_start', 'index': 1, 'content_block': {
            'type': 'tool_use', 'id': 'tool1', 'name': 'lookup_probe', 'input': {},
        }},
        {'type': 'content_block_delta', 'index': 1,
         'delta': {'type': 'input_json_delta', 'partial_json': '{"key":'}},
        {'type': 'content_block_delta', 'index': 1,
         'delta': {'type': 'input_json_delta', 'partial_json': '"alpha"}'}},
        {'type': 'content_block_stop', 'index': 1},
        {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use'}},
        {'type': 'message_stop'},
    ]
    message = read_anthropic_stream(frames(events))
    assert message['content'] == [
        {'type': 'thinking', 'thinking': 'compute', 'signature': 'signature'},
        {'type': 'tool_use', 'id': 'tool1', 'name': 'lookup_probe', 'input': {'key': 'alpha'}},
    ]
    assert observe_json(message, True)[2] == 'tool_use'
    with pytest.raises(ValueError, match='incomplete'):
        read_anthropic_stream(frames([e for e in events if not (
            e['type'] == 'content_block_stop' and e.get('index') == 1)]))


def test_history_cases_replay_actual_blocks_and_tool_result():
    body = cases('q', 8192)[-1][2]
    first = [{'type': 'thinking', 'thinking': 'compute', 'signature': 'exact-sig'},
             {'type': 'text', 'text': '47242'}]
    tool_blocks = [{'type': 'thinking', 'thinking': 'look up', 'signature': 'tool-sig'},
                   {'type': 'tool_use', 'id': 'tool1', 'name': 'lookup_probe', 'input': {'key': 'alpha'}}]
    responses = [
        ([{'type': 'thinking', 'thinking': 'add'}, {'type': 'text', 'text': '47243'}], 'end_turn'),
        (tool_blocks, 'tool_use'),
        ([{'type': 'text', 'text': PROBE_VALUE}], 'end_turn'),
    ]
    received = []

    def run(label, payload, check):
        assert payload['messages'][1]['content'] == first
        assert payload['thinking'] == body['thinking']
        blocks, stop = responses[len(received)]
        received.append(payload)
        check(observe_json({'content': blocks, 'stop_reason': stop}, True), blocks)
        return blocks

    history_cases(body, first, run)
    assert len(received) == 3
    assert received[2]['messages'][-2]['content'] == tool_blocks
    assert received[2]['messages'][-1]['content'] == [
        {'type': 'tool_result', 'tool_use_id': 'tool1', 'content': PROBE_VALUE}]
    assert len(body['messages']) == 1
