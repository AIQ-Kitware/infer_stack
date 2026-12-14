"""Inspect and edit request-level prompts without rendering a model template.

No inference, credentials, token estimates, or production configuration here.
The original request remains the authority for ordering and block metadata.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from collections import Counter
from pathlib import Path

from .stream import payload_from_bytes


def read_request(path):
    """Accept a raw JSON file, a case, or a recorder root (latest case)."""
    path = Path(path).expanduser()
    if path.is_dir():
        if not (path / 'request.json').is_file():
            candidates = list(path.glob('*/request.json'))
            if not candidates:
                raise ValueError('no captured requests in directory')
            path = max(candidates, key=lambda p: (p.stat().st_mtime_ns, str(p)))
        else:
            path /= 'request.json'
    raw = path.read_bytes()
    return path, raw, payload_from_bytes(raw)


def tool_name(tool):
    if not isinstance(tool, dict):
        return None
    function = tool.get('function')
    return function.get('name') if isinstance(function, dict) else tool.get('name')


def instruction_slots(payload):
    """Yield (parent, key) for actual text slots, including developer messages."""
    def slots(parent, key):
        value = parent.get(key)
        if isinstance(value, str):
            yield parent, key
        elif isinstance(value, list):
            for block in value:
                if isinstance(block, dict) and block.get('type') in ('text', 'input_text') and isinstance(block.get('text'), str):
                    yield block, 'text'
    if 'system' in payload:
        yield from slots(payload, 'system')
    for msg in payload['messages']:
        if isinstance(msg, dict) and msg.get('role') in ('system', 'developer'):
            yield from slots(msg, 'content')


def message_sections(payload, *, all_messages=False):
    if 'system' in payload:
        yield 'system (top-level)', payload['system']
    for i, msg in enumerate(payload['messages']):
        if not isinstance(msg, dict):
            continue
        role = msg.get('role', 'unknown')
        if all_messages or role in ('system', 'developer'):
            yield f'message[{i}] {role}', msg if all_messages else msg.get('content')


def render_prompt(payload, *, all_messages=False, tools=False):
    """Human-readable exact text; structured blocks remain explicit JSON."""
    parts = []
    def render_value(label, value):
        if isinstance(value, list):
            # Keep newlines in system text readable, not JSON-escaped. Other
            # content blocks and all their metadata remain represented.
            for index, block in enumerate(value):
                block_label = f'{label} block[{index}]'
                if isinstance(block, dict) and block.get('type') in ('text', 'input_text') and isinstance(block.get('text'), str):
                    metadata = {k: v for k, v in block.items() if k != 'text'}
                    parts.append(f'=== {block_label} ===\n' + json.dumps(metadata, ensure_ascii=False) + '\n' + block['text'])
                else:
                    parts.append(f'=== {block_label} ===\n' + json.dumps(block, ensure_ascii=False, indent=2))
            if not value:
                parts.append(f'=== {label} ===\n[]')
        else:
            parts.append(f'=== {label} ===\n' + (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)))

    for label, value in message_sections(payload, all_messages=all_messages):
        if all_messages and label.startswith('message['):
            metadata = {k: v for k, v in value.items() if k not in ('role', 'content')}
            if metadata:
                render_value(label + ' metadata', metadata)
            if 'content' in value:
                render_value(label, value['content'])
        else:
            render_value(label, value)
    if tools:
        parts.append('=== tools ===\n' + json.dumps(payload.get('tools', []), ensure_ascii=False, indent=2))
    return '\n\n'.join(parts) + ('\n' if parts else '')


PARAMETERS = ('stream', 'max_tokens', 'max_completion_tokens', 'temperature',
              'top_p', 'top_k', 'min_p', 'seed', 'reasoning_effort', 'thinking',
              'output_config', 'chat_template_kwargs', 'presence_penalty',
              'frequency_penalty', 'repeat_penalty', 'tool_choice', 'parallel_tool_calls')


def summary(raw, payload):
    """Request sizes and requested parameters, not model token counts."""
    messages = payload['messages']
    tools = payload.get('tools') or []
    roles = Counter(m.get('role', 'unknown') for m in messages if isinstance(m, dict))
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'request_bytes': len(raw),
            'model': payload.get('model'), 'message_roles': dict(roles),
            'instruction_text_chars': sum(len(parent[key]) for parent, key in instruction_slots(payload)),
            'tool_count': len(tools), 'tool_json_chars': len(json.dumps(tools, ensure_ascii=False, separators=(',', ':'))),
            'tool_names': [tool_name(t) for t in tools],
            'parameters': {key: payload[key] for key in PARAMETERS if key in payload}}


def compare(left, right, *, all_messages=False, tools=False):
    """Unified text diff; never normalizes/rewrites the actual request."""
    a = render_prompt(left, all_messages=all_messages, tools=tools)
    b = render_prompt(right, all_messages=all_messages, tools=tools)
    return ''.join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
                                       fromfile='left', tofile='right'))


def validate_edits(changes):
    if 'system_append' in changes and (not isinstance(changes['system_append'], str) or not changes['system_append']):
        raise ValueError('system_append must be nonempty text')
    if 'system_replacements' in changes:
        edits = changes['system_replacements']
        if not isinstance(edits, list) or not edits:
            raise ValueError('system_replacements must be a nonempty list')
        for edit in edits:
            if (not isinstance(edit, dict) or set(edit) != {'find', 'replace'} or
                    not isinstance(edit['find'], str) or not edit['find'] or not isinstance(edit['replace'], str)):
                raise ValueError('each replacement requires nonempty find and textual replace')
    if 'tools_keep' in changes:
        names = changes['tools_keep']
        if (not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)):
            raise ValueError('tools_keep must be a list of distinct nonempty names')


def apply_edits(payload, changes, *, anthropic=False):
    """Modify a private copy; require unambiguous literal matches, no silent no-ops."""
    for edit in changes.get('system_replacements', []):
        slots = list(instruction_slots(payload))
        matches = [(p, k) for p, k in slots if edit['find'] in p[k]]
        if sum(p[k].count(edit['find']) for p, k in matches) != 1:
            raise ValueError('system replacement must match exactly once in instruction text')
        parent, key = matches[0]
        parent[key] = parent[key].replace(edit['find'], edit['replace'], 1)
    if 'system_append' in changes:
        slots = list(instruction_slots(payload))
        if slots:
            parent, key = slots[-1]
            parent[key] += '\n\n' + changes['system_append']
        elif 'system' in payload or any(isinstance(m, dict) and m.get('role') in ('system', 'developer') for m in payload['messages']):
            raise ValueError('existing instructions have no editable text slot')
        elif anthropic:
            payload['system'] = changes['system_append']
        else:
            payload['messages'].insert(0, {'role': 'system', 'content': changes['system_append']})
    if 'tools_keep' in changes:
        # Removing schemas from an existing tool conversation can make its
        # history or forced tool choice invalid. Only support pre-tool cases.
        for message in payload['messages']:
            if not isinstance(message, dict):
                raise ValueError('expected message objects for tool ablation')
            content = message.get('content')
            if (message.get('role') in ('tool', 'function') or message.get('tool_calls') or
                    message.get('function_call') or (isinstance(content, list) and
                    any(isinstance(b, dict) and b.get('type') in ('tool_use', 'tool_result', 'server_tool_use') for b in content))):
                raise ValueError('tool ablation requires a request before tool history')
        choice = payload.get('tool_choice')
        if choice not in (None, 'auto', 'none', {'type': 'auto'}, {'type': 'none'}):
            raise ValueError('tool ablation requires no forced tool choice')
        tools = payload.get('tools') or []
        names = [tool_name(t) for t in tools]
        keep = set(changes['tools_keep'])
        if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names) or not keep <= set(names):
            raise ValueError('tool ablation requires unique known tool names')
        if keep:
            payload['tools'] = [t for t in tools if tool_name(t) in keep]
        else:
            for key in ('tools', 'tool_choice', 'parallel_tool_calls'):
                payload.pop(key, None)
