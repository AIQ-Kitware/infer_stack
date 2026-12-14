"""Content-free generation metrics, independent of HTTP and storage."""
from __future__ import annotations

import re

WORD = re.compile(r"\w+(?:['\u2019]\w+)?", re.UNICODE)
WINDOWS = (64, 256)
STRIDE = 16
REPEAT_THRESHOLD = 0.45


def words(text):
    return WORD.findall(text.casefold())


def repetition(text):
    """Heuristic word-trigram repetition; not a token count or semantic judge."""
    tokens = words(text)
    worst = 0.0
    first = None
    first_width = None
    for width in WINDOWS:
        end = len(tokens) - width
        if end < 0:
            continue
        for start in sorted({*range(0, end + 1, STRIDE), end}):
            window = tokens[start:start + width]
            grams = list(zip(window, window[1:], window[2:]))
            score = 1 - len(set(grams)) / len(grams)
            worst = max(worst, score)
            if score >= REPEAT_THRESHOLD and (first is None or start < first):
                first, first_width = start, width
    return {'words': len(tokens), 'max_repeated_trigram_fraction': worst,
            'first_repetitive_window_word': first,
            'first_repetitive_window_width': first_width,
            'repetition_flag': first is not None, 'windows_words': list(WINDOWS),
            'stride_words': STRIDE, 'threshold': REPEAT_THRESHOLD}


def summarize(rows):
    """Small content-free report. Flagged != proved useless; missing != zero."""
    from collections import defaultdict
    from statistics import median
    groups = defaultdict(list)
    for row in rows:
        groups[row.get('variant', 'baseline')].append(row)
    results = []
    for name, group in groups.items():
        completed = [r for r in group if r['status'] == 'complete' and r.get('capture_status', 'recorded') == 'recorded']
        metrics = [r['metrics'] for r in completed]
        before_tool = [m['reasoning_chars_before_tool'] for m in metrics
                       if m['reasoning_chars_before_tool'] is not None]
        reasoning_tokens = [m['reasoning_tokens'] for m in metrics
                            if isinstance(m['reasoning_tokens'], int)]
        elapsed = [r['elapsed_seconds'] for r in completed]
        def median_metric(key):
            values = [m[key] for m in metrics if m.get(key) is not None]
            return median(values) if values else None
        results.append({'variant': name, 'trials': len(group), 'complete': len(completed),
                        'length_finishes': sum(m['finish_reason'] == 'length' for m in metrics),
                        'reasoning_flagged': sum(m['reasoning_repetition']['repetition_flag'] for m in metrics),
                        'reasoning_observed': sum(m['reasoning_observed'] for m in metrics),
                        'valid_tool_trials': sum(m['well_formed_offered_tool_calls'] > 0 for m in metrics),
                        'median_prompt_tokens': median_metric('prompt_tokens'),
                        'median_completion_tokens': median_metric('completion_tokens'),
                        'median_reasoning_chars': median_metric('reasoning_chars'),
                        'median_text_chars': median_metric('text_chars'),
                        'expected_tool_trials': (sum(m['expected_tool_name_matched'] is True for m in metrics)
                                                 if any(m['expected_tool_name_matched'] is not None for m in metrics) else None),
                        'median_reasoning_chars_before_tool': median(before_tool) if before_tool else None,
                        'median_reasoning_tokens': median(reasoning_tokens) if reasoning_tokens else None,
                        'reasoning_token_usage_observed': len(reasoning_tokens),
                        'median_elapsed_seconds': median(elapsed) if elapsed else None})
    return results
