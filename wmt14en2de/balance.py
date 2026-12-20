"""Maximize predicted matches at the input corpus length. Use at most one edit per sentence."""

import numpy as np


def allocate(offset, change, allowed, utility):
    """Keep the first winner for each length. Zero change also competes with doing nothing."""
    rows = np.repeat(np.arange(len(offset) - 1), np.diff(offset))
    ids = np.flatnonzero(allowed)
    if not np.isfinite(utility[ids]).all() or np.any(abs(change) > 5):
        raise ValueError("Expected finite utilities and length changes within five tokens")
    key = 11 * rows[ids] + 5 + change[ids]
    maximum = np.full((len(offset) - 1) * 11, -np.inf)
    np.maximum.at(maximum, key, utility[ids])
    first = np.full(len(maximum), len(allowed), dtype=np.int64)
    win = utility[ids] == maximum[key]
    np.minimum.at(first, key[win], ids[win])

    options = []
    for row in first.reshape(-1, 11):
        same = row[5]
        keep = same == len(allowed) or utility[same] <= 0
        baseline = 0 if keep else utility[same]
        choices = [(-1 if keep else same, 0, 0.)]
        choices.extend((j, k - 5, utility[j] - baseline)
                       for k, j in enumerate(row) if k != 5 and j < len(allowed))
        options.append(choices)
    return solve(options)


def solve(options):
    """Dynamic program indexed by net change. Remove states that cannot return to zero."""
    bound = np.zeros((len(options) + 1, 2), dtype=np.int64)
    for i in reversed(range(len(options))):
        steps = [d for _, d, _ in options[i]]
        bound[i] = bound[i + 1] + (min(steps), max(steps))

    left = right = 0
    scores = np.zeros(1)
    history = []
    for i, row in enumerate(options):
        low = max(left + min(d for _, d, _ in row), -bound[i + 1, 1])
        high = min(right + max(d for _, d, _ in row), -bound[i + 1, 0])
        values = np.full(high + 1 - low, -np.inf)
        trace = np.zeros(len(values), np.uint8)
        for j, (_, step, gain) in enumerate(row):
            a, b = max(low, left + step), min(high, right + step)
            if a > b:
                continue
            new = scores[a - step - left:b + 1 - step - left] + gain
            dest = slice(a - low, b + 1 - low)
            trace[dest][new > values[dest]] = j
            np.maximum(values[dest], new, out=values[dest])
        scores, left, right = values, low, high
        history.append((left, trace))

    position = 0
    chosen = np.empty(len(history), dtype=np.int64)
    for i in reversed(range(len(history))):
        low, trace = history[i]
        chosen[i], step, _ = options[i][trace[position - low]]
        position -= step
    if position or not np.isfinite(scores[0]):
        raise ValueError("No path at the original token count")
    return chosen
