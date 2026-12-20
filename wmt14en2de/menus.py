"""Apply one German phrase change, preserving the raw spacing of the incumbent."""

import gzip
import json
import re
from collections import Counter
from html import unescape

import numpy as np

LETTER = re.compile(r"[^\W\d_]+")


def options(folder):
    with gzip.open(folder / "options.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def grams(words):
    return Counter(tuple(words[i:i + n]) for n in range(1, 5)
                   for i in range(len(words) - n + 1))


def boundary(a, b):
    """Return shared prefix length and exclusive ends of the two changed middles."""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    i, j = len(a), len(b)
    while min(i, j) > start and a[i - 1] == b[j - 1]:
        i, j = i - 1, j - 1
    return start, i, j


def spans(raw, tokens):
    written = list(LETTER.finditer(raw))
    wanted = [(i, w) for i, t in enumerate(tokens) if t != "##AT##-##AT##"
              for w in LETTER.findall(unescape(t))]
    if [m[0] for m in written] != [w for i, w in wanted]:
        return {}
    return {i: m.span() for (i, w), m in zip(wanted, written, strict=True) if tokens[i] == w and w.isalpha()}


def splice(raw, words, places, i, old, phrase, *, historical_compounds=False):
    """Allow only whole word replacements across an unambiguous surface interval."""
    if (i < 0 or i + old > len(words) or not all(w.isalpha() for w in phrase)
            or min(len(words), len(words) - old + len(phrase)) < 3):
        return None
    if i == 0 or words[i - 1] in (".", "!", "?"):
        if not (old and phrase and phrase[0][0].isupper()):
            return None
    if not old:
        if not phrase or i - 1 not in places or i not in places:
            return None
        start = places[i][0]
        if raw[places[i - 1][1]:start] != " ":
            return None
        return raw[:start] + " ".join(phrase) + " " + raw[start:]
    if any(j not in places for j in range(i, i + old)):
        return None
    start, end = places[i][0], places[i + old - 1][1]
    if raw[start:end] != " ".join(words[i:i + old]):
        return None
    if not phrase:
        if not start or raw[start - 1] != " ":
            return None
        # Removing the leading space can turn "ein alt-neu" into "ein-neu".
        # Both retokenize as expected, so the round-trip check cannot catch it.
        if not historical_compounds and raw[end:end + 1] == "-":
            return None
        start -= 1
    return raw[:start] + " ".join(phrase) + raw[end:]


def changed(a, b):
    return set(a - b) | set(b - a)


def local(words, i, size):
    return Counter(tuple(words[j:j + n]) for n in range(1, 5)
                   for j in range(max(0, i - n + 1), min(i + size, len(words) - n + 1)))


def transfer(row, prior, coord, valid):
    """Reuse an edit on top of an earlier edit only if their clipped n-grams are independent."""
    (text, tokens), *items = row
    if len(items) != len(valid):
        raise ValueError("Menu size differs from the feature offsets")
    if prior is None or prior == (text, tokens):
        return text, {j: items[j][0] for j in np.flatnonzero(valid)}
    raw, other = prior
    draft, words = tokens.split(), other.split()
    prefix, stop, end = boundary(draft, words)
    affected = changed(grams(draft), grams(words))
    places = spans(raw, words)
    result = {}
    for j in np.flatnonzero(valid):
        i, old, new = map(int, coord[j])
        if draft == words or i + old + 3 <= prefix:
            pos = i
        elif i >= stop + 3:
            pos = i + end - stop
        else:
            continue
        target = items[j][1].split()
        if affected & changed(local(draft, i, old), local(target, i, new)):
            continue
        # Reapply the original menu's compound edit only when its draft
        # already had a joined hyphen. Never introduce one from the prior.
        line = splice(raw, words, places, pos, old, target[i:i + new],
                      historical_compounds=draft[i + old:i + old + 1] == ["##AT##-##AT##"])
        if line is not None:
            result[j] = line
    return raw, result


def admissible(folder, sites, prior):
    if prior is None:
        return sites.valid.copy()
    allowed = np.zeros_like(sites.valid)
    pairs = zip(sites.offset[:-1], sites.offset[1:], strict=True)
    for row, incumbent, (a, b) in zip(options(folder), prior, pairs, strict=True):
        _, menu = transfer(row, incumbent, sites.coord[a:b], sites.valid[a:b])
        allowed[a:b][list(menu)] = True
    return allowed


def render(folder, sites, prior, chosen):
    lines = []
    for i, (row, j) in enumerate(zip(options(folder), chosen, strict=True)):
        a, b = sites.offset[i:i + 2]
        if j != -1 and not a <= j < b:
            raise ValueError("Edit belongs to a different sentence")
        keep = None if prior is None else prior[i]
        if len(row) != b - a + 1:
            raise ValueError("Unexpected number of alternatives")
        if j < 0:
            result = row[0][0] if keep is None else keep[0]
        else:
            eligible = np.arange(a, b) == j
            _, menu = transfer(row, keep, sites.coord[a:b], eligible)
            result = menu[j - a]
        if "\n" in result or "\r" in result:
            raise ValueError("Embedded line break")
        lines.append(result)
    return ("\n".join(lines) + "\n").encode("utf-8")
