"""Train both word-class LMs, their emissions and the bilingual OSM classes."""

from collections import Counter
from itertools import islice
import math
import numpy as np

LEXICAL = 256
CONTEXT = 128
CENTERS = 48000
CLUSTERS = 192


SUFFIXES = sorted(
    (
        "ierungen",
        "ierung",
        "ungen",
        "heit",
        "heiten",
        "keit",
        "keiten",
        "schaft",
        "schaften",
        "tion",
        "tionen",
        "tät",
        "täten",
        "ismus",
        "isch",
        "lich",
        "igen",
        "iger",
        "iges",
        "end",
        "ende",
        "enden",
        "est",
        "sten",
        "ste",
        "ern",
        "eln",
        "en",
        "er",
        "es",
        "em",
        "st",
        "te",
        "ten",
        "et",
        "e",
        "t",
        "s",
        "n",
    ),
    key=lambda s: (-len(s), s),
)


def category(word, frequent):
    if word in frequent:
        return "W_" + word
    if any(c.isdigit() for c in word):
        return "C_NUMBER"
    if not word.isalpha():
        return "C_OTHER"
    if word.isupper():
        return "C_CAPITALS"
    lower = word.casefold()
    if word.islower() and lower.startswith("ge") and lower.endswith(("t", "en")):
        return "C_GE_T" if lower.endswith("t") else "C_GE_EN"
    suffix = next((s for s in SUFFIXES if lower.endswith(s) and len(lower) > len(s) + 1), "_")
    return ("C_N_" if word[0].isupper() else "C_L_") + suffix


def profiles(text, words):
    size = len(words)
    rank = {w: i for i, w in enumerate(words)}
    dim = 2 * (CONTEXT + 1)
    matrix = np.zeros((size, dim), dtype=np.uint32)
    with text.open("rb") as stream:
        while lines := list(islice(stream, 8192)):
            tokens = [size]
            for line in lines:
                tokens.extend(rank.get(w, size + 1) for w in line.split())
                tokens.append(size)
            ids = np.asarray(tokens, dtype=np.int32)
            for side, (center, neighbor) in enumerate(((ids[1:], ids[:-1]), (ids[:-1], ids[1:]))):
                valid = (center < size) & ((neighbor < CONTEXT) | (neighbor == size))
                col = 2 * np.minimum(neighbor[valid], CONTEXT) + side
                np.add.at(matrix, (center[valid], col), 1)
    return matrix


def cluster(matrix, words, counts):

    # Hellinger coordinates compare neighbor distributions independently of word frequency.
    x = matrix[LEXICAL:].astype(np.float32) + 0.05
    x /= x.sum(axis=1, keepdims=True)
    np.sqrt(x, out=x)
    endings = [category(w.decode(), set()) for w in words[LEXICAL:]]
    codes = {s: i for i, s in enumerate(sorted(set(endings)))}
    morph = np.zeros((len(x), len(codes)), dtype=np.float32)
    morph[np.arange(len(x)), [codes[s] for s in endings]] = 0.5
    x = np.ascontiguousarray(np.column_stack((x, morph)))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    scale = np.asarray([math.sqrt(min(counts[w], 1000)) for w in words[LEXICAL:]], dtype=np.float32)
    rng = np.random.default_rng(1729)
    centers = x[rng.choice(len(x), CLUSTERS, replace=False)].copy()
    previous = None
    trajectory = []
    for _ in range(20):
        scores = x @ centers.T
        assigned = scores.argmax(axis=1)
        trajectory.append(int(len(x) if previous is None else np.count_nonzero(assigned != previous)))
        if not trajectory[-1]:
            break
        previous = assigned.copy()
        sums = np.zeros_like(centers)
        np.add.at(sums, assigned, x * scale[:, None])
        norm = np.linalg.norm(sums, axis=1)
        active = norm > 0
        centers[active] = sums[active] / norm[active, None]
        if not active.all():
            least = np.argsort(scores.max(axis=1), kind="stable")[: np.count_nonzero(~active)]
            centers[~active] = x[least]
    return assigned, trajectory


def english_tail(word):
    text = word.decode()
    if any(char.isdigit() for char in text):
        return b"number"
    if not text.isalpha():
        return b"symbol"
    if text.isupper():
        return b"capitals"
    if text.istitle():
        return b"title"
    lower = text.casefold()
    for suffix in (
        "ation",
        "able",
        "ment",
        "ness",
        "ous",
        "ing",
        "ive",
        "ity",
        "ies",
        "est",
        "ly",
        "ed",
        "er",
        "al",
        "en",
        "s",
    ):
        if lower.endswith(suffix) and len(lower) > len(suffix) + 2:
            return suffix.encode()
    return b"word"


def bisect_profiles(counts, frequencies, levels=7):
    """Bisect square-root context distributions by cosine distance, weighting frequent words more."""
    points = np.sqrt(
        (counts.astype(np.float64) + 0.05) / (counts.sum(axis=1, keepdims=True) + 0.05 * counts.shape[1])
    )
    weights = np.sqrt(np.minimum(frequencies, 1000))
    groups = [np.arange(len(points))]
    for _ in range(levels):
        children = []
        for members in groups:
            if len(members) < 2:
                children.append(members)
                continue
            local = points[members]
            center = np.average(local, weights=weights[members], axis=0)
            left = local[(local @ center).argmin()]
            right = local[(local @ left).argmin()]
            previous = None
            for _ in range(15):
                mask = (local @ (right - left)) > 0
                if not mask.any() or mask.all():
                    break
                if previous is not None and np.array_equal(mask, previous):
                    break
                previous = mask
                left, right = [
                    np.average(local[part], weights=weights[members[part]], axis=0)
                    for part in (~mask, mask)
                ]
                left /= np.linalg.norm(left)
                right /= np.linalg.norm(right)
            if previous is None:
                children.append(members)
            else:
                children.extend((members[~previous], members[previous]))
        groups = children
    assigned = np.empty(len(points), dtype=np.int32)
    for label, members in enumerate(groups):
        assigned[members] = label
    return assigned


def class_ids(labels, counts, prefix):
    frequent = sorted({label for w, label in labels.items() if counts[w] > 1})
    ids = {label: prefix + str(i + 1).encode() for i, label in enumerate(frequent)}
    fallback = prefix + b"0"
    return {w: ids[label] if counts[w] > 1 else fallback for w, label in labels.items()}


def mappings(table):
    previous = b""
    with table.open("rb") as stream:
        for line in stream:
            word, label = line.rstrip(b"\n").split(b"\t")
            if word <= previous or not label:
                raise ValueError("Require distinct, sorted German words and nonempty class labels")
            previous = word
            yield word, label


def emissions(counts, mapping, output):
    groups = Counter()
    types = 0
    for word, label in mappings(mapping):
        if counts[word] <= 0:
            raise ValueError("Class map contains a word absent from German training")
        groups[label] += counts[word]
        types += 1
    if types != len(counts) or groups.total() != counts.total():
        raise ValueError("Class map omitted training word types or tokens")
    entropy_nats = 0.0
    with output.open("wb") as table:
        for word, label in mappings(mapping):
            count, total = counts[word], groups[label]
            table.write(word + b"\t%d\t%d\n" % (count, total))
            entropy_nats -= count * math.log(count / total)
    return {
        "types": types,
        "classes": len(groups),
        "tokens": groups.total(),
        "conditional_entropy_nats_per_word": entropy_nats / groups.total(),
    }


def inventory(text):
    counts = Counter()
    with text.open("rb") as src:
        for line in src:
            counts.update(line.split())
    return counts


def classes(text, lang, method):
    counts = inventory(text)
    words = sorted(counts, key=lambda w: (-counts[w], w))[:CENTERS]
    if method == "morphology":
        top = {w.decode() for w in words[:1024]}
        return counts, {w: category(w.decode(), top).encode() for w in counts}
    if len(words) < LEXICAL + CLUSTERS:
        raise ValueError("Class clustering needs at least 448 distinct unigrams per language")
    if lang == "en":
        assigned = bisect_profiles(
            profiles(text, words)[LEXICAL:], np.array([counts[w] for w in words[LEXICAL:]])
        )
        labels = {w: b"T_" + english_tail(w) for w in counts}
        labels.update({w: b"W_" + w for w in words[:LEXICAL]})
        labels.update(
            {w: b"D_" + str(group).encode() for w, group in zip(words[LEXICAL:], assigned, strict=True)}
        )
        return counts, class_ids(labels, counts, b"E")
    assigned, _ = cluster(profiles(text, words), words, counts)
    labels = {w: category(w.decode(), set()).encode() for w in counts}
    labels.update({w: b"W_" + w for w in words[:LEXICAL]})
    labels.update(
        {w: f"D_{label:03d}".encode() for w, label in zip(words[LEXICAL:], assigned, strict=True)}
    )
    return counts, labels


def write(mapping, path, source, dest, reverse=False):
    if path:
        with path.open("wb") as out:
            for w in sorted(mapping):
                out.write(w + b"\t" + mapping[w] + b"\n")
    with source.open("rb") as src, dest.open("wb") as out:
        for line in src:
            words = line.split()
            if reverse:
                words.reverse()
            out.write(b" ".join(mapping[w] for w in words) + b"\n")


def fit(corpus, models, work, lm, osm):
    target = corpus / "clean.de"
    for method, key in (("morphology", "classes"), ("distributional", "distributional")):
        counts, labels = classes(target, "de", method)
        path = models / key / "german.class.klm"
        listing = path.with_name(path.name + ".classes.tsv")
        train = work / "classes.de"
        write(labels, listing, target, train)
        emissions(counts, listing, models / "within-class" / (method + ".tsv"))
        lm(train, path, 6)
        if method == "morphology":
            write(labels, None, target, train, True)
            lm(train, models / "reverse-word-classes/german.class.klm", 6)
    labels = class_ids(labels, counts, b"D")
    write(labels, models / "class-operations/de.tsv", target, work / "classes.de")
    _, labels = classes(corpus / "clean.en", "en", "distributional")
    write(labels, models / "class-operations/en.tsv", corpus / "clean.en", work / "classes.en")
    osm(
        work / "classes.en",
        work / "classes.de",
        corpus / "aligned.gdfa",
        models / "class-operations/class-operations.klm",
    )
