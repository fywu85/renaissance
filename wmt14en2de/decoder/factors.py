"""Construct the surface, class, POS and inflection factors for period Moses."""

from contextlib import ExitStack
from html import unescape
from itertools import islice
from pathlib import Path
import subprocess
import tarfile

from corpus import check
from decoder.factored import tags

PROGRAM = "a7389d72da412ff3a15e92f8a6069d2072cfb22c84c7bdd48e8be732d108ce19"
GRAMMAR = "93cafd613917a85aa4aba45fe4c33f32ce6deea3fcf81e2a9aa9e7adb17c93a7"


def install_mxpost(archive, period):
    """Use the author's release locally. Read only the files needed by TestTagger."""
    check(archive, "60792736f350ccc35f8ef14c747b347e61913b8aca0e81340cf0764520941c08")
    names = (
        "model.info",
        "model.param",
        "tag.voc",
        "tagdict",
        "tagfeatures.contexts",
        "tagfeatures.fmap",
        "word.voc",
    )
    dest = period / "mxpost"
    (dest / "tagger.project").mkdir(parents=True)
    with tarfile.open(archive) as src:
        for key in ["mxpost.jar", *("tagger.project/" + name for name in names)]:
            (dest / key).write_bytes(src.extractfile(key).read())


def install_lopar(program, grammar, period):
    check(program, PROGRAM)
    check(grammar, GRAMMAR)
    folder = period / "lopar"
    folder.mkdir(parents=True)
    with tarfile.open(program) as src:
        (member,) = (m for m in src if m.isfile() and Path(m.name).name == "lopar")
        binary = folder / "lopar-3.0"
        binary.write_bytes(src.extractfile(member).read())
        binary.chmod(0o500)
    with tarfile.open(grammar) as src:
        for suffix in ("OC", "oc", "gram", "lex", "start"):
            name = "chunker." + suffix
            (folder / name).write_bytes(src.extractfile(name).read())


def parser_words(words):
    # The released lexicon is Latin-1. Retain token positions for other Unicode code points.
    result = []
    for original in words:
        text = unescape(original)
        if not text or any(c.isspace() for c in text):
            text = original
        if text in ("<s>", "</s>"):
            text = text.replace("<", "&lt;").replace(">", "&gt;")
        result.append(text.encode("latin-1", "xmlcharrefreplace"))
    return result


def parse_batch(sentences, viterbi, *, directory):
    encoded = [parser_words(words) for words in sentences]
    source = b"".join(b"<s>\n" + b"\n".join(words) + b"\n</s>\n\n" for words in encoded)
    folder = directory
    args = [folder / "lopar-3.0", "-in", folder / "chunker", "-stems", "-quiet", "-tagging"]
    if viterbi:
        args.append("-viterbi")
    output = subprocess.run(args, input=source, capture_output=True, check=True).stdout
    groups = output.rstrip(b"\n").split(b"\n\n")
    results = []
    for words, group in zip(encoded, groups, strict=True):
        rows = [line.split(b"\t") for line in group.split(b"\n")]
        if any(len(row) != 3 for row in rows) or [row[0] for row in rows] != [b"<s>", *words, b"</s>"]:
            raise ValueError(
                "The German grammar must return each input word and both sentence boundaries in order"
            )
        results.append([row[1].decode("latin-1").casefold() for row in rows[1:-1]])
    return results


def read_map(path):
    mapping = {}
    with path.open("rb") as stream:
        for line in stream:
            word, number = line.rstrip(b"\n").split(b"\t")
            if word in mapping or not number.isdigit():
                raise ValueError("Expected one integer mkcls identifier per training word")
            mapping[word] = number
    return mapping


def annotate(period, corpus, classes, work, news_start):
    with ExitStack() as stack:
        src = [
            stack.enter_context((corpus / name).open("rb"))
            for name in ("clean.en", "clean.de", "cased.de")
        ]
        output = {
            name: stack.enter_context((work / name).open("wb"))
            for name in (
                "bitext.en",
                "bitext.de",
                "classes.en",
                "classes.de",
                "operations.en",
                "operations.de",
                "pos.de",
                "inflection.de",
            )
        }
        en, de = (read_map(classes / (lang + ".vcb.classes")) for lang in ("en", "de"))
        rows = zip(*src, strict=True)
        position = 0
        while batch := list(islice(rows, 512)):
            english, german, cased = zip(*batch)
            labels = tags(period, b"".join(english))
            target = parse_batch(
                [row.decode().split() for row in cased], False, directory=period / "lopar"
            )
            for s, t, source_pos, joint in zip(english, german, labels, target, strict=True):
                src_words, tgt_words = s.split(), t.split()
                src_class = [en[w] for w in src_words]
                tgt_class = [de[w] for w in tgt_words]
                fields = [v.encode().partition(b".") for v in joint]
                pos = [v[0] for v in fields]
                inflection = [v[2] or b"-" for v in fields]
                source = [
                    b"|".join((w, b"E" + c, tag))
                    for w, c, tag in zip(src_words, src_class, source_pos, strict=True)
                ]
                target_line = [
                    b"|".join((w, b"D" + c, p, f))
                    for w, c, p, f in zip(tgt_words, tgt_class, pos, inflection, strict=True)
                ]
                pairs = {
                    "bitext.en": source,
                    "bitext.de": target_line,
                    "classes.en": src_class,
                    "classes.de": tgt_class,
                    "operations.en": source_pos,
                    "operations.de": inflection,
                }
                if position >= news_start:
                    pairs.update({"pos.de": pos, "inflection.de": inflection})
                for key, words in pairs.items():
                    output[key].write(b" ".join(words) + b"\n")
                position += 1
    if position <= news_start:
        raise ValueError("Missing News Commentary in-domain training pairs")
    return position


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mxpost", type=Path, metavar="JMX")
    p.add_argument("--lopar", type=Path, nargs=2, metavar=("PROGRAM", "GRAMMAR"))
    p.add_argument("--period", type=Path, default=Path("work/tools/period"))
    a = p.parse_args()
    if not (a.mxpost or a.lopar):
        p.error("Supply --mxpost, --lopar or both")
    if a.mxpost:
        install_mxpost(a.mxpost, a.period)
    if a.lopar:
        install_lopar(*a.lopar, a.period)
