"""Recover the nine public German streams for the period word and class models."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from corpus import check
from domain_text import ENV
from evaluate import OLD, scripts
from news_models import fingerprint, windows, protected

ARCHIVES = {
    "2007": "2a48d779b69f21614d671f6b5c63dea83fee1efa6ff960d11103991293ae2dab",
    "2008": "191507a1d23c0d6e10b1d3f4e14e8654e7e5db642d11ec86849f01294100a56e",
    "2009": "a66eeeea449402f43d8c8e896425b381cb6ff8c347e6c2884371af8619429672",
    "2010": "01dcd00d3786208251800fd03fe6993662c35889fbced3187f6566bee0b18750",
    "2011": "d17a300cbdeebd9e9fe67bf7078d988c1250d97598f5f739168b8a1e2a07110f",
    "2012": "e575f20a0740cafad9661196c8eea45b76ab94070721399eec7e4423c0d51d91",
    "2013": "be6b5ffaa052ebf5a541a1f3eaf0b7d154e8f87db89f29fa788f7efdfcdc6512",
}
SUPPLEMENT = {
    "europarl": (
        "europarl-v7.de.gz",
        "29d026909733af998863263f38e769482bf502e6cb83e93f1471046f8e1e461f",
    ),
    "news-commentary": (
        "training-monolingual-nc-v9.tgz",
        "7db5616be82d0130dedf91199652dd9aa2d5d3c31602e17c0bcba41dc76f0219",
    ),
}


def filters(history, reserved, tuning, cache, work):
    tok = scripts(cache, OLD) / "tokenizer/tokenizer.perl"
    blocked, whole = protected(history, reserved, tok, work)
    for sentence in tuning.read_text().splitlines():
        whole.add(fingerprint(sentence))
        blocked.update(windows(sentence))
    whole = {v[:16] for v in whole}
    full = hashlib.sha256(b"".join(sorted(whole))).hexdigest()
    phrases = hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in sorted(blocked))).hexdigest()
    if (
        full != "2617ed28339a3bb01bb649a04e023b3aef85f42f9a5f2d6c6281967c16d97b53"
        or phrases != "19bbbf83595e3b21bec7a50afb4b641e0db7610613adc0f44217cc31ccaf4913"
    ):
        raise ValueError("Protected training-overlap population differs from the recorded run")
    return blocked, whole


@contextmanager
def source(path, domain):
    if domain == "news-commentary":
        # This is the member name in the WMT14 v9 monolingual archive.
        with tarfile.open(path) as f, f.extractfile("training/news-commentary-v8.de") as rows:
            yield (piece for row in rows for piece in row.splitlines())
    else:
        with gzip.open(path) as rows:
            yield rows


def tokenize(before, after, period, model):
    with before.open("rb") as inp, after.open("wb") as out:
        tok = period / "scripts/tokenizer/tokenizer.perl"
        with subprocess.Popen(
            ["perl", tok, "-a", "-q", "-l", "de"], stdin=inp, stdout=subprocess.PIPE, env=ENV
        ) as child:
            subprocess.run(
                ["perl", period / "scripts/recaser/truecase.perl", "--model", model],
                stdin=child.stdout,
                stdout=out,
                check=True,
                env=ENV,
            )
            child.stdout.close()
            if child.wait():
                raise RuntimeError("Moses news tokenization failed")


def screen(a, work, domain, blocked, whole, seen, parallel):
    extra = domain in SUPPLEMENT
    if extra:
        filename, digest = SUPPLEMENT[domain]
    else:
        filename, digest = f"news.{domain}.de.shuffled.gz", ARCHIVES[domain]
    data = a.archives / filename
    check(data, digest)
    raw = work / "uncased"
    with source(data, domain) as inp, raw.open("wb") as out:
        for line in inp:
            try:
                s = line.decode("utf-8")
            except UnicodeDecodeError:
                if extra:
                    raise
                continue
            s = s.strip() if extra else s.rstrip("\r\n")
            if (
                not s.strip()
                or "\0" in s
                or fingerprint(s)[:16] in whole
                or not blocked.isdisjoint(windows(s))
            ):
                continue
            out.write(s.encode() + b"\n")
    text = work / "preprocessed"
    tokenize(raw, text, a.period, a.domains / "truecase.de")
    raw.unlink()
    result = work / "final"
    with text.open(encoding="utf-8") as lines, result.open("wb") as out:
        for row in lines:
            s = row.strip()
            k = fingerprint(s)[:16]
            if not s or k in parallel or k in seen or k in whole or not blocked.isdisjoint(windows(s)):
                continue
            seen.add(k)
            out.write(s.encode() + b"\n")
    text.unlink()
    name = domain + "-extra.de" if extra else f"news-{domain}.de"
    check(result, json.loads(Path(__file__).with_name("reference.json").read_bytes())["domains"][name])
    result.replace(a.domains / name)
    print("Verified", name, flush=True)


def build(a):
    with TemporaryDirectory(dir=a.domains) as tmp:
        work = Path(tmp)
        protected_text = filters(a.history, a.reserved, a.tuning, a.cache, work)
        if a.only == "filters":
            return
        if a.only in ("all", "supplements"):
            with (a.domains / "clean.de").open(encoding="utf-8") as text:
                parallel = {fingerprint(row)[:16] for row in text}
            accepted = set()
            for key in SUPPLEMENT:
                screen(a, work, key, *protected_text, accepted, parallel)
            del parallel, accepted
        for year in ARCHIVES:
            if a.only in ("all", year):
                screen(a, work, year, *protected_text, set(), set())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("domains", type=Path)
    p.add_argument("tuning", type=Path, help="13,071 earlier German sentences for exclusions")
    p.add_argument("history", type=Path, help="WMT16 organizer archive for overlap checks")
    p.add_argument("reserved", type=Path, help="German files used only for overlap exclusions")
    p.add_argument("--period", type=Path, default=Path("work/tools/period"))
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--only", choices=["all", "supplements", "filters", *ARCHIVES], default="all")
    build(p.parse_args())
