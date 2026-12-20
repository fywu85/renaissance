"""Reproduce the four published metrics from detokenized German, one segment per line."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.request import urlopen

from sacrebleu.metrics import BLEU, CHRF

ARCHIVE = "https://ufallab.ms.mff.cuni.cz/~popel/replicate-attention-is-all-you-need-bleu.tar.gz"
DIGEST = "b46e9a705a47c54dbe7e72deb8e4e7e08a1161632d41390ec27730d9965ca0c0"
# Raw English, raw German and the released tokenized German, in that order.
SPLITS = {
    "validation": ("wmt13", "newstest2013", 3000,
                   "80b81d23ddfd16724aa21b288b21f29c825c8838807aecbc65fe8a1b313325de",
                   "026f4fd1fe147ece7eb201ef46063482990554d342e05db9480b1258d71d3d4f",
                   "6838f50e56152f419d148527a4443eb329d3d798ca5ead4081679894cbb14c52"),
    "test": ("wmt14/full", "newstest2014", 3003,
             "7294bccf2879a97b3706b95c9595f1459617a8ee7130d5d8581c910e69736971",
             "ae5d110486bc33d7175e9e28c7d0051eb3e5fcd2166dd93371089852c091a20e",
             "695e40541927b094332e21d0459ec8b9fac5a51644887dcd9fe372ca582246cf"),
}
OLD = "02dee4aecfc0b8a38582df591ae94bbfbef72b34"
NEW = "08e782040189e0abb3b43a4ec9245e6179e39eca"
FILES = {
    OLD: {
        "scripts/tokenizer/tokenizer.perl": "b7126131cc3def03977c4cd6b785145dc65b813c56e68cdd1709cb2c7997ba7d",
        "scripts/share/nonbreaking_prefixes/nonbreaking_prefix.de": "caec29277f3cb15748430cdcd41dc341d3d01aab7ef849cda131818b3e52df83",
        "scripts/tokenizer/replace-unicode-punctuation.perl": "9d9be51bd388240d7e4fefca81d29461149ed06124355553010e678a762d21a1",
        "scripts/generic/multi-bleu.perl": "a94489593499db1b7670fd41388b620020ac7876417315a92f2586d21f5d02f5"
    },
    NEW: {
        "scripts/tokenizer/tokenizer.perl": "631dd7cf710d27a14b0801f8f43b37099a52d574a3a488b36a40bec9b1e8caeb",
        "scripts/share/nonbreaking_prefixes/nonbreaking_prefix.de": "caec29277f3cb15748430cdcd41dc341d3d01aab7ef849cda131818b3e52df83",
    },
}
DASH = r"s{(\S)-(\S)}{$1 ##AT##-##AT## $2}g"


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch, expected {digest}")
    return data


def cached(path, digest, fetch):
    if not path.is_file():
        data = checked(fetch(), digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return checked(path.read_bytes(), digest)


def download(url):
    with urlopen(url, timeout=60) as response:
        return response.read(2_000_000)


def scripts(root, revision):
    for name, digest in FILES[revision].items():
        url = f"https://raw.githubusercontent.com/moses-smt/mosesdecoder/{revision}/{name}"
        cached(root / revision / name, digest, lambda url=url: download(url))
    return root / revision / "scripts"


EN_PREFIX = "scripts/share/nonbreaking_prefixes/nonbreaking_prefix.en"
EN_SHA = "82ed99e34cd69b449f150d17b369041604861d1b9b2a7932794d1269785596ad"


def english_tokenizer(cache):
    folder = scripts(cache, OLD)
    url = f"https://raw.githubusercontent.com/moses-smt/mosesdecoder/{OLD}/{EN_PREFIX}"
    cached(cache / OLD / EN_PREFIX, EN_SHA, lambda: download(url))
    return folder / "tokenizer/tokenizer.perl"


def segments(data):
    if not data or not data.endswith(b"\n") or b"\r" in data:
        raise ValueError("Expected UTF-8 text with LF line endings and a final newline")
    return data[:-1].decode("utf-8").split("\n")


def tokenize(data, root, revision=OLD):
    tools = scripts(root, revision) / "tokenizer"
    if revision == OLD:
        data = subprocess.check_output(
            ["perl", tools / "replace-unicode-punctuation.perl", "-l", "de"], input=data)
    data = subprocess.check_output(["perl", tools / "tokenizer.perl", "-q", "-l", "de"], input=data)
    return subprocess.check_output(["perl", "-ple", DASH], input=data)


def raw(root, split, language):
    corpus, name, _, source, target, _ = SPLITS[split]
    side, digest = ("src", source) if language == "en" else ("ref", target)
    path = root / f"{name}.{language}"
    cached(path, digest, lambda: subprocess.check_output(
        [sys.executable, "-m", "sacrebleu", "-t", corpus, "-l", "en-de", "--echo", side]))
    return path


def released(root, split):
    _, name, _, _, _, digest = SPLITS[split]
    path = root / f"{name}.tok.de.atat"

    def extract():
        data = checked(download(ARCHIVE), DIGEST)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            member = archive.getmember(path.name)
            if not member.isfile():
                raise ValueError("Expected an ordinary reference file")
            return archive.extractfile(member).read()

    cached(path, digest, extract)
    return path


def metric(scorer, predictions, references):
    hyp, ref = segments(predictions), segments(references)
    if len(hyp) != len(ref) or not any(s.strip() for s in ref):
        raise ValueError("Mismatched segment counts or empty reference")
    value = scorer.corpus_score(hyp, [ref]).score
    return {"score": value, "signature": str(scorer.get_signature())}


def token_bleu(predictions, references):
    return metric(BLEU(tokenize="none", smooth_method="none", force=True), predictions, references)


def evaluate(hyp, root, split, final_eval=False):
    guard(split, final_eval)
    n = SPLITS[split][2]
    lines = segments(hyp)
    if len(lines) != n:
        raise ValueError(f"Expected {n} hypotheses")
    if not any(line.strip() for line in lines):
        raise ValueError("All hypotheses are blank")
    # Hash the fixed hypothesis before opening either reference.
    result = dict(split=split, segments=n, sha256=hashlib.sha256(hyp).hexdigest())
    prior = released(root, split)
    prepared = tokenize(hyp, root)
    result["t2t"] = token_bleu(prepared, prior.read_bytes())
    script = root / OLD / "scripts/generic/multi-bleu.perl"
    buf = subprocess.check_output(["perl", script, prior], input=prepared)
    match = re.search(rb"BLEU = ([0-9.]+),", buf)
    if not match or abs(float(match[1]) - result["t2t"]["score"]) > 0.00501:
        raise ValueError("Moses multi-bleu cross-check failed")
    ref = raw(root, split, "de").read_bytes()
    result["sacrebleu"] = metric(BLEU(tokenize="13a"), hyp, ref)
    result["chrf2"] = metric(CHRF(beta=2), hyp, ref)
    result["fairseq"] = token_bleu(tokenize(hyp, root, NEW), tokenize(ref, root, NEW))
    return result


def guard(split, final_eval):
    if (split == "test") != final_eval:
        raise ValueError("Use --final-eval for the 2014 test only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["source", "score"])
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--hyp", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("work/scorer"))
    parser.add_argument("--final-eval", action="store_true")
    args = parser.parse_args()
    guard(args.split, args.final_eval)
    if args.action == "source":
        print(raw(args.cache, args.split, "en"))
    elif not args.hyp:
        parser.error("score requires --hyp")
    else:
        print(json.dumps(evaluate(args.hyp.read_bytes(), args.cache, args.split, args.final_eval),
                         indent=2, sort_keys=True))
