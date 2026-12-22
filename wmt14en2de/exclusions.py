"""Recover the German overlap filter inputs locally. No scoring or text output."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen

from evaluate import cached
from news_models import RESERVED

PUBLIC = {
    "wmt13": "newstest2013.de",
    "wmt14": "wmt14.de",
    "wmt14/full": "wmt14_full.de",
    "wmt15": "wmt15.de",
}
REVISION = "fd7405c06494bc66a57b25f55d217a72f96e60dc"


def filtered(records):
    for raw in records:
        item = json.loads(raw)
        if type(item["is_bad_source"]) is not bool:
            raise ValueError("Missing source-quality flag")
        if not item["is_bad_source"]:
            yield re.sub(r"\r\n|[\r\n]", " ", item["target"]) + "\n"


def modern():
    url = f"https://huggingface.co/datasets/google/wmt24pp/resolve/{REVISION}/en-de_DE.jsonl"
    with urlopen(url, timeout=120) as stream:
        return "".join(filtered(stream)).encode("utf-8")


def recover(output):
    def fetch(dataset):
        return subprocess.check_output(
            [sys.executable, "-m", "sacrebleu", "-t", dataset, "-l", "en-de", "--echo", "ref"]
        )

    for key, name in PUBLIC.items():
        cached(output / name, RESERVED[name], lambda key=key: fetch(key))
    cached(output / "wmt24pp.de", RESERVED["wmt24pp.de"], modern)
    print("Verified all five exclusion inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--exclude-overlap",
        action="store_true",
        required=True,
        help="Fetch protected text for duplicate rejection only",
    )
    recover(p.parse_args().output)
