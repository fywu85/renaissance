"""Verify training archives locally or obtain selected originals from the WMT providers."""

import argparse
from pathlib import Path
import subprocess

from corpus import ARCHIVES, check
from domain_extra import ARCHIVES as YEARS, SUPPLEMENT
from domain_text import RELEASE
from earlier import DIGEST
from news_models import HISTORY

STATMT = "https://www.statmt.org/"
WMT14 = STATMT + "wmt14/"
WMT16 = "https://data.statmt.org/wmt16/translation-task/"
GROUPS = ("evidence", "earlier", "period", "news")


def catalog():
    yield "evidence", ARCHIVES[0][0], STATMT + "europarl/v7/de-en.tgz", ARCHIVES[0][2]
    yield "evidence", ARCHIVES[1][0], STATMT + "wmt13/training-parallel-commoncrawl.tgz", ARCHIVES[1][2]
    yield "evidence", ARCHIVES[2][0], WMT16 + "training-parallel-nc-v11.tgz", ARCHIVES[2][2]
    yield "earlier", "dev.tgz", WMT14 + "dev.tgz", DIGEST
    for archive, _, digest in [RELEASE[0], RELEASE[2]]:
        source = STATMT + "wmt13/" if archive == RELEASE[0][0] else WMT14
        yield "period", archive, source + archive, digest
    yield "news", "dev16.tgz", WMT16 + "dev.tgz", HISTORY
    for name, (archive, digest) in SUPPLEMENT.items():
        source = WMT14 + ("training-monolingual-europarl-v7/" if name == "europarl" else "")
        yield "news", archive, source + archive, digest
    for year, digest in YEARS.items():
        archive = f"news.{year}.de.shuffled.gz"
        yield "news", archive, WMT14 + "training-monolingual-news-crawl/" + archive, digest


def obtain(path, url, digest, download):
    if path.exists():
        check(path, digest)
    elif download:
        partial = path.with_name(path.name + ".part")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", "--continue-at", "-", "--output", partial, url], check=True
        )
        check(partial, digest)
        partial.rename(path)
    else:
        raise FileNotFoundError(f"Provide {path} from {url} or use --download")
    print("Verified", path.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("groups", nargs="+", choices=GROUPS)
    p.add_argument(
        "--download", action="store_true", help="Retrieve missing files under the providers' terms"
    )
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    for group, name, url, digest in catalog():
        if group in a.groups:
            obtain(a.folder / name, url, digest, a.download)
