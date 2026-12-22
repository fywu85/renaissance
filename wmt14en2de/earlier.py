"""Select the earlier English and German news shared by all five ranked searches."""

import argparse
import html
import re
import tarfile
from pathlib import Path

from corpus import check
from evaluate import tokenize

DIGEST = "cda0f85309e8ea4c9c2bc142cd795fb2771a5939ed5b4527b525dae05fa0c145"
ROWS = {2008: 2051, 2009: 2525, 2010: 2489, 2011: 3003, 2012: 3003}
# Zero-based IDs in the concatenated training archive with no shared five-list record.
UNPAIRED = {1992, 5260, 6498, 6542, 8315, 8413}


def records(data):
    rows = {}
    for header, body in re.findall(r"<doc\s+([^>]+)>(.*?)</doc>", data.decode(), re.I | re.S):
        doc = re.search(r'\bdocid="([^"]+)"', header, re.I)[1]
        language = re.search(r'\boriglang="([^"]+)"', header, re.I)
        for num, text in re.findall(r'<seg\s+id="(\d+)">\s*(.*?)\s*</seg>', body, re.I | re.S):
            key = doc, int(num)
            if key in rows:
                raise ValueError("Duplicate training segment")
            rows[key] = (language[1] if language else None, " ".join(html.unescape(text).split()))
    return rows


def extract(archive, dest, cache):
    check(archive, DIGEST)
    english, german = [], []
    positions = []
    full_en, full_de = [], []
    position = 0
    with tarfile.open(archive, "r:gz") as tar:
        for year, expected in ROWS.items():
            stem = "dev/" + ("news-test" if year == 2008 else "newstest") + str(year)
            en, de = [
                records(tar.extractfile(stem + suffix).read())
                for suffix in ("-src.en.sgm", "-ref.de.sgm")
            ]
            if list(en) != list(de) or len(en) != expected:
                raise ValueError("Inconsistent training segment IDs")
            for key, (lang, text) in en.items():
                full_en.append(text)
                full_de.append(de[key][1])
                if lang in ("en", "de") and position not in UNPAIRED:
                    positions.append(position)
                    english.append(text)
                    german.append(de[key][1])
                position += 1
    if len(english) != 4851:
        raise ValueError("Wrong earlier news population")
    dest.mkdir(parents=True)
    for name, rows in (("tune.en", full_en), ("tune.de", full_de)):
        (dest / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    (dest / "indices.txt").write_text("".join(f"{i}\n" for i in positions))
    (dest / "input.en").write_text("\n".join(english) + "\n", encoding="utf-8")
    answers = ("\n".join(german) + "\n").encode()
    (dest / "answers.de").write_bytes(answers)
    (dest / "answers.tok.de").write_bytes(tokenize(answers, cache))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="The organizers' WMT14 dev.tgz")
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    args = p.parse_args()
    extract(args.archive, args.output, args.cache)
