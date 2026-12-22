"""Download and verify one Renaissance checkpoint without a training checkout."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

REPOSITORY = "fywu85/renaissance"
MANIFESTS = Path(__file__).resolve().parent / "checkpoints"
BLOCK = 4 * 1024**2


def destination(root, name):
    path = root / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or not path.resolve().is_relative_to(root)
    ):
        raise ValueError(f"Unsafe checkpoint path {name!r}")
    return path


def checksum(stream, size):
    digest = hashlib.sha256()
    while size:
        buf = stream.read(min(BLOCK, size))
        if not buf:
            raise EOFError("Incomplete data")
        digest.update(buf)
        size -= len(buf)
    return digest.hexdigest()


def verified(path, size, digest):
    if not path.exists():
        return False
    if path.is_file() and path.stat().st_size == size:
        with path.open("rb") as src:
            if checksum(src, size) == digest:
                return True
    raise ValueError(
        f"Size or SHA-256 mismatch for {path}. Move it aside before retrying."
    )


def retrieve(name, asset_id, target, tag, gh):
    with target.open("wb") as stream:
        if gh:
            subprocess.run(
                [
                    "gh",
                    "api",
                    "--hostname",
                    "github.com",
                    "-H",
                    "Accept: application/octet-stream",
                    f"repos/{REPOSITORY}/releases/assets/{int(asset_id)}",
                ],
                stdout=stream,
                check=True,
            )
        else:
            url = f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}"
            with urlopen(url, timeout=180) as response:
                shutil.copyfileobj(response, stream, BLOCK)


def fetch(asset, target, tag, gh):
    """Retry just the interrupted part. Never retry a bad content digest."""
    name, size, digest, asset_id = asset
    print(f"Fetching {name} ({size:,} bytes)", flush=True)
    for attempt in range(3):
        try:
            retrieve(name, asset_id, target, tag, gh)
            if target.stat().st_size < size:
                raise ConnectionError(f"Short download of {name}")
            break
        except (
            URLError,
            TimeoutError,
            ConnectionError,
            IncompleteRead,
            subprocess.CalledProcessError,
        ) as exc:
            transient = (408, 429, 500, 502, 503, 504)
            if isinstance(exc, HTTPError) and exc.code not in transient:
                raise
            if attempt == 2:
                raise
            print(f"Retrying {name} after {type(exc).__name__}", flush=True)
            time.sleep(2 ** (attempt + 1))
    verified(target, size, digest)


def archive(root, entry, download, work):
    """Only install regular files from the checked inventory, with fresh permissions."""
    paths = {k: destination(root, k) for k in entry["files"]}
    needed = {k for k in paths if not verified(paths[k], *entry["files"][k])}
    if not needed:
        return
    if download is None:
        raise FileNotFoundError(paths[min(needed)])
    package = work / "package.tar"
    download(entry["tar"], package)
    with tarfile.open(package, "r:") as tar:
        pending = set(paths)
        for member in tar:
            k = member.name
            if (
                not member.isfile()
                or k not in pending
                or member.size != entry["files"][k][0]
            ):
                raise ValueError(f"Unexpected archive member {k!r}")
            pending.remove(k)
            if k in needed:
                temp = work / "file"
                with tar.extractfile(member) as source, temp.open("wb") as out:
                    shutil.copyfileobj(source, out, BLOCK)
                verified(temp, *entry["files"][k])
                paths[k].parent.mkdir(parents=True, exist_ok=True)
                temp.replace(paths[k])
        if pending:
            raise ValueError(f"Missing archive member {min(pending)!r}")


def assemble(root, entry, download, work):
    path = destination(root, entry["path"])
    if verified(path, entry["size"], entry["sha256"]):
        return
    if download is None:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    if partial.is_symlink() or (partial.exists() and partial.stat().st_nlink > 1):
        raise ValueError(f"Unexpected link {partial}")
    # Keep only a verified prefix across runs. Recheck it after interruptions.
    with partial.open("a+b") as out:
        length = out.tell()
        out.seek(0)
        for asset in entry["parts"]:
            _, size, digest, _ = asset
            offset = out.tell()
            if length >= offset + size and checksum(out, size) == digest:
                continue
            out.seek(offset)
            out.truncate()
            length = offset
            piece = work / "piece"
            download(asset, piece)
            with piece.open("rb") as src:
                shutil.copyfileobj(src, out, BLOCK)
        out.truncate()
    verified(partial, entry["size"], entry["sha256"])
    partial.replace(path)


def install(root, entries, download, jobs):
    def process(entry):
        worker = archive if "tar" in entry else assemble
        with TemporaryDirectory(dir=root) if download else nullcontext(root) as work:
            worker(root, entry, download, Path(work))

    with ThreadPoolExecutor(jobs) as pool:
        tasks = [pool.submit(process, entry) for entry in entries]
        try:
            for task in as_completed(tasks):
                task.result()
        finally:
            for task in tasks:
                task.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundle", choices=sorted(p.stem for p in MANIFESTS.glob("*.json"))
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--jobs", type=int, default=2, help="parallel files (default 2)"
    )
    parser.add_argument(
        "--verify", action="store_true", help="check existing files offline"
    )
    parser.add_argument(
        "--gh",
        action="store_true",
        help="use an authenticated GitHub CLI for private access",
    )
    args = parser.parse_args()
    manifest = json.loads((MANIFESTS / f"{args.bundle}.json").read_text())
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.directory.resolve()
    if not args.verify:
        root.mkdir(parents=True, exist_ok=True)

    def download(asset, target):
        fetch(asset, target, manifest["tag"], args.gh)

    install(root, manifest["entries"], None if args.verify else download, args.jobs)
    print(f"Verified {args.bundle} in {root}")


if __name__ == "__main__":
    main()
