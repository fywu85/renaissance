"""Run the period Moses MIRA decoder on independent contiguous sentence ranges."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def make_launcher(directory, binary, workers):
    launcher = directory / "local-moses"
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), str(workers), str(binary)])
    launcher.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
    launcher.chmod(0o755)
    return launcher


def merge_candidates(lines, output, offset, size, limit):
    previous = -1
    repetitions = 0
    for line in lines:
        field, separator, rest = line.partition(b" ||| ")
        if not separator or not field.isdigit() or not line.endswith(b"\n"):
            raise ValueError("Malformed Moses candidate row")
        sentence = int(field)
        if sentence == previous + 1 and sentence < size:
            repetitions = 0
            previous = sentence
        elif sentence != previous:
            raise ValueError("Missing or out-of-order Moses sentence ID")
        repetitions += 1
        if repetitions > limit:
            raise ValueError("Moses returned more than the requested number of candidates")
        output.write(str(offset + sentence).encode() + separator + rest)
    if previous != size - 1:
        raise ValueError("Moses omitted candidates for an input sentence")


@contextmanager
def worker_directory(parent, stderr):
    temporary = TemporaryDirectory(prefix=".local-moses-", dir=parent)
    directory = Path(temporary.name)
    try:
        yield directory
    finally:
        try:
            temporary.cleanup()
        except OSError as error:
            if error.errno not in (errno.EBUSY, errno.ENOTEMPTY):
                raise
            # On NFS an open file can be renamed to .nfs* between unlink and rmdir.
            # Finish deleting our own files without advertising a completed search as active.
            retired = directory.with_name(".retired-" + directory.name[1:])
            directory.rename(retired)
            retained = set()

            def open_nfs_file(operation, path, info):
                entry, problem = Path(path), info[1]
                if problem.errno == errno.EBUSY and entry.name.startswith(".nfs"):
                    return
                if operation is os.rmdir and problem.errno == errno.ENOTEMPTY:
                    children = list(entry.iterdir())
                    if not children:
                        entry.rmdir()
                        return
                    if all(child.name.startswith(".nfs") or child in retained for child in children):
                        retained.add(entry)
                        return
                raise problem

            shutil.rmtree(retired, onerror=open_nfs_file)
            if retired.exists():
                stderr.write(f"NFS still holds a worker file open in {retired}\n".encode())


def local_decode(binary, args, workers, stdout, stderr, *, boundaries=None):
    source_arg = args.index("-input-file") + 1
    nbest_arg = args.index("-n-best-list") + 1
    destination = Path(args[nbest_arg]).resolve()
    limit = int(args[nbest_arg + 1])
    with Path(args[source_arg]).open("rb") as stream:
        source = stream.readlines()
    if not source or workers < 1 or limit < 1:
        raise ValueError("The tuning decoder requires input and positive worker and candidate counts")
    workers = min(workers, len(source))
    if boundaries is None:
        boundaries = [i * len(source) // workers for i in range(workers + 1)]
    elif (
        len(boundaries) != workers + 1
        or boundaries[0] != 0
        or boundaries[-1] != len(source)
        or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("The worker ranges must cover each source sentence exactly once in order")
    args = list(args)
    if "-threads" in args:
        args[args.index("-threads") + 1] = "1"
    else:
        args.extend(["-threads", "1"])
    with worker_directory(destination.parent, stderr) as directory:

        def decode(index):
            start, end = boundaries[index : index + 2]
            part = directory / str(index)
            part.mkdir()
            with (part / "source").open("wb") as stream:
                stream.writelines(source[start:end])
            flags = args.copy()
            flags[source_arg], flags[nbest_arg] = str(part / "source"), str(part / "nbest")
            with (part / "one-best").open("wb") as out, (part / "stderr").open("wb") as err:
                status = subprocess.run([binary, *flags], stdout=out, stderr=err).returncode
            return part, start, end - start, status

        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(decode, range(workers)))
        for part, _, _, _ in parts:
            with (part / "stderr").open("rb") as stream:
                shutil.copyfileobj(stream, stderr)
        for _, _, _, status in parts:
            if status:
                return status if status > 0 else 128 - status
        with (
            (directory / "candidates").open("wb") as candidates,
            (directory / "translations").open("wb") as translations,
        ):
            for part, start, size, _ in parts:
                with (part / "nbest").open("rb") as stream:
                    merge_candidates(stream, candidates, start, size, limit)
                with (part / "one-best").open("rb") as stream:
                    count = 0
                    for line in stream:
                        if not line.endswith(b"\n"):
                            raise ValueError("Incomplete Moses translation")
                        translations.write(line)
                        count += 1
                    if count != size:
                        raise ValueError("Moses omitted a one-best translation")
        with (directory / "translations").open("rb") as stream:
            shutil.copyfileobj(stream, stdout)
        stdout.flush()
        os.replace(directory / "candidates", destination)
    return 0


if __name__ == "__main__":
    workers, binary, *args = sys.argv[1:]
    if "-show-weights" in args:
        os.execv(binary, [binary, *args])
    sys.exit(local_decode(binary, args, int(workers), sys.stdout.buffer, sys.stderr.buffer))
