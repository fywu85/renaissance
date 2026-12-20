#!/usr/bin/env bash
# Build unmodified, pinned upstream tools in the specified installation directory.
set -euo pipefail
dest=$(realpath -m "$1")
shift
mkdir -p "$dest"
cd "$dest"
jobs=${JOBS:-4}

checkout() {
    local project=$1 directory=$2 revision=$3
    if [[ ! -d "$directory/.git" ]]; then
        git init -q "$directory"
    fi
    if ! git -C "$directory" rev-parse --verify -q HEAD >/dev/null; then
        git -C "$directory" fetch -q --depth 1 "https://github.com/$project.git" "$revision"
        git -C "$directory" checkout -q --detach FETCH_HEAD
    fi
    test "$(git -C "$directory" rev-parse HEAD)" = "$revision"
}
checkout clab/fast_align align cab1e9aac8d3bb02ff5ae58218d8d225a039fa11
checkout moses-smt/mosesdecoder moses 08e782040189e0abb3b43a4ec9245e6179e39eca
cmake -S align -B align/build
cmake --build align/build -j "$jobs"
cd moses
./bjam -q -j"$jobs" --with-cmph="${CMPH_ROOT:-/usr}" --no-xmlrpc-c --without-tcmalloc \
    --filter-warnings "$@"
for tool in moses lmplz build_binary processPhraseTableMin processLexicalTableMin extract score; do
    test -x "bin/$tool"
done
