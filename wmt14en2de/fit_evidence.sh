#!/usr/bin/env bash
# Fit the bilingual measurements from tokenized bitext and English-to-German links.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash fit_evidence.sh CORPUS_PREFIX ALIGNMENTS MODEL_DIR" >&2
    exit 2
fi
export LC_ALL=C
bin=${NATIVE:-work/native}
prefix=$1
links=$2
output=$3
jobs=${JOBS:-8}
rows=$(wc -l < "$prefix.en")
test "$rows" -gt 0
test "$rows" -eq "$(wc -l < "$prefix.de")"
test "$rows" -eq "$(wc -l < "$links")"
mkdir -p "$(dirname "$output")"
if [[ -e "$output" || -L "$output" ]]; then
    echo "Choose a new model directory. $output already exists." >&2
    exit 2
fi
temp=$(mktemp -d "$(dirname "$output")/.training.XXXXXXXX")
trap 'wait; rm -rf -- "$temp"' EXIT
dest=$temp/models
mkdir -p "$dest"/{bitext,projection,lexical,forward,channel,matching,branches,blocks,inversions}
b=$dest/bitext
p=$dest/projection
lex=$dest/lexical
# Set PARALLEL_FITS=1 on a large-memory host. JOBS applies to each concurrent task.
pids=()
launch() {
    if [[ ${PARALLEL_FITS:-0} == 1 ]]; then
        "$@" &
        pids+=("$!")
    else
        "$@"
    fi
}
join_all() {
    local pid failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    pids=()
    return "$failed"
}
contexts() {
    "$bin/catalog" "$p/targets" "$b" "$dest/branches" "$rows" 4 "$jobs" &&
        "$bin/continuations" "$b" "$dest/branches" "$dest/branches" "$jobs"
}
direct() {
    "$bin/examples" "$p" "$lex" "$links" "$temp/direct" "$jobs" &&
        "$bin/estimate" "$p/sources" "$lex" "$temp/direct" "$dest/forward" "$jobs"
}

for lang in en de; do
    launch "$bin/index" "$lang" "$prefix.$lang" "$b" "$rows" "$jobs" v1
done
join_all
"$bin/extract" "$b" "$prefix" "$p"
"$bin/dictionary" "$p" "$links" "$lex" "$jobs"
launch direct
launch contexts
launch "$bin/table" "$p" "$links" "$dest/blocks" "$jobs"
launch "$bin/orientation" "$p" "$links" "$dest/inversions" "$jobs"
launch "$bin/priors" "$p" "$lex" "$links" "$dest/matching"

# Reverse both the word links and the order of the sorted joint counts.
rev=$dest/channel
ln -s "$(realpath "$p/targets")" "$temp/sources"
ln -s "$(realpath "$p/sources")" "$temp/targets"
ln -s "$(realpath "$lex/de")" "$temp/en"
"${PYTHON:-python}" - "$lex/joint" "$rev/joint" <<'PY'
import sys
import numpy as np
counts = np.fromfile(sys.argv[1], np.uint32).reshape(-1, 3)
counts[np.argsort(counts[:, 1], kind="stable")][:, [1, 0, 2]].tofile(sys.argv[2])
PY
ln -s "$(realpath "$rev/joint")" "$temp/joint"
perl -pe 's/([0-9]+)-([0-9]+)/$2-$1/g' "$links" > "$temp/flipped"
"$bin/examples" "$temp" "$temp" "$temp/flipped" "$temp/examples" "$jobs"
"$bin/estimate" "$temp/sources" "$temp" "$temp/examples" "$rev" "$jobs"
join_all
mv -T -- "$dest" "$output"
