#!/usr/bin/env bash
# Recreate the sentence indexes omitted from the download. Keep fitted weights read-only.
set -euo pipefail
export LC_ALL=C
if [[ $# != 3 ]]; then
    echo 'Usage: bash restore_evidence.sh CHECKPOINT BITEXT MODEL_DIR' >&2
    exit 2
fi
root=$(realpath "$1")/decoders
bitext=$(realpath "$2")
models=$3
bin=${NATIVE:-work/native}
jobs=${JOBS:-6}
python verify.py bitext "$bitext"
mkdir -p "$(dirname "$models")"
mkdir "$models"
mkdir "$models"/{projection,branches,bitext}
for file in "$root"/evidence/* "$root"/evidence/branches/*; do
    if [[ $file != "$root/evidence/branches" ]]; then
        ln -s "$file" "$models/${file#"$root/evidence/"}"
    fi
done
ln -s "$root/factored/parallel-German.klm" "$models/news.klm"
ln -s "$root/factored/truecase.de" "$models/truecase.de"
rows=$(wc -l < "$bitext/clean.en")
for lang in en de; do
    "$bin/index" "$lang" "$bitext/clean.$lang" "$models/bitext" "$rows" "$jobs" v1
done
"$bin/extract" "$models/bitext" "$bitext/clean" "$models/projection"
"$bin/catalog" "$models/projection/targets" "$models/bitext" "$models/branches" "$rows" 4 "$jobs"
python verify.py models "$models"
