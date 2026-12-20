#!/usr/bin/env bash
# The bilingual evidence uses original word order and its mirror. Optionally fit
# two additional forward models from user-supplied, truecased German text.
set -euo pipefail
if [[ $# != 2 && $# != 5 ]]; then
    echo "Usage: bash fit_lms.sh CLEAN_DE MODEL_DIR [CASE_MODEL SMALL_TRUE_DE NEWS_TRUE_DE]" >&2
    exit 2
fi
bin=${TOOLS:-work/tools}/moses/bin
dest=$2
mkdir -p "$dest"
temp=$(mktemp -d "$dest/.lm.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
fit() {
    local name=$1 type=$2 text=$3
    test ! -e "$dest/$name.klm"
    "$bin/lmplz" -o 5 -S "${LM_MEMORY:-12G}" -T "$temp" --prune 0 0 1 --discount_fallback \
        --text "$text" --arpa "$temp/words.arpa"
    "$bin/build_binary" -S "${LM_MEMORY:-6G}" -T "$temp" "$type" "$temp/words.arpa" "$temp/model"
    mv "$temp/model" "$dest/$name.klm"
    rm "$temp/words.arpa"
}
fit forward trie "$1"
LC_ALL=C perl -lane 'print join(" ", reverse @F)' "$1" > "$temp/reversed"
fit reverse trie "$temp/reversed"
if [[ $# == 5 ]]; then
    test ! -e "$dest/truecase.de"
    cp "$3" "$dest/truecase.de"
    fit small probing "$4"
    fit news probing "$5"
fi
