#!/usr/bin/env bash
# Training and classical n-best generation. Use paths without whitespace for Moses.
set -euo pipefail
export PERL_HASH_SEED=0 PERL_PERTURB_KEYS=0 LC_ALL=C OMP_NUM_THREADS=1
tools=$(realpath "${TOOLS:-work/tools}")
scripts=$tools/moses/scripts
bin=$tools/moses/bin
align=$tools/align/build
jobs=${JOBS:-4}
[[ $# = 4 || ( $# = 3 && $1 = train ) ]] || {
    echo "Usage: bash moses.sh train MODEL BITEXT_PREFIX [EXTRA_GERMAN] | decode MODEL SOURCE LIST_PREFIX" >&2
    exit 2
}
action=$1
model=$(realpath -m "$2")

tokenize() {
    perl "$scripts/tokenizer/normalize-punctuation.perl" -l "$1" |
        perl "$scripts/tokenizer/tokenizer.perl" -q -threads "$jobs" -l "$1"
}

truecase() {
    perl "$scripts/recaser/truecase.perl" --model "$model/case.$1"
}

case "$action" in
train)
    prefix=$(realpath -m "$3")
    if [[ $# = 4 ]]; then extra=$(realpath "$4"); fi
    mkdir -p "$(dirname "$model")"
    mkdir "$model"
    cd "$model"
    export TMPDIR=$model/tmp
    mkdir tmp model
    for lang in en de; do
        tokenize "$lang" < "$prefix.$lang" > "tmp/tok.$lang"
        perl "$scripts/recaser/train-truecaser.perl" --model "case.$lang" --corpus "tmp/tok.$lang"
        truecase "$lang" < "tmp/tok.$lang" > "tmp/true.$lang"
    done
    perl "$scripts/training/clean-corpus-n.perl" -ratio 9 tmp/true en de corpus 1 80
    # Keep the unfiltered target stream for the second domain score in five.sh.
    mv tmp/true.de unfiltered.de
    paste corpus.en corpus.de | sed 's/\t/ ||| /' > tmp/joined
    # One thread per alignment direction avoids concurrent updates to lexical counts.
    "$align/fast_align" -i tmp/joined -d -o -v -I 5 > tmp/forward
    "$align/fast_align" -i tmp/joined -d -o -v -I 5 -r > tmp/backward
    "$align/atools" -i tmp/forward -j tmp/backward -c grow-diag-final-and > links.grow-diag-final-and
    test "$(wc -l < corpus.en)" = "$(wc -l < links.grow-diag-final-and)"
    lmtext=corpus.de
    if [[ $# = 4 ]]; then
        # The supplemental text contributes only to the target language model.
        lmtext=tmp/with-extra.de
        { cat corpus.de; tokenize de < "$extra" | truecase de; } > "$lmtext"
    fi
    "$bin/lmplz" -o 5 -S "${LM_MEMORY:-1G}" -T tmp --prune 0 0 1 --discount_fallback \
        --text "$lmtext" --arpa tmp/de.arpa
    "$bin/build_binary" -S "${LM_MEMORY:-1G}" -T tmp trie tmp/de.arpa german.klm
    perl "$scripts/training/train-model.perl" --root-dir "$model" --model-dir "$model/model" --corpus "$model/corpus" \
        --f en --e de --alignment-file "$model/links" --alignment grow-diag-final-and \
        --reordering msd-bidirectional-fe --max-phrase-length 5 --distortion-limit 6 \
        --lm "0:5:$model/german.klm:8" --cores "$jobs" --temp-dir "$TMPDIR" \
        --sort-buffer-size 512M --sort-parallel 2 --external-bin-dir "$align" --do-steps 4-7,9
    reorder=(model/reordering-table.*.gz)
    test "${#reorder[@]}" = 1
    gzip -t model/phrase-table.gz "${reorder[0]}"
    "$bin/processPhraseTableMin" -in model/phrase-table.gz -out phrases.minphr -nscores 4 \
        -T "$TMPDIR/" -threads "$jobs"
    "$bin/processLexicalTableMin" -in "${reorder[0]}" -out order.minlexr -T "$TMPDIR/" -threads "$jobs"
    sed -e 's/PhraseDictionaryMemory/PhraseDictionaryCompact/' \
        -e 's@/model/phrase-table.gz@/phrases.minphr@' \
        -e 's@/model/reordering-table\.[^ ]*\.gz@/order@' model/moses.ini > decoder.ini
    grep -q 'PhraseDictionaryCompact.*phrases.minphr' decoder.ini
    grep -q 'LexicalReordering.*path=.*/order' decoder.ini
    ;;
decode)
    # The n-best file retains scores and sentence numbers. Surface forms follow the same order.
    input=$3
    out=$4
    mkdir -p "$(dirname "$out")"
    search=()
    if [[ -n ${DISTORTION:-} ]]; then
        search=(-distortion-limit "$DISTORTION")
    fi
    tokenize en < "$input" | truecase en |
        "$bin/moses" -f "$model/decoder.ini" -threads "$jobs" -v 0 "${search[@]}" \
            -include-segmentation-in-n-best -n-best-list "$out.nbest" "${TOP_K:-40}" distinct > /dev/null
    perl -lne 'my @fields = split /\s*\|\|\|\s*/; die "Malformed n-best row" if @fields < 4; print $fields[1]' "$out.nbest" |
        perl "$scripts/recaser/detruecase.perl" |
        perl "$scripts/tokenizer/detokenizer.perl" -q -l de > "$out.de"
    test "$(wc -l < "$out.nbest")" = "$(wc -l < "$out.de")"
    ;;
*)
    echo "Expected train or decode" >&2
    exit 2
    ;;
esac
