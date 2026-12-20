#!/usr/bin/env bash
# Optional route from prepared German training streams or domain ARPAs.
# Supply SRILM's ngram-count and ngram on PATH for estimate and mix, respectively.
set -euo pipefail
export LC_ALL=C
if [[ $# != 3 ]]; then
    echo "Usage: bash domains.sh estimate|mix|pack INPUT_DIR NEW_DIR" >&2
    exit 2
fi
src=$(realpath "$2")
out=$(realpath -m "$3")
mkdir -p "$(dirname "$out")"
mkdir "$out"
case "$1" in
estimate)
    count() {
        local name=$1
        shift
        cat "$@" | ngram-count -order 5 -interpolate -kndiscount -unk -text - -lm "$out/$name.arpa.gz"
    }
    for name in europarl commoncrawl news-commentary; do
        count "$name" "$src/$name.de"
    done
    for name in europarl news-commentary; do
        count "$name-plus" "$src/$name.de" "$src/$name-extra.de"
    done
    count newspapers "$src"/news-{2007..2013}.de
    ;;
mix)
    # Common Crawl receives the remaining probability mass.
    ngram -unk -order 5 -write-lm "$out/small.arpa.gz" \
        -lm "$src/europarl.arpa.gz" -lambda 0.274266 \
        -mix-lm "$src/commoncrawl.arpa.gz" \
        -mix-lm2 "$src/news-commentary.arpa.gz" -mix-lambda2 0.372779
    ngram -unk -order 5 -write-lm "$out/news.arpa.gz" \
        -lm "$src/europarl-plus.arpa.gz" -lambda 0.108146 \
        -mix-lm "$src/commoncrawl.arpa.gz" \
        -mix-lm2 "$src/news-commentary-plus.arpa.gz" -mix-lambda2 0.227533 \
        -mix-lm3 "$src/newspapers.arpa.gz" -mix-lambda3 0.599945
    ;;
pack)
    for name in small news; do
        "${TOOLS:-work/tools}/moses/bin/build_binary" probing "$src/$name.arpa.gz" "$out/$name.klm"
    done
    ;;
*)
    echo "Expected estimate, mix or pack" >&2
    exit 2
    ;;
esac
