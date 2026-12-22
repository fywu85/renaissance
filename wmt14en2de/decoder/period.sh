#!/usr/bin/env bash
# Host build of the word aligner, training utilities, phrase packer and LM tools.
set -euo pipefail
dest=$(realpath -m "$1")
jobs=${JOBS:-4}
mkdir -p "$dest"
cd "$dest"
checkout() {
    local tree=$1 project=$2 sha=$3
    if ! test -d "$tree"; then
        git init -q "$tree"
        git -C "$tree" fetch -q --depth 1 "https://github.com/moses-smt/$project.git" "$sha"
        git -C "$tree" checkout -q --detach FETCH_HEAD
    fi
    test "$(git -C "$tree" rev-parse HEAD)" = "$sha"
    git -C "$tree" diff --quiet HEAD --
}
checkout period mosesdecoder 4ea250e1fe419e12d1dc82dad9993db7548e9dca
checkout giza giza-pp 7bcb9b59cf6613dd9ce7c10a743586e9233c7aa5
mkdir -p period/bin
make -j"$jobs" -C giza 'CXX=g++ -std=gnu++98'
for f in GIZA++-v2/GIZA++ GIZA++-v2/snt2cooc.out mkcls-v2/mkcls; do
    test -x "giza/$f"
    ln -sfn "$dest/giza/$f" period/bin/
done
gcc -O2 -w -c period/symal/cmd.c -o period/symal-cmd.o
g++ -std=gnu++98 -O2 -w period/symal/symal.cpp period/symal-cmd.o -o period/bin/symal

# Two narrowly scoped C++11 fixes in a separate tree for modern host compilers.
mkdir -p host
git -C period archive HEAD | tar -x -C host
cd host
sed -i 's/bool cont = std::getline(input, line);/bool cont = static_cast<bool>(std::getline(input, line));/' moses/TranslationModel/RuleTable/LoaderFactory.cpp
sed -i 's/abs(\*it-i)/abs((long)*it-(long)i)/g' moses/TranslationModel/CompactPT/PhraseTableCreator.cpp
export BOOST_BUILD_PATH="$PWD/jam-files/boost-build"
for target in phrase-extract//extract phrase-extract//consolidate phrase-extract//score \
              phrase-extract/lexical-reordering//lexical-reordering-score misc//generateSequences \
              lm//build_binary misc//processPhraseTable; do
    "$dest/moses/jam-files/bjam" -q -j"$jobs" --with-boost="${BOOST_ROOT:-/usr}" \
        --with-cmph="${CMPH_ROOT:-/usr}" --no-xmlrpc-c --without-tcmalloc \
        --max-kenlm-order=7 cxxflags=-std=gnu++11 "$target"
    name=${target##*/}
    program=$(find "$PWD/${target%%//*}/bin" -type f -name "$name" -executable -print -quit)
    test -x "$program"
    ln -sfn "$program" "$dest/period/bin/$name"
done
