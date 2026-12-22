#!/usr/bin/env bash
# Use an isolated source tree for the four extensions. Never edit the base checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath "$1")
revision=08e782040189e0abb3b43a4ec9245e6179e39eca
test "$(git -C "$dest/moses" rev-parse HEAD)" = "$revision"
mkdir -p "$dest/bin" "$dest/custom"
cd "$dest/custom"
git -C "$dest/moses" archive "$revision" | tar -x
python "$here/patch.py" "$dest/custom"
mkdir -p bitext-inspection
cp "$here/phrase_options.cpp" bitext-inspection/
echo 'exe phrase_options : phrase_options.cpp ..//boost_filesystem ../moses//moses ;' > bitext-inspection/Jamfile
targets=(bitext-inspection//phrase_options bitext-class-lm//moses-class class-operations//moses-class-operations
         word-given-class//moses-word-class bitext-orientation//extract-orientation)
./bjam -q -j"${JOBS:-4}" --with-boost="${BOOST_ROOT:-/usr}" --with-cmph="${CMPH_ROOT:-/usr}" \
    --no-xmlrpc-c --without-tcmalloc --filter-warnings "${targets[@]}"
for target in "${targets[@]}"; do
    program=${target##*/}
    binary=$(find "$PWD/${target%%/*}/bin" -type f -name "$program" -executable -print -quit)
    test -x "$binary"
    ln -sfn "$binary" "$dest/bin/$program"
done
