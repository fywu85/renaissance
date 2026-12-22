#!/usr/bin/env bash
# Build the static period decoder and MIRA tools without installing old packages on the host.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath "$1")
test "$(git -C "$dest/period" rev-parse HEAD)" = 4ea250e1fe419e12d1dc82dad9993db7548e9dca
cd "$dest"
mkdir -p legacy/archives period/bin
cd legacy
while read -r digest url; do
    file=archives/${url##*/}
    if ! test -f "$file"; then
        curl -fsSL --retry 3 "$url" -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "$digest  $file" | sha256sum -c -
done < "$here/legacy.downloads"
if ! test -f .unpacked; then
    mkdir -p root/build
    tar --no-same-owner --no-same-permissions --exclude='dev/*' -xJf archives/rootfs.tar.xz -C root
    while read -r digest url; do
        if [[ $url == *.deb ]]; then dpkg-deb -x "archives/${url##*/}" root; fi
    done < "$here/legacy.downloads"
    mkdir -p root/build/moses
    git -C "$dest/period" archive HEAD | tar -x -C root/build/moses
    tar -xjf archives/boost_1_52_0.tar.bz2 -C root/build
    touch .unpacked
fi
# Private user and mount namespaces. No sudo, no network access inside the builder.
unshare --user --map-root-user --mount --net --fork bash -euc '
    for device in null zero urandom; do
        touch "root/dev/$device"
        mount --bind "/dev/$device" "root/dev/$device"
    done
    exec env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin HOME=/root LC_ALL=C JOBS="$1" \
        chroot root /bin/bash -eu
' bash "${JOBS:-4}" <<'BUILD'
cd /build
export CC=gcc CXX=g++
if ! test -e boost.complete; then
    cd /build/boost_1_52_0
    libs=program_options,system,filesystem,iostreams,thread,regex,test,chrono,date_time,serialization
    bash bootstrap.sh --prefix=/build/boost --with-libraries="$libs" >/build/bootstrap.log 2>&1
    ./b2 -j"$JOBS" -q --layout=system link=static threading=multi variant=release install >/build/boost.log 2>&1
    touch /build/boost.complete
fi
cd /build/moses
mkdir -p /build/bin
for target in moses-cmd//moses misc//processLexicalTableMin mert//kbmira mert//mert \
              mert//extractor mert//evaluator mert//pro; do
    name=${target##*/}
    echo "Building $name"
    ./bjam -q -j"$JOBS" --with-boost=/build/boost --with-cmph=/usr \
        --no-xmlrpc-c --without-tcmalloc --max-kenlm-order=7 --static "$target" >"/build/$name.log" 2>&1
    program=$(find "$PWD/${target%%//*}/bin" -type f -executable -name "$name" -print -quit)
    test -x "$program"
    if [[ $name == moses ]]; then name=moses-2014; fi
    install -m 755 "$program" "/build/bin/$name"
done
BUILD
install -m 755 root/build/bin/* "$dest/period/bin/"
