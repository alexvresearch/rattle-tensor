#!/bin/sh
# Build an independent workspace from local kernels and a fixed Threads tree.
set -eu
if [ "$#" -ne 2 ] || [ -z "$1" ] || [ -z "$2" ]; then
    echo "usage: sh tiles/stage.sh rattle-threads new-directory" >&2
    exit 2
fi
unset CDPATH
root=$(cd "$(dirname "$0")/.." && pwd -P)
pool=$(cd "$1" && pwd -P)
parent=$(cd "$(dirname "$2")" && pwd -P)
out=$parent/$(basename "$2")
case "$out" in
    "$root"/*|"$pool"/*) echo "Choose a destination outside both source trees." >&2; exit 2 ;;
esac
pin=d955c2a0eb505582b0b2b0f1b79dd874be517329
if ! git -C "$pool" cat-file -e "$pin^{commit}" 2>/dev/null; then
    echo "The Threads clone needs commit $pin." >&2
    exit 1
fi
mkdir "$out"
cd "$root/tiles"
cp -R BUILD.bazel MODULE.bazel src specs proofs tests ../kernels "$out/"
git -C "$pool" archive --prefix=pool/ -o "$out/pool.tar" "$pin" -- \
    MODULE.bazel BUILD.bazel src specs proofs crew pieces loops
tar -xf "$out/pool.tar" -C "$out"
rm "$out/pool.tar"
