#!/bin/sh
# Create an independent Bazel workspace without changing the checkout.
set -eu
if [ "$#" -ne 1 ] || [ -z "$1" ]; then
    echo "usage: sh examples/consumer/stage.sh new-directory" >&2
    exit 2
fi
root=$(CDPATH='' cd "$(dirname "$0")/../.." && pwd -P)
case "$1" in
    /*) out=$1 ;;
    *) out=$PWD/$1 ;;
esac
parent=$(CDPATH='' cd "$(dirname "$out")" && pwd -P)
out=$parent/$(basename "$out")
case "$out" in
    "$root"/*) echo "Choose a destination outside the Tensor tree." >&2; exit 2 ;;
esac
mkdir "$out"
cd "$root"
. ./crates.sh
cp -R examples/consumer/BUILD.bazel examples/consumer/MODULE.bazel \
    examples/consumer/src examples/consumer/specs examples/consumer/proofs "$out/"
mkdir "$out/tensor_root"
cp -R MODULE.bazel BUILD.bazel src $names "$out/tensor_root/"
