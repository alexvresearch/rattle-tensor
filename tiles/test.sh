#!/bin/sh
# Run the comparison program. Build //:tiles in the staged workspace for proofs.
set -eu
if [ "$#" -ne 1 ]; then
    echo "usage: sh tiles/test.sh rattle-threads" >&2
    exit 2
fi
unset CDPATH
pool=$(cd "$1" && pwd -P)
cd "$(dirname "$0")/.."
. ./toolchain.sh
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
trap 'rm -rf "$work"' EXIT
sh tiles/stage.sh "$pool" "$work/project"
cd "$work/project"
COPYFILE_DISABLE=1 tar -cf - \
    pool/crew/src pool/pieces/src pool/loops/src pool/src kernels/src src tests/main.rt |
    with_rattle sh -ec '
        tar --no-same-owner --warning=no-unknown-keyword -xf -
        set -- build --unproved --crate-name app --output "$PWD/app" \
            --library-crates core,os,access,heap,global,alloc,std
        for dep in core os access heap global alloc std; do
            set -- "$@" "$dep=$RATTLE_HOME/lib/std/$dep/$dep.rti"
        done
        rattle "$@" \
            "threads_crew=$PWD/pool/crew/src/lib.rt,core,os,std" \
            "threads_pieces=$PWD/pool/pieces/src/lib.rt,core,os,std,threads_crew" \
            "threads_loops=$PWD/pool/loops/src/lib.rt,core,os,std,threads_pieces" \
            "threads=$PWD/pool/src/lib.rt,core,os,std,threads_crew,threads_pieces,threads_loops" \
            "kernels=$PWD/kernels/src/lib.rt,core,os,std" \
            "tiles=$PWD/src/lib.rt,core,os,std,kernels,threads,threads_pieces" \
            "app=$PWD/tests/main.rt,core,os,std,tiles,kernels,threads"
        exec timeout -k 3s 120s "$PWD/app"
    '
