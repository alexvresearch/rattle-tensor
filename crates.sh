# The library's crates in build order, each with the ones that it uses.
crates='shapes
kernels
single_kernels kernels
crew
pieces crew
workers kernels,pieces
slopes kernels
stretching kernels,shapes
single_stretching kernels,shapes,single_kernels
single_workers kernels,pieces,single_kernels
tensors kernels,shapes,stretching,workers
singles kernels,shapes,single_kernels,single_stretching,single_workers,tensors
ragged kernels,tensors
solving tensors,matrices,pivots,singular,spectra
gradients kernels,shapes,slopes,solving,stretching,tensors,workers
tapes gradients,kernels,shapes,slopes,solving,stretching,tensors,workers
saves shapes,tensors
optimizers kernels,saves,shapes,stretching,tensors,workers
arrays kernels,single_kernels,singles,tapes,tensors
halves single_kernels
single_optimizers kernels,single_kernels,single_workers,tensors,singles
mixed halves,single_kernels,single_optimizers,singles,tensors
layers gradients,kernels,optimizers,saves,shapes,slopes,stretching,tapes,tensors,workers
exports kernels,saves,shapes,tapes,tensors
training exports,kernels,layers,saves,shapes,tapes,tensors
rounds kernels,layers,saves,tensors
coordinates kernels,shapes,tensors'

# Crates with proofs alone. Nothing links to them.
proofs=calculus

names=$(echo "$crates" | cut -d' ' -f1)
sources=$(for name in $names; do echo "$name/src"; done)
all=$(echo $names | tr ' ' ,)
# The examples can select the optional adapter. The public crate stays independent.
required=$(echo $names | tr ' ' '\n' | grep -vx coordinates | paste -sd, -)

# Print the compiler's argument for each crate, and for the public one.
links() {
    echo "matrices=$PWD/linear-algebra/matrices/src/lib.rt,core,os,std"
    echo "pivots=$PWD/linear-algebra/pivots/src/lib.rt,core,os,std,matrices"
    echo "rotations=$PWD/linear-algebra/rotations/src/lib.rt,core,os,std,matrices"
    echo "spectra=$PWD/linear-algebra/spectra/src/lib.rt,core,os,std,matrices,rotations"
    echo "singular=$PWD/linear-algebra/singular/src/lib.rt,core,os,std,matrices,rotations,spectra"
    echo "$crates" | while read -r name uses; do
        echo "$name=$PWD/$name/src/lib.rt,core,os,std${uses:+,$uses}"
    done
    echo "tensor=$PWD/src/lib.rt,core,os,std,$required"
}
