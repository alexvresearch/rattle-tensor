# The library's crates in build order, each with the ones that it uses.
crates='shapes
kernels
inplace pool
workers inplace,kernels,pool
slopes kernels
stretching kernels,shapes
tensors kernels,shapes,stretching,workers
gradients kernels,shapes,slopes,stretching,tensors,workers
tapes gradients,kernels,shapes,slopes,stretching,tensors,workers
optimizers kernels,shapes,stretching,tensors,workers
layers gradients,kernels,shapes,slopes,stretching,tapes,tensors,workers'

names=$(echo "$crates" | cut -d' ' -f1)
sources=$(for name in $names; do echo "$name/src"; done)
all=$(echo $names | tr ' ' ,)

# Print the compiler's argument for each crate, and for the public one.
links() {
    compiler=$RATTLE_HOME/rattle/compiler
    echo "limits=$compiler/limits/src/lib.rt,core,os,std"
    echo "pool=$compiler/pool/src/lib.rt,core,os,std,limits"
    echo "$crates" | while read -r name uses; do
        echo "$name=$PWD/$name/src/lib.rt,core,os,std${uses:+,$uses}"
    done
    echo "tensor=$PWD/src/lib.rt,core,os,std,$all"
}
