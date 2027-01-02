# Roadmap

The aim is a complete tensor library in plain Rattle. Each step comes with its
proofs.

The [32-bit](API.md#32-bit-floats-main) and [64-bit](API.md#backends-main)
tensor crates prove termination for operations that run without the worker
pool. Six methods in each crate now carry the [worker conditions](API.md#backends-main)
through to their public contracts. Scheduled paths still depend on worker
progress, even for some products on one thread.

The [ragged](ragged/src/lib.rt), [coordinate](coordinates/src/lib.rt)
and [tensor storage](saves/src/lib.rt) crates now prove termination for
all their operations, including inputs that return a validation error.
The [optimizer proof scope](API.md#optimizers) now covers individual cell
updates. Worker progress remains open for scheduled updates and products.
Preparing jobs and managing helper offers now have termination proofs.
Proving that scheduled jobs finish still requires progress guarantees for
callbacks and synchronization.
The [gradient helpers](API.md#gradient-termination) cover serial transforms.
[Recording inputs and shape changes](API.md#tape) and converting array
precision also have termination proofs. All [equation solvers](API.md#solving-equations)
and the derivative routines in that crate now prove termination. The
full backward pass still depends on workers and on the termination
contracts of the gradient helpers.

[Program serialization](API.md#exported-networks-main) and
[parameter lookup](API.md#layers-and-losses) have termination proofs.
[Epoch runs](API.md#training-and-evaluation-callbacks) terminate for
terminating callbacks. Executing a program can still require worker progress.

[Training loops](API.md#training-loops-main) have termination proofs under
the callback guarantees. [Message handling](API.md#training-on-several-workers-main)
also terminates. The proof excludes worker-backed aggregation and commits.

[Singular vector gradients](API.md#gradients-through-left-singular-vectors) now work for square, tall and wide matrices on main. [`Tape::svd`](examples/svd_loss.rt) combines both vector gradients with the singular values. Eigenvector gradients for distinct eigenvalues are available [standalone](API.md#gradients-through-eigenvectors) and [on the tape](API.md#tape).

[Ragged batches](API.md#ragged-batches-main) on main support one variable axis, masked padding and explicit gradients. The [sales example](examples/ragged.rt) includes an empty row.

The [optional sparse adapter](API.md#sparse-coordinates-main) on main reads coordinate triples, multiplies them by dense weights and gives one gradient per stored value. Compressed matrices remain in [Sparse Matrices](https://github.com/alexvresearch/rattle-sparse-matrices).

The [CPU error table](docs/errors.md) and [downstream orders project](docs/install.md#compile-a-separate-project-from-main) cover the current f64 interface. Matrix products check the complete output size before dispatch.

[32-bit floats](API.md#32-bit-floats-main) on main have all array operations of `Tensor`. The tape, training, solving
and saved files still use 64 bits. [16-bit storage](API.md#16-bit-storage-main) has products in 32 bits, loss scaling
and 32-bit optimizers, with gradients that you write yourself.

The [backward pass](docs/calculus.md) on main is proved to give the derivatives of a
tape on real numbers. Bounds on its rounding are open.

[Several workers](API.md#training-on-several-workers-main) can train one model on
main, and lost messages and restarts are proved not to change it. Every worker runs
on a processor. There is no accelerator.

The optional [Threads adapter](tiles/README.md) on main shares forward
matrix products across row tiles. Convolution and pooling don't use it.

1. A convolution that doesn't store every window on the tape. Its gradients and those of pooling are [faster on main](README.md#speed), but the windows still take memory.
2. Avoid storing both expanded stacks for [broadcast matrix products](API.md#broadcast-matrix-products-main). The tape now records both expansions and sums repeated gradients back to each input shape.
3. Compose [read-only views](API.md#read-only-views-main) and let products consume strided inputs directly.
4. [Exported networks](API.md#exported-networks-main) that take any batch size and leave out operations that the output doesn't use. They are on main for one input shape.

Where something can only be tested, the
[proof coverage](CONTRIBUTING.md#proof-coverage) says so.
