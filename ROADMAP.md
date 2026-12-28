# Roadmap

The aim is a complete tensor library in plain Rattle. Each step comes with its
proofs.

[Singular vector gradients](API.md#gradients-through-left-singular-vectors) now work for square, tall and wide matrices on main. [`Tape::svd`](examples/svd_loss.rt) combines both vector gradients with the singular values. Eigenvector gradients for distinct eigenvalues are available [standalone](API.md#gradients-through-eigenvectors) and [on the tape](API.md#tape).

1. Faster gradients of convolution and pooling.
2. Proofs that the slopes of the functions are their true derivatives.
3. Avoid storing both expanded stacks for [broadcast matrix products](API.md#broadcast-matrix-products-main). The tape now records both expansions and sums repeated gradients back to each input shape.
4. Compose [read-only views](API.md#read-only-views-main) and let products consume strided inputs directly.
5. Build on [ordered batches](API.md#ordered-batches-main) to report validation results after each epoch. Extend [named parameter snapshots](API.md#named-parameters-main) to versioned checkpoints with optimizer and training state.

Where something can only be tested, the
[proof coverage](CONTRIBUTING.md#proof-coverage) says so.
