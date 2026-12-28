# Roadmap

The aim is a complete tensor library in plain Rattle. Each step comes with its
proofs.

1. Bring [left singular vector gradients](API.md#gradients-through-left-singular-vectors) and [right singular vector gradients](API.md#gradients-through-right-singular-vectors) to the tape. Both standalone functions support square, tall and wide matrices on main. Eigenvector gradients for distinct eigenvalues are on main, both [standalone](API.md#gradients-through-eigenvectors) and [on the tape](API.md#tape).
2. Faster gradients of convolution and pooling.
3. Proofs that the slopes of the functions are their true derivatives.
4. Avoid storing both expanded stacks for [broadcast matrix products](API.md#broadcast-matrix-products-main). The tape now records both expansions and sums repeated gradients back to each input shape.
5. Compose [read-only views](API.md#read-only-views-main) and let products consume strided inputs directly.

Where something can only be tested, the
[proof coverage](CONTRIBUTING.md#proof-coverage) says so.
