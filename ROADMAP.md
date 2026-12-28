# Roadmap

The aim is a complete tensor library in plain Rattle. Each step comes with its
proofs.

1. Extend [left singular vector gradients](API.md#gradients-through-left-singular-vectors) (square matrices on main) to right vectors, rectangular matrices and the tape. Eigenvector gradients for distinct eigenvalues are on main, both [standalone](API.md#gradients-through-eigenvectors) and [on the tape](API.md#tape).
2. Faster gradients of convolution and pooling.
3. Proofs that the slopes of the functions are their true derivatives.
4. Extend [shared weights](API.md#shared-weights-main) to broadcast batch axes of both inputs and sum repeated gradients on the tape.

Where something can only be tested, the
[proof coverage](CONTRIBUTING.md#proof-coverage) says so.
