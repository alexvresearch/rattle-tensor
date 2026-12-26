# Roadmap

The aim is a complete tensor library in plain Rattle. Each step comes with its
proofs.

1. Gradients through singular vectors and recording eigenvectors on tape. The standalone [eigenvector gradient](API.md#gradients-through-eigenvectors) is on main for distinct eigenvalues.
2. Faster gradients of convolution and pooling.
3. Proofs that the slopes of the functions are their true derivatives.

Where something can only be tested, the
[proof coverage](CONTRIBUTING.md#proof-coverage) says so.
