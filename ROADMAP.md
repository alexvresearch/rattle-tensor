# Roadmap

The aim is a complete tensor library in plain Rattle. Each step comes with its
proofs.

1. Gradients through singular vectors and eigenvectors.
2. Pass the [cofactor gradient](examples/determinant_gradient.rt) through a tape when the matrix has no inverse.
3. Faster gradients of convolution and pooling.
4. Proofs that the slopes of the functions are their true derivatives.

Where something can only be tested, the
[proof coverage](CONTRIBUTING.md#proof-coverage) says so.
