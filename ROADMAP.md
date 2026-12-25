# Roadmap

The aim is a complete tensor library in plain Rattle. Each step comes with its
proofs.

1. Faster gradients of convolution and pooling.
2. Faster matrix products on several threads.
3. Proofs that random numbers stay inside the limit that the caller gives.
4. Proofs that the slopes of the functions are their true derivatives.

Where something can only be tested, the
[proof coverage](CONTRIBUTING.md#proof-coverage) says so.
