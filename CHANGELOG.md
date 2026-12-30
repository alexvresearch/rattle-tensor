# Changelog

## Unreleased on main

- [Matrix tiles](tiles/README.md) can share a Threads pool between callers.
  The optional module accepts a row count per tile and checks output sizes.

- Dense matrix products reject outputs of 2⁶⁰ or more cells before
  starting a worker. This includes all matrices in a stack.
- The [CPU error guide](docs/errors.md) explains how to retry a failed
  operation. A [separate Bazel module](docs/install.md#compile-a-separate-project-from-main)
  checks the Tensor contract through an order total.

- [Sparse coordinates](API.md#sparse-coordinates-main) multiply a list of
  entries by dense weights. The [orders example](examples/coordinates.rt)
  keeps duplicate entries and computes their gradients separately.

- [Ragged batches](API.md#ragged-batches-main) hold rows of unequal
  length. Sum each row, pad it with a mask, restore the original order
  and route gradients back to the values. The [sales example](examples/ragged.rt)
  shows how to use the padded result with a dense tensor.
