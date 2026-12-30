# Changelog

## Unreleased on main

- [Sparse coordinates](API.md#sparse-coordinates-main) multiply a list of
  entries by dense weights. The [orders example](examples/coordinates.rt)
  keeps duplicate entries and computes their gradients separately.

- [Ragged batches](API.md#ragged-batches-main) hold rows of unequal
  length. Sum each row, pad it with a mask, restore the original order
  and route gradients back to the values. The [sales example](examples/ragged.rt)
  shows how to use the padded result with a dense tensor.
