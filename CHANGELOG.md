# Changelog

## Unreleased on main

- [Ragged batches](API.md#ragged-batches-main) hold rows of unequal
  length. Sum each row, pad it with a mask, restore the original order
  and route gradients back to the values. The [sales example](examples/ragged.rt)
  shows how to use the padded result with a dense tensor.
