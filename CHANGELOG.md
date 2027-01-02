# Changelog

## Unreleased on main

- Prove termination for the [solver-backed tensor operations](solving/src/lib.rt),
  including `inverse` and both singular vector gradients. Development builds
  now use Linear Algebra commit
  [`eb08d56`](https://github.com/alexvresearch/rattle-linear-algebra/commit/eb08d564bb985d5bd4e84614e75591936527bed7).

- Extend [termination guarantees](API.md#backends-main) to the six public
  tensor methods that use workers in each precision. The conditions cover
  direct matrix products, empty outputs and serial in-place updates.

- Prove termination on [serial worker paths](API.md#backends-main) for
  both precisions. The single-precision worker tests now exercise 32-bit
  products against the 32-bit kernels.

- Prove termination for worker offer management, slice partitioning and
  job construction in [crew](crew/src/lib.rt) and [pieces](pieces/src/lib.rt).

- Prove termination for [training and evaluation loops](API.md#training-loops-main)
  with terminating callbacks and for [round storage and message delivery](API.md#training-on-several-workers-main).
- Prove termination for [program serialization](API.md#exported-networks-main),
  parameter lookup and [Adam model storage](API.md#layers-and-losses).
  [Epoch runs](API.md#training-and-evaluation-callbacks) also terminate
  when the callback terminates for every input.
- Prove termination for [recording inputs and shape changes](API.md#tape)
  and for array operations other than matrix multiplication.
- Prove termination for [serial gradient helpers](API.md#gradient-termination)
  that run independently of the worker pool and solver.

- Prove termination for [optimizer cell updates](API.md#optimizers) in both
  precisions and for mixed-precision operations that do not depend on workers.
- Prove termination for [saving and loading tensors](saves/src/lib.rt),
  [sparse coordinates](API.md#sparse-coordinates-main) and
  [ragged batches](API.md#ragged-batches-main).
- Prove termination for [32-bit tensor operations](API.md#32-bit-floats-main)
  that run independently of the worker pool, including conversions to and
  from 64-bit tensors.
- Prove termination for the [64-bit tensor operations](API.md#backends-main)
  that run independently of the worker pool, including `matmul_with`.

- [`Rounds`](API.md#training-on-several-workers-main) trains one model with several workers.
  Lost, repeated and late messages and restarts are proved not to change the result.
  `gradients` gives the gradients of a batch without an update.
- [Matrix tiles](tiles/README.md) can share a Threads pool between callers.
  The optional module accepts a row count per tile and checks output sizes.
- Training with images takes [less time on one thread](README.md#speed). For 16 images of 16 x 32 x 32,
  convolution with its gradients takes 16% less, max pooling 48% and mean pooling 72%. The results
  are the same.
- [`Single`](API.md#32-bit-floats-main) holds 32-bit floats, with products, broadcasting, folds, slices, windows
  and joins. Products and additions take [about half the time](API.md#32-bit-floats-main) of 64 bits. `Array` is for
  data whose type is known only at run time, and never mixes two types. Gradients still need 64 bits.
- The backward pass of a tape is [proved to give its derivatives](docs/calculus.md) on real numbers.
  This covers every step that a tape records, away from ties and kinks.
- [`Half`](API.md#16-bit-storage-main) stores 16-bit floats, and its products add up in 32 bits. `Scaler` enlarges
  a loss and skips a step whose gradient overflowed, with every bit of the weights and moments kept.
  `SingleAdam` and `SingleMomentum` move 32-bit weights.
- [`Backend`](API.md#backends-main) picks the kernels for a product or a fold: `Avx2`, or `Scalar` with
  one number at a time. Both are proved to give the same numbers, and other names are refused.
- `turned_matmul_on` multiplies a matrix with its axes exchanged by another, without a copy.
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
