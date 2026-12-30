# Handling errors on the f64 CPU backend

Try the [failure example](../examples/failure.rt) with `./run examples/failure.rt`.
Where checks are ordered, the first failure wins. The [tensor contracts](../tensors/specs/Lib.antt)
give the rules for individual operations.

## Shapes, indices and numbers

| Call | First failing check | What to do |
| --- | --- | --- |
| [`Tensor::new`, `reshape`](../tensors/src/lib.rt) | `Error::Shape` if a running product overflows `usize` or the final count differs from the data length | Multiply axes from left to right, starting at one. Shape `[]` needs one value. A later zero cannot undo overflow. |
| [`Tensor::get`, `View::get`](../tensors/src/lib.rt) | `None` for wrong rank or an out-of-bounds coordinate | Supply one zero-based index per axis, each strictly less than its length. Use `[]` for a scalar. An empty axis has no valid index. |
| [`slice`, `slice_view`](../tensors/src/lib.rt) | `Error::Mismatch` for invalid axis, step or range, then `Error::Shape` for offset or stride overflow | Use `axis < rank`, `step > 0` and `start <= end <= length`. The end is exclusive. [Strides](../shapes/src/lib.rt) multiply from the right, even for an empty tensor. |
| `matmul`, `matmul_on`, `matmul_with`, `turned_matmul_on`, `matmul_each` | `Error::Mismatch` for incompatible ranks, stacks or inner axes, then `Error::Shape` for count overflow or a result of 2⁶⁰ cells or more | Use `[m,k]` and `[k,n]`. For matched stacks include the batch count in the output size. A single matrix's cell count must fit `usize` even if the batch is empty. |
| [`Array::matmul`, `Array::combine`](../arrays/src/lib.rt) (main) | `Error::Mismatch` for two number types, and else the errors below and above | Convert one with `to_single` or `to_double`. |
| `combine` | `Error::Mismatch` for incompatible dimensions, then `Error::Shape` for output count overflow | Align trailing axes and match lengths or use length one. |
| [`determinant_gradient`](../solving/src/lib.rt) | `Error::Mismatch` for a nonsquare input, then `Error::NonFinite` for NaN or infinity | Check rank and dimensions before checking every cell for finiteness. |
| [Linear algebra](../API.md#solving-equations) | `Error::Singular` for a singular solve or an undefined vector gradient. `Error::NoConvergence` when an iterative decomposition exhausts its rounds | Consider `least_squares` for dependent columns. Check spectral gaps for vector gradients and input scaling for convergence failures. |

Ordinary floating-point operations can return NaN or infinity successfully.
A size check does not guarantee enough free memory. The dense product
limit covers the result. Shared and broadcast operations may expand
their inputs before the final product check.

## What survives an error?

| Call | Failure and recovery |
| --- | --- |
| [`combine_in_place`](../tensors/src/lib.rt) | Different shapes give `Error::Mismatch` and leave the destination unchanged. Use `combine` for broadcasting. |
| [Descent, Momentum and Adam](../optimizers/src/lib.rt) | `Error::Mismatch` leaves weights and optimizer history unchanged. Match **cell counts** across weights, gradient and any stored buffers. Check shapes yourself before a step. |
| [`Scaler::step`](../mixed/src/lib.rt) (main) | `Error::Mismatch` for different cell counts leaves weights, moments and scale unchanged. `Ok(false)` isn't an error: the gradient overflowed, only the scale changed, and you go on with the next batch. |
| [`Parameters::descend`, `AdamModel::follow`](../layers/src/lib.rt) | `Error::Mismatch` leaves all parameters and history intact. Supply a slot per parameter in registration order. Each present gradient must match the full shape. `None` skips a parameter and extra slots are ignored. |
| [Single tape operations](../tapes/src/lib.rt) | `Tape::value` returns `None` for a missing place. `Tape::combine` and `Tape::matmul` return `Error::Mismatch` for it before checking shapes. A failed operation leaves the tape unchanged. Use places returned by this tape. |
| `Tape::backward` | An unknown place gives `Error::Mismatch`. The seed requires exactly one cell or returns `Error::Shape`. Reduce the loss to one cell before calling. The walk only borrows the tape. |
| [Composite helpers](../layers/src/lib.rt) | Helpers such as `dense`, `conv2d`, `matmul_broadcast_on_tape` and the losses may leave intermediate entries. For example, `dense` records the product before checking the bias. Earlier entries remain valid. Start a fresh tape if retrying requires the same numbering. |

## Unequal rows and sparse inputs

| Call | Check and remedy |
| --- | --- |
| [`RaggedBatch::new`](../ragged/src/lib.rt) | For `RaggedError::Offsets`, supply nondecreasing offsets starting at zero and ending at the value count. Repeat a boundary for an empty row. |
| [`pad`, `pad_backward`, `unpad`](../ragged/specs/Lib.antt) | To avoid `RaggedError`, check in this order. Keep `rows × width` below 2⁶⁰ cells (`Size`), fit the longest row (`Width`), supply exactly that many dense cells when reading (`Shape`), then pass the original prefix mask to `unpad` (`Mask`). For `sum_backward`, `Shape` means supply one gradient per row. |
| [Optional `coordinates` crate](../coordinates/src/lib.rt) | `new` gives `Error::Shape` for out-of-range indices. For `matmul`, use weights `[cols,n]` (`Error::Mismatch`), then keep the output below 2⁶⁰ cells (`Error::Shape`). For `value_grad`, also match upstream shape `[rows,n]` or get `Error::Mismatch`. |
