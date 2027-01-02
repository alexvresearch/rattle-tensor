# API reference

Import from the `tensor` crate. See the [CPU error table](docs/errors.md) for
check order and what you can reuse after an error.

## 32-bit floats (main)

`Single` is a `Tensor` of 32-bit floats. It takes half the memory.

| Call | Result |
| --- | --- |
| `Single::new(shape, values)` | An array of the `Vec<f32>`, with every bit kept |
| `Single::from_tensor(&tensor)` | Each cell rounded once to the nearest 32-bit float, or the even one of two that are equally near. A cell that is too large becomes infinite |
| `Single::from_finite(&tensor)` | The same, but `Error::NonFinite` if a cell of the result would be infinite or NaN |
| `to_tensor()` | The same numbers in 64 bits. `Error::Shape` only if the axes before a zero multiply past `usize` |

It has the methods of `Tensor` from `reshape` to `sum`, with the same errors and order of steps, except
`matmul_with` and `fold_with`. Each step rounds to 32 bits. `Exp`, `Ln` and `Tanh` give the 32-bit float
nearest to a number within a part in 2⁵² of the real value, as [the contract](single_kernels/specs/Lib.antt) says.

The [32-bit tensor crate](singles/src/lib.rt) has the same
[termination conditions](#backends-main) as the 64-bit crate for the six
methods that use workers. All other methods prove termination unconditionally.

If the type of your data is known only when the program runs, wrap it in `Array::Single` or
`Array::Double`. Two types never mix by themselves:

| | 32 and 32 bits | 64 and 64 bits | Mixed |
| --- | --- | --- | --- |
| `matmul`, `combine` | 32-bit result | 64-bit result | `Error::Mismatch` |
| `map`, `fold` | 32-bit result | 64-bit result | |
| `record` on a [tape](#tape) | `Error::Mismatch`, and the tape stays as it was | Recorded | |
| Layers, training, solving, saved files | No | Yes | No |

`supports(operation, left, right)` gives the same answers. Convert with `to_single` or `to_double`. The
[example](examples/singles.rt) does this for scores.

Times for square tables on one thread, in microseconds. Both types [took turns](benches/singles.rt), on an Apple
M-series processor under translation:

| | 32 x 32 | 64 bits | 128 x 128 | 64 bits | 512 x 512 | 64 bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `matmul` | 2.1 | 3.9 | 115 | 224 | 7,063 | 12,812 |
| `combine` with `Add` | 0.1 | 0.2 | 2.0 | 4.5 | 35 | 73 |
| `fold_all` with `Sum` | 0.1 | 0.1 | 1.8 | 2.0 | 30 | 34 |
| `map` with `Exp` | 5.3 | 6.3 | 85 | 101 | 1,387 | 1,642 |

## 16-bit storage (main)

`Half` holds 16-bit floats, in the layout that IEEE 754 calls binary16. It only stores them. Every calculation
has 32 bits, so a sum of many cells doesn't lose what 16 bits can't hold.

| Call | Result |
| --- | --- |
| `Half::from_single(&single)` | Each cell rounded once to the nearest 16-bit float, or the even one of two that are equally near. From 65520 on it becomes infinite |
| `to_single()` | The same numbers in 32 bits. `Error::Shape` only if the axes before a zero multiply past `usize` |
| `matmul(&other, threads)` | A `Single`, with 16-bit cells and 32-bit products and sums. The errors are those of [`Tensor::matmul`](#tensor) |
| `shape()`, `bits()` | The shape, and the 16 bits of each cell as a `u16` |

A gradient often is too small or too large for 16 bits. `Scaler` handles both. You multiply the loss by its
scale, and `step` divides the gradient by it again:

| Call | Result |
| --- | --- |
| `Scaler::new(power, every)` | A scale of `2 ^ power`, at most 2¹²⁵. Usual values are 16 and 2000 |
| `scale()` | The number to multiply the loss by |
| `enlarge(&single)` | Each cell times the scale in 32 bits, and then rounded to 16 |
| `step(&mut adam, &mut weights, &gradient, threads)` | `Ok(true)` after a step of `SingleAdam` on 32-bit weights |
| | `Ok(false)` if a cell of the gradient is infinite or NaN. The weights and Adam's moments keep every bit, and the scale halves |
| | `Error::Mismatch` if the lengths differ. Nothing changes |
| `restore(&gradient)` | The gradient over the scale, for another optimizer, or `None` if a cell is infinite or NaN |

After `every` good steps in a row the scale doubles. Dividing by it is exact, which is
[proved](mixed/specs/Exact.antt) for every finite 16-bit float.

`SingleAdam`, `SingleMomentum`, `single_descent` and `single_descent_in_place` are the [optimizers](#optimizers)
for `Single`. The [tape](#tape) works with 64 bits and doesn't record a `Half`, so you write the backward products
yourself, as the [example](examples/mixed.rt) does.

Times in microseconds, [measured](benches/mixed.rt) on one thread of an Apple M-series processor under translation:

| | 32 x 32 | 128 x 128 | 512 x 512 |
| --- | ---: | ---: | ---: |
| `matmul` of 16-bit cells | 3.7 | 139 | 7,469 |
| `matmul` of 32-bit cells | 2.1 | 115 | 7,081 |
| `Half::from_single` | 1.2 | 18 | 301 |
| `to_single` | 0.8 | 13 | 204 |

## Backends (main)

`Backend` picks the kernels for one call of `matmul_with` or `fold_with`.

The [64-bit](tensors/src/lib.rt) and [32-bit](singles/src/lib.rt) tensor
methods below prove termination under the same conditions as their
[64-bit](workers/src/lib.rt) and [32-bit](single_workers/src/lib.rt) workers.
Their panic and result guarantees hold for every input. All other tensor
methods, including `Tensor::matmul_with`, prove termination unconditionally.

| Tensor or Single method | Worker call | Sufficient condition for termination |
| --- | --- | --- |
| `matmul`, `matmul_on` | `matmul` | Fewer than 8 rows, zero output columns, or a small product as defined below |
| `matmul_each` | `stack` | Zero matrices or the `matmul_on` condition for one product |
| `turned_matmul_on` | `turned_matmul` | Zero output rows or zero output columns |
| `combine_in_place`, `scale_in_place` | `zip_in`, `scale_in` | Fewer than 2 threads or fewer than 300,000 cells |

A small product has fewer than 100,000 cells in each of the left matrix
and the output. It also needs either fewer than 2 threads or fewer than
2,000,000 steps, computed as `rows * inner * cols`. For example, multiplying
a 20 × 30 matrix by a 30 × 40 matrix meets all three size bounds.
`matmul` uses one thread, so only the two cell bounds apply to its small
product case. Larger products can still use jobs even on one thread.

Within the workers, `within` and the three row and slice helpers terminate
for all valid inputs. `change` terminates for fewer than 2 threads, fewer
than `least` cells or empty input, provided the callback and its destructor
also terminate.

Six [worker setup functions](crew/src/lib.rt) now prove termination.
The crew constructs a helper and can open, close or take offers on its
board. The [slice code](pieces/src/lib.rt) splits the input into jobs
and constructs each job. Executing a job still depends on the callback
and the scheduler. The guarantee excludes waiting for locks or workers.

| Backend | Name | Kernels |
| --- | --- | --- |
| `Backend::Avx2` | `avx2` | Four and eight numbers at a time. `matmul`, `matmul_on` and `fold` use these |
| `Backend::Scalar` | `scalar` | One number at a time, in short loops. Slow, for comparing |

`Backend::named(name)` gives the backend with that exact name. It is `None` for any other name, such
as `neon` or `cuda`, so a setting never falls back to something else without telling you.

Both have the same contract, down to the order of the steps and each rounding. So do the products on
several threads. The theorems [`one-product` and `one-fold`](kernels/specs/Sums.antt) turn that into
equal numbers in every cell. Where a result is NaN, its bits can differ. The
[example](examples/backends.rt) compares them on your own numbers.

The whole library is still compiled for x86-64 with AVX2, so `Scalar` doesn't make it run on an
older or different processor.

## Matrix products with a shared pool (main)

The [optional tiles module](tiles/README.md) takes a borrowed
`threads::Pool`, two row-major slices and a tile height. Use
`tiles::checked_matmul` to reject invalid lengths and oversized
outputs before dispatch. The module keeps each dot product in kernel
order and leaves the pool available for other calls.

## `Tensor`

A shape and its cells in row-major order. A shape without axes has one cell.

| Method | Result |
| --- | --- |
| `Tensor::new(shape, values)` | An array, or `Error::Shape` if the values don't fill the shape or its size overflows |
| `shape()` | The length of each axis |
| `same_shape(&other)` | Whether both arrays have the same shape |
| `data()` | All cells in row-major order |
| `data_mut()` | The same cells, to change |
| `get(index)` | The cell at an index, or `None` outside the shape |
| `reshape(shape)` | The same cells in another shape, or `Error::Shape` |
| `matmul(&other)` | The product of two matrices, or `Error::Mismatch` if the shapes don't fit |
| `matmul_on(&other, threads)` | The same product, with its rows split over up to `threads` threads |
| `matmul_with(&other, backend)` | The same product with the kernels of your choice, on one thread. See [backends](#backends-main). On main |
| `turned_matmul_on(&other, threads)` | The same as `swap_axes(0, 1)` and then `matmul_on(&other, threads)`, without a copy of this matrix. On main |
| `matmul_each(&other, threads)` | The product of each two matrices at the same place. The last two axes are the matrices, and the axes before them must be the same in both arrays. `Error::Mismatch` if they aren't, or if the matrices don't fit |
| `combine(op, &other)` | `op` on each pair of cells. Shapes broadcast as in NumPy, or give `Error::Mismatch` |
| `combine_in_place(op, &other, threads)` | `combine`, written over this array on up to `threads` threads. It needs no new memory. `Error::Mismatch` if the shapes differ, and then the array stays as it was |
| `map(op)` | A function of each cell |
| `broadcast_to(shape)` | The array repeated to fill a larger shape, or `Error::Mismatch` if it doesn't fit |
| `scale(op, number)` | `op` on each cell and the number to its right |
| `scale_in_place(op, number, threads)` | `scale`, written over this array on up to `threads` threads |
| `swap_view(a, b)` (main) | A [read-only view](#read-only-views-main) with two axes exchanged |
| `slice_view(axis, start, end, step)` (main) | A [read-only view](#read-only-views-main) of a range along one axis |
| `swap_axes(a, b)` | A copy with two axes exchanged. For a matrix, `swap_axes(0, 1)` is its transpose. `Error::Mismatch` if there is no such axis |
| `slice(axis, start, end, step)` | A copy of the cells at `start`, `start + step` and so on before `end` on one axis. `Error::Mismatch` if there is no such axis, the range doesn't fit it, or the step is zero |
| `unslice(axis, start, end, step, shape)` | The reverse of `slice`: an array of shape `shape` with these cells where `slice` would take them from, and zeros everywhere else. `Error::Mismatch` if such a slice of `shape` would have another shape |
| `windows(axis, size, step)` | Each `size` neighbors along an axis, moving on by `step`. The axis counts the windows, and a new last axis holds the cells of each. `Error::Mismatch` if there is no such axis, `size` is zero or more than its length, or the step is zero |
| `unwindow(axis, step, shape)` | The reverse of `windows`: an array of shape `shape` where each place holds the sum of the window cells that lie on it. `Error::Mismatch` if such windows of `shape` would have another shape |
| `join(other, axis)` | This array and then the other along one axis. `Error::Mismatch` if there is no such axis or another axis differs |
| `fold(op, axis)` | The cells along an axis folded into one. The axis stays, with length one, so the result broadcasts against the array. `Error::Mismatch` if there is no such axis |
| `fold_with(op, axis, backend)` | The same fold with the kernels of your choice. On main |
| `mean(axis)` | The sum along an axis over its length. The axis stays, with length one |
| `sum_to(shape)` | The reverse of `broadcast_to`: cells that would repeat one cell of `shape` are added into it. `Error::Mismatch` if `shape` can't be repeated to fill the array |
| `fold_all(op)` | All cells folded into one |
| `sum()` | All cells added up. Eight running sums each take every eighth cell, and are then added in order with the cells that are left. An empty array gives zero |

`Error::Shape` also means that an array would have more cells than a `usize` can
count. An axis of length zero doesn't always prevent that, since the lengths are
multiplied one by one. The [proof coverage](CONTRIBUTING.md#when-a-call-fails)
says where the exact rules are.

Dividing by zero gives an infinity or
a NaN, as for any 64-bit float.

## Termination of storage and indexing operations (main)

Every call covered by the [ragged batch](ragged/proofs/Invariants.antt),
[coordinate](coordinates/proofs/Invariants.antt) and [byte storage](saves/proofs/Invariants.antt)
contracts is proved to finish. This includes validation of invalid offsets,
coordinates and truncated buffers. The storage guarantee covers processing
bytes in memory. File reads and writes have their own progress requirements.

## Ragged batches (main)

A [batch of sales](examples/ragged.rt) has one variable length per
store. `RaggedBatch::new(values, offsets)` takes flat `Vec<f64>` data
and one more offset than rows. Offsets start at zero, never decrease
and end at the value count. Adjacent equal offsets give an empty row.
For instance, `[0, 2, 2, 3]` describes two sales, no sales and one sale.

| Method | Result |
| --- | --- |
| `values()`, `offsets()`, `rows()` | The flat values, row boundaries and row count |
| `segment_sums()` | One sum per row in input order, starting from zero |
| `pad(width, fill)` | Row-major values and a Boolean mask. Valid positions come first in each row |
| `unpad(width, data, mask)` | The valid cells in their original order. The mask must agree with the offsets |
| `sum_backward(grad)` | Repeat each row's gradient once per value in that row |
| `pad_backward(width, grad)` | Gather only the gradients at the valid positions |

To call a dense operation, use `Tensor::new(vec![batch.rows(), width], data)`.
Keep the mask. A value equal to the fill still counts. Padding allocates
`rows × width` cells and flags. Use `segment_sums` when you only need totals.

`RaggedError` distinguishes invalid offsets, too little width, an
unrepresentable allocation size, a wrong input length and an inconsistent
mask. Size is checked before width, then input length, then mask.
These gradient operations are explicit. They do not add tape entries.

## Sparse coordinates (main)

For an [order table](examples/coordinates.rt) in which most orders
use only a few products, store just the lines. Add the optional Bazel
dependency `"@rattle_tensor//coordinates:coordinates"` alongside
`"@rattle_tensor//:tensor"` in a checkout containing this change.
Use `coordinates::Coordinates` and `tensor::Tensor`. The root library
has no dependency on this adapter or on Sparse Matrices.

| Call | Result |
| --- | --- |
| `Coordinates::new(rows, cols, entries)` | A two-axis table from `(row, column, value)` triples. Indices start at zero. An invalid coordinate returns `Error::Shape` |
| `matmul(&weights)` | Each entry `(i, j, v)` contributes `v * weights[j, k]` to output cell `[i, k]`. Weights have shape `[cols, width]` and the output has shape `[rows, width]` |
| `value_grad(&weights, &upstream)` | For each stored entry, dot the corresponding row of weights with the output gradient for its row. Returns one value per input entry in the original order |

Contributions accumulate in storage order with separate multiplication
and addition. Duplicate coordinates remain separate. Empty rows give
zero. Missing entries skip arithmetic, including when the corresponding
weight is infinite. An explicitly stored zero still multiplies the weight.

Wrong rank or incompatible axes give `Error::Mismatch`. The forward
pass refuses a result of 2⁶⁰ or more cells with `Error::Shape` before
allocating. Smaller arrays still require enough free memory. It never builds
a dense `rows × cols` input. The backward call takes an upstream tensor
with the same shape as the forward result. It computes gradients for
stored values only, outside the tape.

## Read-only views (main)

Use `tensor::View` to inspect a batch or transpose a matrix without copying
its cells. [The batch example](examples/views.rt) reads a channel after
exchanging axes and then packs every other sample from the original batch.

`tensor.swap_view(a, b)` and `tensor.slice_view(axis, start, end, step)`
borrow the tensor's data and allocate shape and stride metadata proportional
to its rank. Each uses the same axes, end-exclusive ranges and errors as
its copying counterpart. A step must be positive. Computing strides can
return `Error::Shape` even for an empty input if trailing lengths overflow.
Create views directly from a tensor. They keep it borrowed while in use.

| Method | Result |
| --- | --- |
| `shape()` | The lengths of the view's axes |
| `get(index)` | The original cell at the selected position, or `None` if the rank or any coordinate is out of range |
| `materialize()` | A new row-major `Tensor` holding just the selected cells |
| `materialize_up_to(limit)` | The same copy if each running product of the axis lengths fits in `usize` and the final count is at most `limit`. Otherwise `Error::Shape` before allocating the output cells. |

## Broadcast matrix products (main)

`matmul_broadcast(&left, &right, threads)` pairs stacks of matrices by
broadcasting their leading axes. For example, `[2, 1, 3, 4]` times `[5, 4, 6]`
gives `[2, 5, 3, 6]`. Each of two matrices on the left meets all five on the
right. Try [a smaller example](examples/batches.rt) with `./run examples/batches.rt`.

Each input needs at least two axes. The last length on the left must equal
the second to last on the right. Align the remaining batch axes from the
right, treating a missing axis as length one. Equal lengths fit, and a
length of one can expand to any length, including zero. Any other pairing
returns `Error::Mismatch`, as do rank and inner length errors.

The function checks the output and both expanded sizes before copying the
inputs. A size check that overflows returns `Error::Shape`. For `n` products
of `[m, k]` by `[k, p]`, the copies take `8 × n × (m × k + k × p)` bytes of
cell storage in addition to the output. Use `matmul_each` for matching
batches to avoid both copies. The strict `Tape::matmul_each` also takes matched batches.

For training, use `matmul_broadcast_on_tape(&mut tape, a, b, threads)` with
two tape positions. It checks both positions and the same three sizes as
`matmul_broadcast`, then records two `broadcast_to` steps and one `matmul_each`.
If the final product fails, both expansions remain on the tape.

For an incoming change `G` and expanded inputs `A`, `B`, the reverse pass
forms `G Bᵀ` and `Aᵀ G` for each pair of matrices. It then uses `sum_to`
to reduce repeated axes to each original input shape, from first to last.
For the example above, the left gradient sums over five matrices and the
right over two. The [training example](examples/batch_training.rt) checks
both gradients and uses one of them to reduce a squared loss.

## Shared weights (main)

Use `matmul_shared(&input, &weights, threads)` to multiply every matrix in
`[..., rows, inner]` by one `[inner, cols]` matrix. The result has shape
`[..., rows, cols]`. For example, a batch of two rows with two features each
can share a [projection to three features](examples/shared.rt).

The function returns `Error::Mismatch` if the input has fewer than two axes,
the weights have anything other than two axes, or the inner lengths differ.
It checks these first, then counts the output cells, even when `inner` is zero.
It uses `broadcast_to` to copy the weights before calling `matmul_each`. For
`n` matrices, these copies take `8 × n × inner × cols` bytes of cell storage
in addition to the output. A failed size check returns `Error::Shape`.
This call runs outside the tape.

## Solving equations

On main, all 14 public functions in [solving](solving/src/lib.rt) prove
termination, including the determinant, eigenvector and singular vector
derivatives. An iteration can finish by reporting an error. The proof
does not establish numerical accuracy or convergence.

These take arrays with two axes. `b` can also be a vector, an array with one axis.

| Call | Result |
| --- | --- |
| `solve(&a, &b)` | The array whose product with the square matrix `a` is `b`, in the shape of `b`. Each column of a matrix `b` is solved on its own |
| `inverse(&a)` | The matrix whose product with `a` is the identity |
| `determinant(&a)` | The determinant. Zero where `solve` would give `Error::Singular` |
| `determinant_gradient(&a)` (main) | The cofactor matrix of `a`, in the same shape, even when `a` is singular |
| `slogdet(&a)` (main) | For a square matrix, the sign and the natural log of the absolute determinant, both `f64`. A singular matrix gives `(0.0, f64::NEG_INFINITY)` and shape `[0, 0]` gives `(1.0, 0.0)` |
| `least_squares(&a, &b)` | The vector whose product with `a` is nearest to the vector `b`. If several are, the shortest of them |
| `pseudo_inverse(&a)` | The Moore-Penrose inverse. Its product with a matrix solves least squares for each column |
| `svd(&a)` | For shape `[m, n]`, returns `(left, values, right)` with shapes `[m, k]`, `[k]` and `[n, k]`, where `k = min(m, n)`. Values are largest first. Column `j` of each matrix belongs to value `j` |
| [`left_singular_vector_gradient(&a, &g)`](examples/left_singular_vector_gradient.rt) (main) | Pass a gradient on the left columns of `svd` back to a matrix with distinct nonzero singular values. For `a` of shape `[m, n]`, give `g` of shape `[m, min(m, n)]` and get a result of shape `[m, n]` |
| [`right_singular_vector_gradient(&a, &g)`](examples/right_singular_vector_gradient.rt) (main) | Pass a gradient on the right columns of `svd` back to a matrix with distinct nonzero singular values. For `a` of shape `[m, n]`, give `g` of shape `[n, min(m, n)]` and get a result of shape `[m, n]` |
| `eigen(&a)` | For a symmetric matrix of shape `[n, n]`, returns `(values, vectors)` with shapes `[n]` and `[n, n]`. Values are smallest first. Column `j` belongs to value `j`. Only the lower triangle is read |
| [`eigenvector_gradient(&a, &g)`](examples/eigenvector_gradient.rt) (main) | For a symmetric matrix with distinct eigenvalues, pass a gradient on its eigenvector columns back to the matrix. Both inputs and the result have shape `[n, n]` |
| `rank(&a)` | How many columns are not combinations of others, to within rounding |

| Error | When |
| --- | --- |
| `Error::Mismatch` | The shapes don't fit, or `a` isn't square where it has to be |
| `Error::Singular` | In `solve` and `inverse`, some columns are combinations of others, or are to within rounding. In `eigenvector_gradient`, two computed eigenvalues are equal. In either singular vector gradient, a computed singular value is zero or repeated |
| `Error::NonFinite` | A number on the way to the answer is infinite or NaN |
| `Error::NoConvergence` | The singular value or eigenvalue algorithm reached its iteration limit |

On main, [`determinant_gradient`](examples/determinant_gradient.rt) checks
that `a` is square, then rejects any infinite or NaN input with
`Error::NonFinite`. At row `i`, column `j`, delete that row and column,
take the determinant and negate it if `i + j` is odd. For a single cell
the gradient is one, even at zero. Shape `[0, 0]` gives an empty gradient.

This method is for small matrices. Computing n² minors takes O(n⁵) work
and O(n²) space. Each minor uses the same pivoting as `determinant`.
Elimination can lose accuracy or give `Error::NonFinite`. The product
of the pivots can overflow or underflow without an error.

On main, [`slogdet`](examples/slogdet.rt) checks the shape first and rejects any
infinite or NaN input with `Error::NonFinite`, even for a singular matrix.
Summing the logs of the absolute pivots avoids overflow and underflow in
their product. Elimination can still overflow or lose accuracy near singularity.

`solve` can give a far-off answer for a matrix that is close to singular, without an
error. `least_squares`, `pseudo_inverse` and `rank` count a singular value as zero up to
2^-52 times the largest one times the longer side.

### Gradients through left singular vectors

On main, `left_singular_vector_gradient(&a, &g)` recomputes
`(U, s, V) = svd(&a)`. Give it the derivative of a scalar loss with respect
to `U`, keeping the signs and descending order returned by `svd`. The
[example](examples/left_singular_vector_gradient.rt) squares a projection
so the loss is unchanged by a column sign flip. For a signed loss, keep
the signs locally consistent.

For an input of shape `[m, n]`, let `k = min(m, n)`. Give `g` of shape `[m, k]`.
The function computes `B = Uᵀ g` and a square matrix `H` with
zero diagonal and off-diagonal entries
`H[i,j] = ((B[i,j] - B[j,i]) / (s[j] - s[i])) * (s[j] / (s[j] + s[i]))`.

For a square or wide matrix the result is `(U H) Vᵀ`. When `m > n`, the columns
of `U` span only part of the observation space. The function computes the
remaining component `R = g - U B`, divides each column `R[:, j]` by `s[j]`,
adds those columns to `U H` and multiplies the sum by `Vᵀ`. The
[observation example](examples/observation_direction.rt) shows a change
that comes entirely from this component.

Each input cell varies independently. A matrix with no rows or no columns
gives an empty gradient. A nonzero row vector gives a zero left gradient.

### Gradients through right singular vectors

On main, `right_singular_vector_gradient(&a, &g)` takes the derivative
of a scalar loss with respect to `V` from `svd(&a)`. Keep the signs and
column order returned by that call. The [feature direction example](examples/right_singular_vector_gradient.rt)
measures how one observation changes a squared projection.

For an input of shape `[m, n]`, supply `g` of shape `[n, min(m, n)]`.
The function computes `B = Vᵀ g` and builds `H` with the
[same formula](#gradients-through-left-singular-vectors).
For a square or tall matrix, the right basis spans all `n` features
and the result is `(U Hᵀ) Vᵀ`.

For a wide matrix, compute the remaining component `R = g - V B` and
divide each column `R[:, j]` by `s[j]`. Add these columns to `V H` to
get `C`. The result is `U Cᵀ`. The [wide example](examples/wide_directions.rt)
compares the two gradients when there are more features than observations.

A matrix with no rows or no columns gives an empty gradient.
A nonzero column vector gives a zero right gradient.

### Singular vector gradient errors

Both functions give `Error::Mismatch` for a wrong shape. They check the
finiteness of `g` next. Errors from `svd` pass
through. In row-major order, a zero value on the diagonal or an equal
pair off the diagonal gives `Error::Singular`, even for zero `g`. An
overflowing pair sum or a nonfinite output gives `Error::NonFinite`.
These tests use the computed singular values directly, without the cutoff
used by `rank`. Rounding can split a repeated value or mask a zero.
Small gaps can make the result large or inaccurate.

### Gradients through eigenvectors

On main, call `eigenvector_gradient(&a, &g)` with the derivative of a
scalar loss with respect to the columns of `Q` from `eigen(&a)`. Keep the
same signs and ascending eigenvalue order. Each column can flip sign
between calls on nearby matrices. A loss such as a squared projection is
independent of that choice. For a signed loss, follow a locally consistent
choice of signs.

The function recomputes `eigen` using only the lower triangle of `a`.
For eigenvalues `λ`, it forms `B = Qᵀ g` and a matrix `H` with zero diagonal.
Off the diagonal,
`H[i,j] = ((B[i,j] - B[j,i]) / (λ[j] - λ[i])) * 0.5`.
It returns `(Q H) Qᵀ`. The gradient is for symmetric changes. Mirrored
entries can differ by rounding. Add them to get the derivative for their
shared parameter.
A single cell gives zero, and shape `[0, 0]` gives an empty gradient.

The shapes are checked first, then `g` must be finite. Errors from `eigen`
pass through. Off-diagonal pairs are checked in row-major order. Equal
computed eigenvalues give `Error::Singular`, even for a zero change.
An infinite gap or a nonfinite result gives `Error::NonFinite`. Small
nonzero gaps are used as they stand and can amplify rounding errors.
Even a repeated eigenvalue can split into nearby values when rounded.
Use [`Tape::eigenvectors`](#tape) to compute the incoming gradient `g`
from later operations on the tape.

## Gradient termination

The [gradient helpers](gradients/src/lib.rt) prove termination for the
backward passes through elementwise maps, binary operations, sums,
concatenation, slicing and windows. These guarantees cover the helpers
themselves. They do not cover a complete tape traversal.

Twelve functions retain panic freedom without a termination guarantee.
These include matrix products and peak gradients that schedule work,
as well as derivatives that call the linear solver.

## `Tape`

Records operations on arrays. Each array has a place, counted from zero, and
operations take and return places.

The [tape](tapes/src/lib.rt) proves termination for recording inputs,
elementwise operations and shape changes. The backward pass can reach worker-backed
matrix products, so it has no general termination guarantee.
The [runtime array](arrays/src/lib.rt) operations prove termination for
both precisions except for `Array::matmul`, which needs worker progress.

| Method | Result |
| --- | --- |
| `Tape::new()` | A tape without arrays |
| `input(value)` | The place of an array that isn't made from others |
| `constant(value)` | The place of an array that needs no gradient, such as the data to learn from. `backward` spends no time on it |
| `map(op, x)` | The place of a function of each cell |
| `combine(op, a, b)` | The place of `op` on each pair of cells, with broadcasting |
| `matmul(a, b, threads)` | The place of a matrix product |
| `sum(x, axis)` | The place of a sum along an axis. The axis stays, with length one |
| `largest(x, axis)`, `smallest(x, axis)` | The place of the largest or smallest number along an axis. The axis stays, with length one. Cells that are equally large share the gradient equally |
| `broadcast_to(x, shape)` (main) | Repeat the array at `x` to fill `shape`. The reverse pass sums repeated contributions back to the original shape. |
| `reshape(x, shape)` | The place of the same cells in another shape |
| `swap_axes(x, a, b)` | The place of a copy with two axes exchanged |
| `join(a, b, axis)` | The place of one array and then another along an axis |
| `slice(x, axis, start, end, step)` | The place of a range of an axis, with a step |
| `unslice(x, axis, start, end, step, shape)` | The place of an array of zeros with the cells of `x` where `slice` would take them from |
| `windows(x, axis, size, step)` | The place of each `size` neighbors along an axis |
| `matmul_each(a, b, threads)` | The place of the products of each two matrices at the same place |
| `solve(a, b)` | The place of the array whose product with the square matrix at `a` is the one at `b` |
| `inverse(x)` | The place of the inverse of a matrix |
| `determinant(x)` | The place of the determinant, as an array without axes |
| [`logabsdet(x)`](examples/slogdet.rt) (main) | The place of the natural log of the absolute determinant, as an array without axes |
| `singular_values(x)` | The place of the singular values of a matrix, largest first. The left and right vectors are at the two places before it, as constants |
| [`svd(x)`](examples/svd_loss.rt) (main) | Three differentiable places `(u, s, v)` for the thin left columns, singular values and thin right columns of a matrix |
| `eigenvalues(x)` | The place of the eigenvalues of a symmetric matrix, smallest first. The vectors are at the place before it, as a constant |
| [`eigenvectors(x)`](examples/eigenvector_gradient.rt) (main) | One new place for the eigenvector columns of a symmetric matrix, in the same order and with the same signs as `eigen` |
| `value(place)` | The array at a place, or `None` |
| `backward(place, threads)` | How the array at `place` changes with each array on the tape. It must have one cell, or the result is `Error::Shape`. The starting place gets a gradient of one, even if it holds a constant. Other constants and unused arrays get `None` |
| [`backward_with_cofactors(place, threads)`](examples/determinant_gradient.rt) (main) | As `backward`, with a cofactor calculation when a determinant's matrix has no inverse |

A primitive tape operation checks the place before applying the underlying
tensor operation. An unknown place gives `Error::Mismatch`. The accessor
`value` returns `None` for that case. A failed primitive leaves the tape
unchanged. A composite call such as `dense` can leave earlier steps on the
tape, as shown by the [failure example](examples/failure.rt).

`Relu` and `Abs` have slope zero at zero, and
comparisons have slope zero everywhere. When both cells are equal, `Max` and
`Min` pass the whole change to the right one. If a line holds only NaNs, its
gradient through `largest` or `smallest` is NaN too.

`solve`, `inverse` and `determinant` give the errors under
[Solving equations](#solving-equations). `backward` through `solve` solves once more, with
the axes of the matrix exchanged. Rounding can make that system `Singular` when the first
one just wasn't.

For `determinant`, `backward` multiplies the inverse transpose by the change
times the recorded determinant. It gives `Error::Singular` if the matrix has
no inverse. On main, use `backward_with_cofactors` for small matrices that
can be singular. When the inverse gives `Error::Singular`, the tape
multiplies each cell of [`determinant_gradient(&a)`](#solving-equations)
by the incoming change. This takes O(n⁵) work and O(n²) space. Errors from
the minors, such as `Error::NonFinite`, pass through to the caller.
All other steps follow the same rules as `backward`.

Both methods use the inverse when it succeeds. If the determinant overflows
or underflows, the gradient can be lost. Call `determinant_gradient(&a)`
directly to use cofactors even for invertible matrices.

On main, `logabsdet` records the second result of `slogdet` for either sign.
A missing pivot gives `Error::Singular` before anything is recorded.
The same shape and finiteness checks as in `slogdet` apply first.
The empty square gives zero and its gradient has shape `[0, 0]`.

For a matrix `A` and incoming scalar `g`, `backward` multiplies each cell of
the transpose of `inverse(A)` by `g`. Neither pass forms the determinant.
Near singularity the inverse can still lose accuracy, and the inverse or
the scaled entries can overflow.

`singular_values` and `eigenvalues` differentiate the values and hold the
vectors constant. At a repeated value, the result depends on the vectors
the algorithm chose.
For `eigenvalues`, the gradient assumes symmetric changes. Each off-diagonal
cell and its mirror receive half the change for the pair, up to rounding.

On main, `let (u, s, v) = tape.svd(x)?;` records one decomposition.
For an input of shape `[m, n]`, let `k = min(m, n)`. The three results have
shapes `[m, k]`, `[k]` and `[n, k]`, in the same order and with the same
column signs as the standalone `svd`. An error leaves the tape unchanged.

Both backward methods add active contributions to `x` in the order
`s`, `v`, `u`. The values path uses the recorded columns. Each active
vector path recomputes the decomposition through the standalone
[right](#gradients-through-right-singular-vectors) or
[left](#gradients-through-left-singular-vectors) gradient. A constant
input or an unused set of columns skips its vector gradient. A used
set with zero incoming change still requires distinct nonzero computed
singular values and can give `Error::Singular`. Small gaps can amplify
rounding. The [loss example](examples/svd_loss.rt) uses squared loadings
to make the loss independent of column signs.

`eigenvectors` reads the lower triangle and accepts repeated eigenvalues
on the forward pass. Both backward methods pass the accumulated change
of the columns to [`eigenvector_gradient`](#gradients-through-eigenvectors).
It recomputes the decomposition and assumes symmetric changes. Equal
computed eigenvalues give `Error::Singular` even for a zero change.
The tape skips this calculation when `x` is constant or the loss does
not use the result of `eigenvectors`. For a loss using both the values
and the vectors, call `eigenvalues(x)` and `eigenvectors(x)` separately
on the same input.

On main, code matching the public `tapes::Step` enum exhaustively must
also handle `Step::Eigenvectors(x)`, `Step::Repeated(x)` and
`Step::SingularVectors(x, left)`. The flag is true for the left basis
and false for the right. The `tensor` crate exports `Tape` alone from `tapes`.

On the values path a zero singular value contributes zero when its incoming
gradient is finite.
For example, taking the square root of that value gives an infinite slope.
Multiplying a zero vector entry by infinity can then spread NaNs through
the input gradient.

## Layers and losses

Parameter lookup and saving and loading an Adam model terminate. Matrix
products and scheduled optimizer steps still depend on worker progress.

Calls taking `&mut tape` record operations and return the place of the result.
After an error, the tape may hold some arrays that the result didn't get to use.

| Call | Result |
| --- | --- |
| `matmul_broadcast_on_tape(&mut tape, a, b, threads)` (main) | The place of a [broadcast matrix product](#broadcast-matrix-products-main) |
| `dense(&mut tape, x, weights, start, threads)` | `x` times `weights`, plus `start` |
| `layer_norm(&mut tape, x, gain, start, small)` | `x` less its mean along the last axis, over the square root of its variance there plus `small`, usually 0.00001. Then that times `gain`, plus `start`. `Error::Mismatch` if `x` has no axes |
| `conv2d(&mut tape, x, weights, start, step, edge, threads)` | A convolution. `x` has the axes image, channel, row and column, and `weights` has filter, channel, row and column. The filters move by `step` cells over the images with `edge` zeros on each side. The result has the axes image, filter, row and column. `start` is added to it, so `[filters, 1, 1]` is one number for each filter |
| `max_pool2d(&mut tape, x, size, step)` | The largest cell of each window of `size` by `size` cells, moving on by `step`. `x` has four axes, as for `conv2d` |
| `mean_pool2d(&mut tape, x, size, step)` | The mean of each such window |
| `pad(&mut tape, x, axis, before, after)` | Zeros before and after the cells along an axis |
| `flatten(&mut tape, x, split)` | A table with a row for each place of the axes before `split`, and the other axes in its rows |
| `mean_squares(&mut tape, guess, want)` | The mean squared difference between two tables of the same shape |
| `cross_entropy(&mut tape, scores, want)` | The mean over rows of the cross-entropy between scores and wanted shares. Each row of `want` should add up to one. Large scores don't overflow |
| `softmax(&scores)` | Each row of a table as shares that add up to about one |
| `random(shape, limit, seed)` | Numbers from `-limit` to `limit`. The same seed gives the same numbers. Not for secrets |

Both losses give `Error::Mismatch` if the two tables have different shapes, even if the shapes would broadcast.

## Named parameters (main)

`Parameters` owns a small collection of trainable tensors. Use nonempty,
case-sensitive byte names such as `b"encoder.weight"`. The
[restore example](examples/restore.rt) trains a slope and bias on a tape,
saves them together and restores them after replacing both.

| Call | Result |
| --- | --- |
| `Parameters::new()` | An empty collection |
| `model.insert(name, tensor)` | Register a new name. An empty or duplicate name gives `Error::Mismatch`. |
| `model.get(name)` | A borrowed tensor, or `None` for an unknown name |
| `model.replace(name, tensor)` | Update one parameter. The name must exist and the entire shape must match, even if the cell counts agree. |
| `model.index(name)`, `model.entry(i)`, `model.len()` | The place of a name, the name and tensor at a place, and how many there are |
| `model.descend(&changes, rate, threads)` | Take `rate` times each gradient off the parameter at the same place. `changes` is what `Tape::backward` returns for a tape that starts with the parameters. `AdamModel::follow` does the same with Adam. |
| `model.clone()` | An independent in-memory copy of all names and tensors |
| `model.restore(saved)` | Consume a snapshot. Check both sets of names and all shapes before replacing any tensor. Registration order can differ. |

A missing name, an unexpected name or a shape mismatch during restore
gives `Error::Mismatch` and leaves every parameter unchanged. To keep
a snapshot for another restore, pass `saved.clone()`. Lookups scan the
collection. Restore compares names in both directions and can take
quadratic time in the number of tensors.

**This snapshot covers model parameters only.** Use it to recover a
model for prediction. Exact training continuation also needs matching
optimizer state, epoch progress and any other caller state. Keep those
separately or use an [Adam checkpoint](#resuming-adam-main). When
restarting with fresh optimizer state, construct new optimizers from
the restored tensors.

## Ordered batches (main)

Create one `Epoch` per pass through the data. It borrows both arrays.
The [regression example](examples/fit.rt) uses the same loop for training
and evaluation, skipping the optimizer step during evaluation.

| Call | Result |
| --- | --- |
| `Epoch::new(&inputs, &targets, size)` | Start at row zero. A zero batch size, a scalar, an empty first axis or different first-axis lengths give `Error::Mismatch`. The other axes can differ. |
| [`epoch.run(&mut state, &step)`](examples/fit.rt) | Run the remaining batches in order until a pause, an error or completion. Returns `Ok(Some(mean))` for a complete pass and `Ok(None)` for a pause. |
| `epoch.batch()` | Copy the next matching pair of first-axis slices in input order, up to `size` rows. Returns `Ok(None)` at the end. Slice errors pass through. |
| `epoch.record(mean)` | Supply the current batch's mean loss as an `f64`. Add the mean times the actual number of rows to the running total and advance by that many rows. |
| `epoch.seen()` | Number of rows covered by successful calls to `record`. |
| `epoch.mean()` | Divide the total by the number of rows after the final batch. An incomplete pass gives `Error::Mismatch`. |

Reading a batch again before calling `record` returns the same rows.
A nonfinite total gives `Error::NonFinite`, including when multiplying a
large finite loss by the batch length overflows. Recording after the end
gives `Error::Mismatch`. Both errors leave the epoch unchanged. The caller
supplies one mean per batch and owns any model or optimizer updates.
For example, means of 1, 2 and 9 on batches of 2, 2 and 1 rows give
`(2 × 1 + 2 × 2 + 1 × 9) / 5 = 3`.

### Training and evaluation callbacks

`Epoch::run` terminates if the `step` callback terminates on every input.
Each successful batch reduces the number of rows left. A callback that
uses worker-backed products still depends on worker progress.

`run` calls `step(&mut state, first_row, inputs, targets)` with a zero-based
starting row and two owned batch tensors. Put the model and any optimizer
in `state`. Use the same state across passes to retain Adam or momentum
history. The [fit example](examples/fit.rt) updates a slope during training
and skips that update during evaluation.

Return `Ok((mean, true))` to record a batch mean and continue. Returning
`Ok((mean, false))` records the mean and pauses if rows remain. Call
`run` again to resume at the next row. A pause request on the last batch
returns the completed mean. Running a completed epoch returns that same
mean without calling `step`.

A slice error prevents the callback. A callback error or a nonfinite
weighted total leaves that batch pending. All previous batches stay
recorded. **Callback changes to your state are retained even on error.**
Before retrying, restore any changes that should happen only once.
Use `batch` and `record` directly when an update needs to wait for loss
validation. For proved callers, the callback must accept all arguments
and exclude panics. Its postcondition describes the changes to its state.

## Resuming Adam (main)

The [resume example](examples/resume.rt) pauses after four rows, moves
the trained model into a checkpoint, then finishes the last batch in a
new epoch. It checks the resulting weight and mean against an uninterrupted
run.

| Call | Result |
| --- | --- |
| `AdamModel::new()` | Start an empty model. |
| `model.insert(name, tensor, rate)` | Register a nonempty, unique byte name and start a separate Adam optimizer for that tensor. |
| `model.parameters()` | Borrow the [named tensors](#named-parameters-main) for prediction or recording on a tape. |
| `model.step(name, &gradient, threads)` | Update one tensor and its Adam history. An unknown name or a different gradient shape gives `Error::Mismatch` without an update. |
| `epoch.checkpoint(model)` | Move the model into an owned in-memory `AdamCheckpoint`. Pass `model.clone()` to keep training the current model. |
| `epoch.resume(&mut model, saved)` | Consume the checkpoint. Restore the model, row position and weighted loss total together. |
| `saved.to_bytes()` | The checkpoint as bytes, to keep in a file. |
| `AdamCheckpoint::from_bytes(&bytes)` | The checkpoint that `to_bytes` wrote. Any other bytes give `Error::Mismatch`. |

Save at a successful batch boundary, after both the parameter updates
and the batch loss have been recorded. To resume, register the expected
parameters and construct an epoch over the **same data in the same order**.
The input and target shapes, batch size, parameter names and full parameter
shapes must match. Otherwise `resume` returns `Error::Mismatch` and leaves
both the epoch and model unchanged. Parameter registration order may differ.

The checkpoint restores the saved learning rates, both moment estimates
and the two accumulated decay factors used for Adam's bias correction.
It contains no dataset, shuffle order or other callback state. Equal shapes
cannot detect changed data. A [`Snapshot`](#training-loops-main) also keeps the
shuffle order and a note of your own.

### Checkpoint files

The [file example](examples/save_file.rt) saves after one batch, reads the
file back and ends with the same weights as a run without a stop.

Every number keeps its exact bits, negative zero and NaN included. Reading
back gives the same checkpoint. The one exception is an array without cells
whose other axes multiply past 64 bits, which is refused.

`from_bytes` returns `Error::Mismatch` for a file that is cut short or has
bytes left over, an unknown version, an empty or repeated name, a shape that
does not fit its values, Adam moments of another length, or more rows seen
than there are. Lengths are checked before memory is taken. There is no
checksum, so a changed bit inside a number gives a different number.

The file is `RTC1`, then these parts in order. Counts and floats take eight
bytes with the lowest first. A list or a name starts with its length.

| Part | Holds |
| --- | --- |
| Progress | Rows, batch size, rows seen, weighted loss total |
| Shapes | The shape of the inputs, then of the targets |
| Model | The number of parameters, then each one |
| One parameter | Name, shape, values, rate, both decay factors, both moments |

## Training loops (main)

`Fit::run`, `evaluate` and `predict` have termination guarantees when the
callbacks they take terminate on every input. A completed training pass adds
a mean and a successful evaluation batch advances the row count. A callback
that runs backpropagation or a worker update still needs its own progress
guarantee.

[The example](examples/training_loop.rt) trains a small network over shuffled
rows, scores held-out rows after each epoch, keeps the best weights, saves to a
file, goes on from it and stops early.

| Call | Result |
| --- | --- |
| `Fit::new(&inputs, &targets, size, seed)` | Training in batches of `size` rows. With `Some(seed)`, each epoch has its own order. With `None`, the rows stay in order. |
| `fit.run(&mut state, &inputs, &targets, epochs, &step, &after)` | Train until `epochs` epochs are done, counting earlier calls. |
| `fit.means()`, `fit.seen()` | The mean loss of each finished epoch, and the rows done in the current one. |
| `learn(&mut model, x, y, &network, &loss, threads)` | One Adam step on one batch. Returns the loss before the step. |
| `learn_by_descent(&mut parameters, rate, x, y, &network, &loss, threads)` | The same with plain descent. |
| `evaluate(&parameters, &inputs, &targets, size, &network, &loss)` | The mean loss over all rows, without learning. |
| `predict(&parameters, &inputs, size, &network)` | The output for all rows. |
| `shuffled(count, seed)` | The numbers below `count` in an order that the seed decides. |
| `take_rows(&table, &rows)` | These rows of the first axis, in this order. A row may come twice. |
| `snapshot.to_bytes()`, `Snapshot::from_bytes(&bytes)` | The model, the `Fit` and a note of your own as bytes, and back. |

`network(tape, places, input)` records the network and returns the place of its
output. `places.of(name)` finds a parameter. `loss(tape, output, targets)`
records one cell, as `mean_squares` and `cross_entropy` do.

`step(state, first_row, x, y)` returns the mean loss of its batch and whether to
go on. `after(state, epoch, mean)` runs when an epoch ends and returns whether
to go on. `run` returns:

- `Complete`: all epochs are done.
- `Stopped`: `after` said to stop. That epoch counts.
- `Paused`: `step` said to stop before the end of an epoch. Another call goes on at the next batch.

After an error, another call goes on at the same place. An epoch whose `after`
failed isn't done yet, so `after` runs again. What a callback changed in `state`
before its error stays.

The shuffle swaps each place with an earlier one or itself, chosen by a
remainder of a 64-bit number, so the tiny bias of a remainder is there. An epoch
with a seed holds a second copy of the data while it runs.

A snapshot has no data in it. Pass the same data after a restart: `run` checks
only the shapes. The file is `RTR1`, the `Fit`, the note and the model.

## Training on several workers (main)

Delivering a message and saving or loading a round terminate. Aggregating
the gradients and committing an update still require worker progress.

[`Rounds`](examples/together.rt) keeps one model that a fixed number of workers
train together. For each step every worker finds the gradients of its own rows.
`Rounds` adds them up in the order of the workers, divides by their number and
takes one step with Adam.

| Call | Result |
| --- | --- |
| `gradients(&parameters, x, y, &network, &loss, threads)` | For a worker: the gradient of each parameter, and the loss. Nothing is updated. |
| `Message { step, worker, changes }` | What a worker sends back. `to_bytes` and `Message::from_bytes` keep every bit. |
| `Rounds::new(model, workers)` | Start at step 0. |
| `rounds.model()`, `step()`, `workers()` | What to send to the workers, and how many there are. |
| `rounds.deliver(message)` | `Reply::Taken`, or why the message changed nothing: `Late`, `Early`, `Unknown`, `Repeated` or `Unfit`. |
| `rounds.missing()` | The first worker that hasn't answered this step. Ask it again. |
| `rounds.commit(threads)` | One update once everyone has answered. `Err(Held::Waiting)` changes nothing. |
| `rounds.save()`, `Rounds::load(&bytes, workers)` | The model, its Adam histories and the step. Another number of workers gives `Error::Mismatch`. |

Messages can be lost, come twice, late or in any order, and the program can
stop at any moment and go on from its last save. The model is still the one from
training without faults. [That is proved](rounds/specs/Runs.antt) for every such
history, if each worker gives gradients for the parameters of the step it names.
The proof leaves the bits of a NaN open.

Sending the bytes is up to you, and so is asking a worker again. `Rounds` can't
tell a wrong gradient of the right shape from a good one. If it restarts from an
older save, messages of steps after it are `Early` and come again later. Give
each worker the same number of rows, or the mean is not that of the whole batch.

## Exported networks (main)

Saving and loading a `Program` terminate, including rejection of invalid
bytes. Building a program from a tape also runs it. Neither that operation
nor execution in general has a termination proof for worker-backed products.

[The example](examples/export.rt) trains an image classifier, exports it and
runs the file without the network's code.

| Call | Result |
| --- | --- |
| `export(&parameters, &sample, &network)` | The operations that `network` records for this sample, with the weights that they use. |
| `Program::from_tape(&tape, input, output)` | The same from a tape of your own: the operations up to `output`, with the array at `input` as the input. |
| `program.run(&input, threads)` | The output for this input, with the same bits as the network gives. |
| `program.to_bytes()`, `Program::from_bytes(&bytes)` | The program as bytes, and back. |
| `program.shape()`, `program.parts()`, `program.output()` | The shape of the input, each operation as a `Part`, and the place of the operation whose array is the output. |
| `unsupported(&tape, output)` | The place of the first operation that can't be exported, if there is one. |

Before you get a program, it is run once on the sample. If the output differs in
any bit, the result is `Error::Mismatch`.

- A program takes inputs of one shape, the batch size included. Export with a sample of the size that you will use.
- Shapes and choices that `network` makes from the data are fixed to those for the sample.
- Everything recorded before the output stays in the program, also what the output doesn't use. A loss after it is left out.
- Solving, inverses, determinants, singular values and eigenvalues can't be exported.
- Each run copies the weights once.

### The file

All numbers are whole numbers of eight bytes, lowest byte first. A list is its
length and then its numbers. The file is `RTG1`, the list of the input's axis
lengths, the place of the output, the number of operations and then each
operation as a list. An operation's place is its position, from zero, and it only
uses earlier places. After the list of a weight come its axis lengths as a
list, the number of cells and each cell as a 64-bit float.

| List | Operation |
| --- | --- |
| 0 | The input |
| 1 | A weight, which follows |
| 2, function, a | A function of each cell: 0 negate, 1 absolute value, 2 square root, 3 exponential, 4 natural logarithm, 5 tanh, 6 sigmoid, 7 relu |
| 3, operation, a, b | Two arrays cell by cell, with broadcasting: 0 add, 1 subtract, 2 multiply, 3 divide, 4 larger, 5 smaller, 6 less, 7 at most, 8 equal |
| 4, a, b | Matrix product |
| 5, a, b | Matrix product of each pair in two stacks |
| 6, fold, axis, a | Fold along an axis, which is dropped: 0 sum, 1 largest, 2 smallest |
| 7, a, shape | The same cells in another shape |
| 8, a, shape | Broadcast to a shape |
| 9, first, second, a | Two axes swapped |
| 10, axis, a, b | Joined along an axis |
| 11, axis, start, end, step, a | Every `step`th part of an axis |
| 12, axis, size, step, a | Windows of an axis. The cells of a window are a new last axis. |
| 13, axis, start, end, step, a, shape | Zeros of a shape, with `a` in the places that operation 11 would read |

[`read_program.py`](examples/read_program.py) reads and runs such a file with
nothing but Python's standard library:

```sh
python3 examples/read_program.py FILE < numbers
```

A later layout will have another name than `RTG1`. A test keeps a file of
this version and checks that it still loads and gives the same output.

## Optimizers

Both [64-bit](optimizers/src/lib.rt) and [32-bit](single_optimizers/src/lib.rt)
optimizers prove termination of individual cell updates. The methods that
schedule those updates still depend on worker progress. That includes
`descent` and both `step` methods even when they request one thread.
The [mixed-precision](mixed/src/lib.rt) crate proves termination except
for `Half::matmul` and `Scaler::step`, which also use workers. These
exceptions retain their existing panic and result guarantees.

Each takes an array and its gradient, and returns the changed array or writes over it.
The raw optimizers check cell counts, including the length of any stored
state. A mismatch gives `Error::Mismatch` and leaves the weights and
optimizer state unchanged. `AdamModel::step` also requires matching shapes.

| Call | Result |
| --- | --- |
| `descent(&weights, &gradient, rate)` | Each cell less `rate` times its gradient |
| `descent_in_place(&mut weights, &gradient, rate, threads)` | `descent`, written over the weights on up to `threads` threads |
| `Momentum::new(&weights, rate, keep)` | Descent that keeps a part of its speed. `keep` is usually 0.9 |
| `Adam::new(&weights, rate)` | Adam with 0.9, 0.999 and 0.00000001. `rate` is usually 0.001 |
| `step(&weights, &gradient)` on either | The array after one step |
| `step_in_place(&mut weights, &gradient, threads)` on either | `step`, written over the weights on up to `threads` threads |

A `Momentum` or an `Adam` remembers earlier steps, so make one for each array.

## `broadcast(a, b)`

The shape that two shapes broadcast to, as in NumPy, or `None`. Axes are matched
from the last one. An axis of length one stretches to the other length.

## `Binary`, `Unary` and `Fold`

`Binary` has `Add`, `Sub`, `Mul`, `Div`, `Max`, `Min`, `Less`, `AtMost` and
`Equal`. A comparison gives one or zero, and zero next to a NaN. `Max` and `Min`
ignore a NaN next to a number, like NumPy's `fmax` and `fmin`.

`Unary` has `Negate`, `Abs`, `Sqrt`, `Exp`, `Ln`, `Tanh`, `Sigmoid` and `Relu`.
Each keeps a NaN.

`Fold` has `Sum`, `Largest` and `Smallest`. The last two ignore NaNs, and give
minus infinity and infinity if there is no number. Along the last axis, eight
folds each take every eighth cell, as in `sum`. Along any other axis, the cells
are folded in order.
