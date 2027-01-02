# Contributing

Build with a Docker engine that supports Linux x86-64 with AVX2. The
[runner](run) streams sources to a pinned compiler container.

To check with your own build of the compiler instead of the pinned image,
set [`RATTLE_SOURCE`](docs/install.md#use-a-compiler-that-you-built).

| Command | Check |
| --- | --- |
| `./run` | Run the quick start example |
| `./run test` | Run the main module’s test programs |
| `./run test-optimized` | The same programs built with `-O3` |
| `./run prove` | Build the library and check the AnTT proofs |
| `./run check` | Run these main module checks |
| `sh tiles/test.sh ../rattle-threads` | Compare the optional [tile adapter](tiles/README.md) with the serial kernel |

Write new code in plain Rattle and add its contract in the same change. Put
an explicit expected result in the crate's `tests/main.rt`.

The crates `single_kernels`, `single_stretching`, `single_workers`, `singles` and
`single_optimizers` are the 32-bit versions of `kernels`, `stretching`, `workers`, `tensors` and `optimizers`. Carry a fix in one over to the other.

## Proof coverage

`./run prove` checks the main module and the public [tensor target](BUILD.bazel).
The optional [Threads adapter](tiles/README.md#check-the-proofs) has its own
target. Its contracts cover row partitioning and ordered products on return.
When a call meets a function's requirements, the library is proved to stay
inside its slices, not to overflow an integer and not to panic. The crates with
[`#![total]`](tensors/src/lib.rt) at the top, such as `shapes`, `kernels` and `halves`, also
require a proof of termination by default. In [`tensors`](API.md#backends-main) and
[`singles`](API.md#32-bit-floats-main), the same six methods depend on worker
progress. They state the conditions for termination with `total_if` and
retain `#[never_panics]`. The proofs of `solving` rest on the contracts of the linear algebra library,
and `./run prove` checks those as well. On main, [`solving`](solving/src/lib.rt) is also `#![total]`.
Its termination proof uses the total functions of `matrices`, `pivots`, `spectra` and `singular` at
[Linear Algebra `d467fbb`](https://github.com/alexvresearch/rattle-linear-algebra/commit/d467fbb43415aa5d49e37642741016e75b3da45e),
the commit that [the runner](toolchain.sh) fetches.

| Function | What its contract covers |
| --- | --- |
| `Tensor::new`, `shape`, `data`, `reshape` | The shape and cells are the ones given. An array always holds as many cells as its shape says. |
| `same_shape` | It says yes exactly when the two shapes are equal. |
| `get` | The cell at the index's row-major place, and `None` exactly when the index is outside the shape. |
| `matmul`, `matmul_on`, `matmul_with`, `turned_matmul_on` | Both shapes fit, and each cell is its row times its column, summed from the first term to the last. Each step multiplies and adds with one rounding. The number of threads never changes a result. |
| `Single::from_tensor`, `from_finite`, `to_tensor` | The shape is kept. Going to 32 bits rounds each cell once, to the nearest and then to the even one. `from_finite` fails exactly when a rounded cell is infinite or NaN. Going to 64 bits keeps every number. |
| The other methods of `Single` | The same contracts as for `Tensor`, with each step rounded to 32 bits. |
| `Array`, `supports` | Two types that differ give `Error::Mismatch`, and a result has the type of its inputs. A refused array leaves the tape as it was. `supports` is the table in the [API](API.md#32-bit-floats-main). |
| `Half::from_single`, `to_single`, `Half::matmul` | The [16-bit format](halves/specs/Lib.antt) is defined with 11 digits and exponents up to 15. Rounding gives its nearest float, or the even one of two, for every 32-bit float. Going back keeps every number. A product is that of the 32-bit cells, with each step in 32 bits. |
| `Scaler::enlarge`, `restore` | One product or quotient in 32 bits for each cell. For finite cells the quotient is [exact](mixed/specs/Exact.antt). `restore` gives `None` exactly when a cell is infinite or NaN. |
| `Scaler::step` | A step of Adam along the gradient over the scale. If a cell is infinite or NaN, the weights and moments are unchanged and the scale halves. After an error nothing has changed. |
| `Tape::broadcast_to` | Record a copy at the requested shape. During the reverse walk, `sum_to` reduces the incoming change to the original shape, skipping constant inputs. |
| `matmul_broadcast_on_tape` | The tape records an expansion of each input to the common batch axes and then a matched product. The reverse walk multiplies by the transposed matrices before reducing each change. |
| `matmul_broadcast` | Only the leading axes broadcast. Both stacks repeat their source cells at the broadcast indices, then `matmul_each` gives the ordered products. The output and both expanded counts are checked before copying. |
| `matmul_shared` | The rank and inner lengths are checked first. The weight matrix repeats across the input batch axes as in `broadcast_to`, then each pair gives the ordered product of `matmul_each`. |
| `matmul_each` | Both shapes have the same first axes, and each matrix of the result is the product, as `matmul` defines it, of the two matrices at its place. |
| `combine` | The shape is what both shapes broadcast to. At each index, the cell is one rounded operation on the source cells: the last axes of the index, with zero on each axis of length one. |
| `swap_view`, `slice_view` | Each valid index maps to the same position as in the copying operation. Its offset is within the borrowed source. |
| `View::get`, `materialize`, `materialize_up_to` | Reads and packed cells use the proved offsets. Invalid indices return `None`. The bounded copy checks the shape product and cell limit first. |
| `swap_axes` | The two lengths are exchanged. The cell at each index is the cell at that index with the two places exchanged. |
| `slice` | Place `i` is kept exactly when `start + i * step` is before `end`, and holds the cell from there. The other axes don't change. |
| `unslice` | The cell at place `i` along the axis comes back at `start + i * step`. Every cell at another place is zero. |
| `windows` | There is one window for each step that leaves room for `size` cells. Cell `j` of window `k` is the cell at `k * step + j`. The other axes don't change. |
| `unwindow` | Each cell is the sum, from the first window to the last, of the cells `j` of windows `k` with `k * step + j` at its place, with one rounding for each step. |
| `join` | The other axes agree and the two lengths add up. Before the first length, each cell is from the first array, and after it, from the second. |
| `fold`, `mean` | The axis gets length one, and the others are kept. At each index, the cell folds the cells along the axis in the stated order, with one rounding for each step. `mean` divides by the length, rounded once more. |
| `sum_to` | The shape is the one asked for and can be repeated to fill the array. The cells are `Sum` folds along each axis that has length one there, from the first axis to the last. |
| `fold_all` | The fold of all cells, in the order that `sum` states. |
| `map` | The shape is kept. `Exp`, `Ln` and `Tanh` give the float nearest to a number within a part in 2^56 of the real value, except that the smallest results may round twice. `Sigmoid` is one rounded sum and one rounded quotient around `Exp`. The others are exact, or rounded once. |
| `broadcast_to` | The shape is the one asked for, and each cell repeats the source cell at its index. |
| `scale` | The shape is kept, and each cell is one rounded operation on its input. |
| `sum` | Eight sums that each take every eighth cell, added in order from zero, and then the cells that are left. |
| `solve`, `inverse` | The exact steps of elimination with row swaps: which row is swapped, every factor, and the two triangles that each column goes through. The shapes are the ones that the [API](API.md#solving-equations) states. |
| `determinant` | The product of the diagonal after those steps, with the sign of the swaps, or zero if a column has no pivot. |
| `determinant_gradient` (main) | Each cell is the determinant of the square left by omitting its row and column, negated when their indices have different parity. Shape and finiteness are checked first. The first failing minor in row-major order determines the error. Agreement with the derivative is tested by finite differences. |
| `Tape::backward_with_cofactors` (main) | The same reverse walk as `backward`. Only a `Singular` error when passing through `determinant` selects the cofactor rule. Each cell of `determinant_gradient` is multiplied by the incoming scalar change, or its error is returned. |
| `slogdet` (main) | Each inversion of the LU row order and each negative pivot reverses the sign. The second value adds the natural logs of the absolute pivots in diagonal order. A missing pivot gives zero and negative infinity. |
| `Tape::logabsdet` (main) | A finite square matrix with a successful LU factorization gives the same pivot log sum as `slogdet`. A missing pivot gives `Singular`. On the way back each cell of the inverse with its axes exchanged is multiplied by the incoming change. Agreement with the derivative is tested by finite differences. |
| `svd`, `eigen` | The rotations that [Rattle Linear Algebra](https://github.com/alexvresearch/rattle-linear-algebra/blob/d467fbb43415aa5d49e37642741016e75b3da45e/CONTRIBUTING.md) specifies, and the order of the values. How near they are to the real ones is only tested. |
| `left_singular_vector_gradient` (main) | The input dimensions and ordered bases from `svd`, the [products, gap formula and orthogonal complement](API.md#gradients-through-left-singular-vectors), and the shape, finiteness, zero and repeated-value checks. Tests compare each entry with a central difference after aligning column signs and isolate the contribution outside the column space. |
| `right_singular_vector_gradient` (main) | The right basis from `svd`, the [products and orthogonal complement on wide inputs](API.md#gradients-through-right-singular-vectors), and the same checks as for left vectors. Both proofs establish the binary64 calculations. Tests check the derivative interpretation on square, tall and wide inputs using sign-aligned central differences. |
| `eigenvector_gradient` (main) | The same sorted columns as `eigen`, the products and gap divisions in the [stated order](API.md#gradients-through-eigenvectors), and the shape, finiteness and repeated-value checks. Each matrix product rounds the multiplication and addition separately. Agreement with the derivative is tested by symmetric finite differences. |
| `Tape::svd` (main) | One ordered decomposition records two differentiable bases and the values. Both reverse walks accumulate active changes in values, right, left order. The vector steps skip constants and pass through the standalone gradient results and errors. Tests compare the sum with the three standalone calculations and a shared loss with central differences. |
| `Tape::eigenvectors` (main) | One new step records the columns of `eigen` in ascending eigenvalue order. Both backward methods pass the accumulated change through `eigenvector_gradient` for a nonconstant input and propagate its errors. Tests compare a loss using both values and vectors with symmetric finite differences. |
| `least_squares`, `pseudo_inverse`, `rank` | The answer comes from the singular values and vectors that [Rattle Linear Algebra](https://github.com/alexvresearch/rattle-linear-algebra/blob/d467fbb43415aa5d49e37642741016e75b3da45e/CONTRIBUTING.md) specifies, with its usual cutoff. How near a result is to the real one is only tested, here and for `solve`. |
| `slopes`, used by `Tape` | Each cell is the change in the result times the slope that `slopes/specs` writes down, with one rounding for each step. On real numbers they are [the derivatives](docs/calculus.md). |
| `gradients`, used by `Tape` | The change passes back through `slopes` for each cell. For broadcast operations, both arrays are repeated first and the result is summed back into the original shape. For `matmul`, it is the product with the other matrix, its axes exchanged. For a sum, each cell gets the change of its sum. For `join`, each array gets its own part. For `slice`, it is `unslice`, and the other way around. For `windows`, it is `unwindow`. For the largest or smallest cell along an axis, the cells equal to it are counted, and each gets the change over that count. `matmul_each` is as `matmul`, for each two matrices. For `solve`, the change of the right side is the solution for the change and the matrix with its axes exchanged, and the matrix gets less the product of that with the answer. For `inverse`, it is less the product of the inverse, the change and the inverse, each inverse with its axes exchanged. For `determinant`, it is the change times the determinant, times the inverse with its axes exchanged. For singular values and eigenvalues, it is the left vectors, each times the change of its value, times the right vectors with their axes exchanged. |
| `Tape` | Each operation adds one step and the array that it says, and changes nothing before them. `backward` starts with one at the given place. From there to the first array, each array that has a change passes it on as its step says, a constant keeps the initial one if it is the starting place and otherwise receives no change, and changes that reach the same array are added in that order. |
| `calculus` (main) | No code. On real numbers, the backward pass leaves the [derivatives](docs/calculus.md) of the starting cell at each given array, away from ties and kinks and where the solving steps are defined. Rounding is outside it. |
| `Parameters` (main) | Lookups use exact byte names. Registration requires a fresh nonempty name. Replacement preserves shape. Restore checks the two name sets and shapes before replacing the collection. Every error preserves the previous entries. |
| `AdamModel`, `Epoch::checkpoint`, `Epoch::resume` (main) | A step updates the selected parameter and its Adam history. The checkpoint carries the model and batch progress. Resume validates data shapes, batch size, names and parameter shapes before restoring both objects. Tests check exact agreement on subsequent steps and rejection without partial updates. |
| `AdamCheckpoint::to_bytes`, `from_bytes` (main) | The bytes are exactly the layout in `layers/specs`. Reading them gives the same checkpoint, for every checkpoint whose shapes multiply within 64 bits from the left. `from_bytes` succeeds exactly when that layout reads to the end, so any other input is refused. Tests cover every shorter file and a changed bit in every byte. |
| `Epoch` (main) | Matching slices start at the recorded row count. Each successful update advances to the end of that interval and weights the supplied mean by its length. Errors preserve the count and total. The final division requires all rows. Tests exercise a short final batch, overflow and exact replay of two seeded passes with SGD and Adam. |
| `Epoch::run` (main) | Under the callback contract, the state from each call feeds the next. A successful batch records its weighted loss. A pause with rows remaining or a failure ends the run. The callback must accept all arguments and exclude panics. Termination of the run additionally requires termination of the callback on all inputs. Its own updates are retained on error. |
| `shuffled`, `take_rows` (main) | The order is the one that `training/specs` works out from the seed, and it has each row exactly once. The rows taken are those blocks of the table, in that order. That orders are spread evenly is only tested. |
| `Fit::run` (main) | Which epochs ran, over which rows, and what each callback was given and answered, up to the first stop, pause or error. After a pause or an error the same epoch goes on. Tests compare six shuffled epochs with loops written by hand, bit for bit, and stop at each of 20 steps. |
| `learn`, `learn_by_descent` (main) | The network and the loss are recorded on a tape that starts with the parameters. The gradients are those of `Tape::backward`, and each parameter gets its own step. On error the model is as before. |
| `evaluate`, `predict` (main) | The batches cover all rows in order. `evaluate` gives the mean that `Epoch::mean` gives, and `predict` joins the outputs. An error is the first that a batch has. |
| `gradients` (main) | They are those of the backward pass on the tape that the network and the loss record, by the postconditions of both closures. |
| `Rounds` (main) | Each reply says exactly what the message changed. An update takes one message from every worker, added in the order of the workers with each sum rounded, divided by their number, and then one step of Adam. [`faultless`](rounds/specs/Runs.antt) goes through any history of messages, updates, saves and restarts, and shows that the model is that of training without faults. The network is a model: a list of messages in any order. That gradients come from the right parameters is a condition. |
| `Message`, `Rounds::save` (main) | The bytes are exactly the layout in `rounds/specs`, and reading them gives the same back, with the same condition on shapes as `AdamCheckpoint`. Any other input is refused. |
| `Snapshot::to_bytes`, `from_bytes` (main) | The bytes are exactly the layout in `training/specs`, and reading them gives the same snapshot, with the same condition on shapes as `AdamCheckpoint`. Any other input is refused. |
| `export`, `Program::from_tape`, `unsupported` (main) | The program has the operations of the tape, in order, up to the output. Each one uses only earlier places, so there are no cycles. On the sample it gives the array on the tape, bit for bit. A refusal has one of the reasons in `exports/specs`, and `unsupported` finds the first operation that can't be exported. |
| `Program::run` (main) | The input's shape is checked. Then each operation has the contract that it has on a tape, and an error is the first that one of them has. Tests compare an image network with its tape on ten other inputs, bit for bit. |
| `Program::to_bytes`, `from_bytes` (main) | The bytes are exactly the layout in `exports/specs`, and reading them gives the same program, with the same condition on the shapes of weights as `AdamCheckpoint`. Any other input is refused. The Python reader is only tested: it agreed on 31 programs that use every operation. |
| `dense`, `layer_norm`, `mean_squares`, `cross_entropy`, `softmax` | The operations in `layers/specs`, in that order, each with its own contract. The two losses only succeed for tables of one shape. That softmax shares add up to about one is only tested. |
| `conv2d`, `max_pool2d`, `mean_pool2d`, `pad`, `flatten` | The operations in `layers/specs`, in that order, each with its own contract: zeros at the edges, windows along both axes, and then a matrix product, the largest cells or the means. For `conv2d`, those steps are proved to give the usual result: each cell is the sum of the products of the filter with the cells under it, zeros at the edges, added channel by channel and row by row with one rounding for each product, and then `start`. For pooling, each cell is the largest or the mean of the rows of its window, where each row gives its own largest or mean first. |
| `random` | The shape is the one asked for, and each cell is the number that `layers/specs` works out from the seed, the limit and its place. For a finite limit, no number is larger than it in size. That they are spread evenly is only tested. |
| `descent`, `Momentum`, `Adam`, also in place | Each new cell and each cell that is remembered is the formula in `optimizers/specs`, with one rounding for each step. That the steps get closer to the lowest point is only tested. |
| `broadcast` | Each axis agrees with both shapes, where missing axes count as one. |

The contracts name the exact 64-bit floating-point operations and their order.
A NaN result is only promised to be a NaN.

### When a call fails

The contract of each function that returns a `Result` also says exactly when it
fails and with which error, so a call that breaks none of its rules succeeds.
The rules are written down in the `specs` of its crate, for example `Unjoined`
for `join`.

After an error, `combine_in_place` and the optimizers leave the array and what
they remember as they were. An operation on a `Tape` leaves the tape as it was.
`matmul_broadcast_on_tape`, `dense` and the two losses record several operations, so after an error the tape
may have more arrays, but those from before don't change.

### The threads

`matmul_on` and the operations in place share their work with threads that stay
between calls. Their results are proved like all others, whatever order the
threads run in. Two crates do this:

- [`pieces`](pieces) splits the work. `each_chunk` changes each part of a slice, and
  `map` gives one result for each item, in order. Each part waits behind a lock, and
  the first thread that takes it does its work. In the end the caller goes through
  all parts and does any that is left, so it knows that each was done.
- [`crew`](crew) keeps the threads. Its only public function, `together`, runs the
  same work on the caller and on threads that wait for some.

Every public function in every crate has a contract for what it returns. So a
result never rests on what a waiting thread does or on when it wakes. The private
functions of `crew` that start, wake and run those threads return nothing, so they
have no contract beyond that they don't panic. How they share work is tested, as is
that a call on several threads ends. If the system refuses to start a thread, fewer
help.

The contract of `each_chunk` comes from the `chunks` example of
[Rattle](https://github.com/anthropics/rattle). The library has no `unsafe` code and
does no IO.
