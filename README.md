<p align="center">
  <img src="assets/tensor.svg" width="96" alt="">
</p>
<h1 align="center">Tensors for Rattle</h1>
<p align="center">Arrays with any number of axes, with proofs of what each operation returns.</p>
<p align="center">
  <strong><a href="#quick-start">Quick start</a></strong> ·
  <a href="API.md">API reference</a> ·
  <a href="CONTRIBUTING.md#proof-coverage">Proof coverage</a> ·
  <a href="ROADMAP.md">Roadmap</a> ·
  <a href="#contributing">Get help</a>
</p>

**rattle-tensor** stores 64-bit floats, or [32-bit ones](API.md#32-bit-floats-main) on main, in row-major order and works on them
by shape, like [NumPy](https://numpy.org/doc/stable/user/basics.broadcasting.html)
arrays or [PyTorch](https://docs.pytorch.org/docs/stable/tensors.html) tensors.
It is written in plain [Rattle](https://github.com/anthropics/rattle), and each
operation is proved as it is added.

> [!NOTE]
> This is an early version. Names can still change.

[Compile a downstream library](docs/install.md#compile-a-separate-project-from-main)
or check [which errors leave state unchanged](docs/errors.md).

[Version 0.7.0](CHANGELOG.md) includes the features marked as available on main.

## What works today

| Task | Call |
| --- | --- |
| Make an array and read a cell | `Tensor::new`, `get`, `shape`, `data` |
| Sum or pad [rows of unequal length](examples/ragged.rt) | [`RaggedBatch`](API.md#ragged-batches-main) (main) |
| Keep the cells and change the shape | `reshape` |
| Multiply [sparse orders by a dense catalog](examples/coordinates.rt) | [`Coordinates::matmul`](API.md#sparse-coordinates-main) (optional crate on main) |
| Multiply two matrices | `matmul`, `matmul_on`, and `turned_matmul_on` for a transposed left matrix (main) |
| Train with broadcast matrix products | [`matmul_broadcast_on_tape`](examples/batch_training.rt) and `Tape::broadcast_to` (main) |
| Multiply stacks of matrices | `matmul_each` for matched stacks, [`matmul_shared`](examples/shared.rt) for one weight matrix and [`matmul_broadcast`](examples/batches.rt) for broadcast batches (both on main) |
| Add, subtract, multiply or divide two arrays, with broadcasting | `combine` |
| Take the larger or smaller cell, or compare two arrays | `combine` |
| Apply `exp`, `ln`, `tanh`, `sqrt`, `sigmoid` or `relu` to each cell | `map` |
| Solve equations, or find an inverse or a determinant | `solve`, `inverse`, `determinant` |
| Differentiate a determinant even at a singular matrix | [`determinant_gradient`](examples/determinant_gradient.rt) (main) |
| Find the sign and log magnitude of a determinant | [`slogdet`](examples/slogdet.rt) (main) |
| Differentiate the leading left direction of a square matrix | [`left_singular_vector_gradient`](examples/left_singular_vector_gradient.rt) (main) |
| Measure how a new observation changes a leading left direction | [`left_singular_vector_gradient` on a tall matrix](examples/observation_direction.rt) (main) |
| Measure how an observation changes a leading feature direction | [`right_singular_vector_gradient`](examples/right_singular_vector_gradient.rt) (main) |
| Compare both gradients with more features than observations | [Wide matrix example](examples/wide_directions.rt) (main) |
| Split a matrix into singular values or eigenvalues and their vectors | `svd`, `eigen` |
| Differentiate the eigenvectors of a symmetric matrix | [`eigenvector_gradient`](examples/eigenvector_gradient.rt) (main) |
| Fit more equations than unknowns, even if columns depend on each other | `least_squares`, `pseudo_inverse`, `rank` |
| Exchange two axes, or transpose a matrix | `swap_axes` |
| Read a transpose or a stepped slice without copying cells | [`swap_view`, `slice_view`](examples/views.rt) (main) |
| Take a range of an axis, with a step, or put it back | `slice`, `unslice` |
| Take windows along an axis, or add them back up | `windows`, `unwindow` |
| Join two arrays along an axis | `join` |
| Halve the memory with 32-bit floats | [`Single`](examples/singles.rt) and [`Array`](API.md#32-bit-floats-main) (main) |
| Train 32-bit weights on 16-bit data | [`Half` and `Scaler`](examples/mixed.rt) (main) |
| Compare the fast kernels with plain ones | [`matmul_with`, `fold_with`](examples/backends.rt) (main) |
| Take sums, extremes or means along an axis | `fold`, `mean` |
| Fold all cells into one | `fold_all`, `sum` |
| Add an array up into a smaller shape | `sum_to` |
| Repeat an array to fill a larger shape | `broadcast_to` |
| Do the same with one number | `scale` |
| Do either without new memory, on several threads | `combine_in_place`, `scale_in_place` |
| Add up all cells | `sum` |
| Find the shape that two shapes broadcast to | `broadcast` |
| Record operations and find the gradient of each input | `Tape` |
| Record solving equations, an inverse or a determinant | `solve`, `inverse` and `determinant` of `Tape` |
| Differentiate a determinant on tape at a singular matrix | [`Tape::backward_with_cofactors`](examples/determinant_gradient.rt) (main) |
| Differentiate the log of an absolute determinant | [`Tape::logabsdet`](examples/slogdet.rt) (main) |
| Record singular values or eigenvalues | `singular_values` and `eigenvalues` of `Tape` |
| Differentiate a loss using both singular vector bases and the values | [`Tape::svd`](examples/svd_loss.rt) (main) |
| Record eigenvectors and differentiate through them | [`Tape::eigenvectors`](examples/eigenvector_gradient.rt) (main) |
| Restore trained weights and bias by name | [`Parameters`](examples/restore.rt) (main) |
| Resume Adam at a batch boundary | [`AdamModel` and `Epoch::resume`](examples/resume.rt) (main) |
| Keep training state in a file | [`AdamCheckpoint::to_bytes` and `from_bytes`](examples/save_file.rt) (main) |
| Train over shuffled epochs, with a score after each and an early stop | [`Fit`, `learn`, `evaluate`](examples/training_loop.rt) (main) |
| Train one model with several workers over an unreliable network | [`Rounds`](examples/together.rt) (main) |
| Predict in batches | [`predict`](examples/training_loop.rt) (main) |
| Stop such a training and go on from a file | [`Snapshot`](examples/training_loop.rt) (main) |
| Keep a trained network as a file that runs on its own | [`export` and `Program`](examples/export.rt) (main) |
| Train or evaluate in ordered batches | [`Epoch::run`](examples/fit.rt) (main) |
| Record a dense layer, layer normalization or a loss | `dense`, `layer_norm`, `mean_squares`, `cross_entropy` |
| Record a convolution or pooling over images | `conv2d`, `max_pool2d`, `mean_pool2d`, `pad`, `flatten` |
| Turn scores into shares, or make random weights | `softmax`, `random` |
| Change weights along their gradients | `descent`, `Momentum`, `Adam` |
| Do that without new memory, on several threads | `descent_in_place`, and `step_in_place` of `Momentum` and `Adam` |

`combine` matches axes from the last one, and repeats an axis of length one.

## Installation

[Add the library to a Rattle project](docs/install.md#import-the-bazel-library)
with Bazel or try the example with Docker. The pinned toolchain runs on Linux
x86-64 with AVX2, under translation on Apple silicon.
You can also [use a compiler that you built](docs/install.md#use-a-compiler-that-you-built)
from Anthropic's source, without Docker.

```sh
git clone --branch v0.7.0 https://github.com/alexvresearch/rattle-tensor.git
cd rattle-tensor
./run
```

The example runs with `--unproved`. Run `./run prove` to check the library's
[AnTT contracts](CONTRIBUTING.md#proof-coverage).

## Quick start

The [example](examples/quickstart.rt) finds the price and weight of two
orders. Each row of `orders` counts three products, and each row of
`products` holds a price and a weight.

```rust
use tensor::{Binary, Tensor};

fn main() {
    // Two orders, each with a count of three products.
    let orders = Tensor::new(vec![2, 3], vec![1.0, 0.0, 2.0, 3.0, 1.0, 0.0]).unwrap();
    // The price and weight of each product.
    let products = Tensor::new(vec![3, 2], vec![4.0, 0.5, 10.0, 2.0, 2.5, 0.25]).unwrap();

    let totals = orders.matmul(&products).unwrap();
    println!("{:?} {:?}", totals.shape(), totals.data());

    let half = totals.scale(Binary::Mul, 0.5);
    println!("{:?}", half.get(&[1, 0]));
    println!("{}", totals.sum());
}
```

```text
[2, 2] [9.0, 1.0, 22.0, 3.5]
Some(11.0)
35.5
```

The first order costs 9 and weighs 1. The second costs 22 and weighs 3.5.

## Gradients

A `Tape` records operations and then finds how its result changes with each
input. [This example](examples/gradients.rt) fits a line to four points by
following the gradient. Run it with `./run examples/gradients.rt`:

```text
y = 2.000x + 1.000
```

On main, [`./run examples/fit.rt`](examples/fit.rt) uses [`Epoch`](API.md#ordered-batches-main)
to fit a slope and then measure the loss with the slope held fixed.
The callback can pause after any batch and resume on the next call.
With five rows and a batch size of two, the final row counts once in
the mean, just like each earlier row.

Also on main, [`./run examples/training_loop.rt`](examples/training_loop.rt) learns
to square numbers with [`Fit`](API.md#training-loops-main). It shuffles the rows for
each epoch, saves to a file after three, goes on from the file and stops once the
loss on held-out rows is small enough:

```text
Stopped after 247 epochs, held-out loss 0.00019
0.5 squared is about 0.26, -0.8 squared about 0.65
```

The [network example](examples/network.rt) trains two dense layers with `Adam`
to tell whether two bits differ:

```text
0 0: 0.00 different
0 1: 1.00 different
1 0: 1.00 different
1 1: 0.00 different
```

## Solving equations

[This example](examples/solve.rt) finds two prices from two bills, and then the
line closest to four points. Run it with `./run examples/solve.rt`:

```text
an apple costs 1.00, bread costs 2.00
y = 1.96x + 1.06
```

On main, the runner fetches Rattle Linear Algebra at development commit
[`d467fbb`](https://github.com/alexvresearch/rattle-linear-algebra/commit/d467fbb43415aa5d49e37642741016e75b3da45e).
A tape can record `solve`, `inverse` and `determinant`.

A parallelogram whose adjacent sides lie on the same line has zero area.
Moving one side can still change its signed area. On main, run
[`./run examples/determinant_gradient.rt`](examples/determinant_gradient.rt)
to find that change using cofactors. The example also uses
`Tape::backward_with_cofactors` to find how each side affects the squared
error from a target area of one.

On main, run [`./run examples/slogdet.rt`](examples/slogdet.rt) for a matrix
whose determinant is −10⁴⁰⁰. Its sign and log magnitude still fit in two floats.
`Tape::logabsdet` finds how the log magnitude changes as both axes grow.
Increasing both scales by 1% raises the log magnitude by about 0.02.

```text
sign = -1, log magnitude = 921.034037
change per unit of relative scale = 2.000000
```

## Singular values and eigenvalues

The [spectrum example](examples/spectrum.rt) compares the singular values of
a rectangular matrix `A` with the eigenvalues of its Gram matrix `AᵀA`.
Run `./run examples/spectrum.rt`.

```text
singular values: [5.0, 3.0]
squared values in ascending order: [9.0, 25.0]
change in the sum per unit of A[1, 1]: 0.80
```

The last line comes from differentiating the sum of the singular values.
A small increase of 0.01 in that cell raises the sum by about 0.008.
`singular_values` and `eigenvalues` treat the vectors as constants.

On main, [`./run examples/svd_loss.rt`](examples/svd_loss.rt) records
`let (u, s, v) = tape.svd(a)?;` and weights each singular value by the
squared loadings of one cell. For the row `[3, 4]` the score is
`3² / 5 = 1.8` and its gradient is `[0.984, -0.288]`. Gradients through
the columns need distinct nonzero computed singular values.

On main, [`./run examples/eigenvector_gradient.rt`](examples/eigenvector_gradient.rt)
shows how changing a covariance turns the direction of largest variance.
It measures the squared projection onto the first axis, so flipping the
vector leaves the result unchanged. The example computes the same gradient
with [`eigenvector_gradient`](API.md#gradients-through-eigenvectors) and
[`Tape::eigenvectors`](API.md#tape). Both need distinct eigenvalues to pass
the change back to the covariance matrix.

```text
squared projection = 0.723607
change per unit of covariance = -0.178885
```

## What the proofs say

A contract names the exact 64-bit operations behind a result and their
order. For `matmul`, each cell is its row times its column, summed from the
first term to the last, and each step multiplies and adds with one rounding.
The proofs make no claim about the distance to a real-number result, and they
don't cover speed.

Each function that can fail is also proved to fail exactly when its rules say so,
and with the error that they name.

For `Tape`, they cover each recorded operation and the whole walk backwards.
On real numbers, the backward pass is [proved to give the derivatives](docs/calculus.md)
of a tape, with solving, determinants, eigenvectors and singular vectors, at places
where they exist. How far rounding takes a gradient from them is only tested, against
small numeric steps.

## Speed

`matmul` works on twelve columns and four rows at a time with vector
instructions. `matmul_on` packs the right matrix once and splits the rows over
threads, which write straight into the result. The threads stay between calls,
so a call that uses them needn't start any, and small matrices stay on one
thread. The [last tables](#several-threads) show
what threads save.

These are the best times for square matrices on an AMD Ryzen 9 5900XT with
Debian 13 under WSL 2. Other machines will differ. NumPy is version 2.2.4 with
OpenBLAS. Each of its times is the better of two setups: as it comes, and with
`MALLOC_MMAP_THRESHOLD_`, `MALLOC_TRIM_THRESHOLD_` and `MALLOC_TOP_PAD_` raised so
that it keeps its memory between runs.

| Size | One thread | NumPy, one thread |
| --- | ---: | ---: |
| 8 x 8 | 0.1 µs | 0.9 µs |
| 64 x 64 | 7.7 µs | 10.4 µs |
| 256 x 256 | 0.48 ms | 0.51 ms |
| 512 x 512 | 3.87 ms | 4.13 ms |
| 1024 x 1024 | 32 ms | 33 ms |

`matmul_each` on stacks of square matrices, on one thread:

| Stack | Time | NumPy |
| --- | ---: | ---: |
| 1,000 of 4 x 4 | 39.5 µs | 56.7 µs |
| 1,000 of 16 x 16 | 0.20 ms | 0.29 ms |
| 100 of 64 x 64 | 0.84 ms | 0.98 ms |
| 10 of 256 x 256 | 5.05 ms | 5.27 ms |

Operations on every cell, on one thread:

| Operation | 1,000 cells | NumPy | 100,000 cells | NumPy | 1,000,000 cells | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `combine`, add | 0.1 µs | 0.6 µs | 18.2 µs | 19.1 µs | 0.25 ms | 0.19 ms |
| `combine`, divide | 0.2 µs | 0.7 µs | 23.1 µs | 23.6 µs | 0.25 ms | 0.23 ms |
| `scale` | 0.1 µs | 0.8 µs | 12.7 µs | 13.9 µs | 0.15 ms | 0.14 ms |
| `sum` | 0.1 µs | 1.1 µs | 7.6 µs | 14.7 µs | 76.9 µs | 0.14 ms |

The same written over the left array, which needs no new memory, on one thread.
NumPy uses `out=`:

| Operation | Cells | One thread | NumPy |
| --- | ---: | ---: | ---: |
| `combine_in_place`, add | 100,000 | 12.8 µs | 13.0 µs |
| `combine_in_place`, add | 1,000,000 | 0.16 ms | 0.14 ms |
| `scale_in_place` | 100,000 | 7.7 µs | 9.5 µs |
| `scale_in_place` | 1,000,000 | 94.2 µs | 80.6 µs |

Broadcasting, for a square result, on one thread:

| `combine` | 32 x 32 | NumPy | 316 x 316 | NumPy | 1,000 x 1,000 | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Table plus a row | 0.3 µs | 1.2 µs | 28.1 µs | 28.6 µs | 0.35 ms | 0.27 ms |
| Table plus a column | 0.4 µs | 1.2 µs | 28.0 µs | 36.5 µs | 0.36 ms | 0.36 ms |
| Column times a row | 0.6 µs | 1.4 µs | 38.0 µs | 44.0 µs | 0.47 ms | 0.43 ms |

Functions of each cell, on one thread:

| Function | 1,000 cells | NumPy | 100,000 cells | NumPy | 1,000,000 cells | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Exp` | 1.4 µs | 3.4 µs | 0.14 ms | 0.29 ms | 1.39 ms | 2.96 ms |
| `Ln` | 2.3 µs | 3.2 µs | 0.23 ms | 0.27 ms | 2.36 ms | 2.79 ms |
| `Tanh` | 5.1 µs | 8.6 µs | 0.51 ms | 0.82 ms | 5.17 ms | 8.48 ms |
| `Sigmoid` | 2.0 µs | 5.5 µs | 0.20 ms | 0.35 ms | 1.99 ms | 3.59 ms |
| `Sqrt` | 0.5 µs | 1.3 µs | 43.0 µs | 86.8 µs | 0.44 ms | 0.89 ms |
| `Relu` | 0.1 µs | 0.9 µs | 13.5 µs | 21.8 µs | 0.16 ms | 0.21 ms |
| `Max` with a number | 0.1 µs | 1.0 µs | 13.2 µs | 22.1 µs | 0.17 ms | 0.21 ms |
| `Less` than a number | 0.1 µs | 1.6 µs | 13.4 µs | 53.8 µs | 0.16 ms | 0.53 ms |

Folds of a square matrix along one axis, on one thread:

| `fold` | 32 x 32 | NumPy | 316 x 316 | NumPy | 1,000 x 1,000 | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sum` down each column | 0.1 µs | 2.2 µs | 7.4 µs | 15.7 µs | 87.7 µs | 93.7 µs |
| `Sum` along each row | 0.1 µs | 2.3 µs | 6.6 µs | 19.8 µs | 74.3 µs | 0.14 ms |
| `Largest` down each column | 0.1 µs | 1.7 µs | 9.8 µs | 15.9 µs | 0.11 ms | 0.11 ms |
| `Largest` along each row | 0.2 µs | 2.1 µs | 13.3 µs | 18.4 µs | 0.12 ms | 0.11 ms |

The table measures single-threaded copies of square matrices. For borrowed
access on main, see [read-only views](API.md#read-only-views-main).

| Copy | 32 x 32 | NumPy | 316 x 316 | NumPy | 1,000 x 1,000 | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exchange the axes | 0.4 µs | 0.8 µs | 30.9 µs | 33.7 µs | 0.58 ms | 0.50 ms |
| Half of the rows | 0.1 µs | 0.6 µs | 6.6 µs | 7.3 µs | 69.3 µs | 60.7 µs |
| Half of the columns | 0.2 µs | 0.7 µs | 8.2 µs | 9.6 µs | 78.9 µs | 71.9 µs |
| Every second column | 0.3 µs | 0.7 µs | 12.9 µs | 12.8 µs | 0.13 ms | 0.12 ms |
| Join two one under the other | 0.2 µs | 1.1 µs | 25.9 µs | 27.3 µs | 0.35 ms | 0.28 ms |
| Join two side by side | 0.2 µs | 1.3 µs | 21.1 µs | 33.6 µs | 0.28 ms | 0.32 ms |

One step of training a network with two layers, on one thread. NumPy's side is
written by hand for this network, without a tape:

| Rows, inputs, middle, outputs | Time | NumPy |
| --- | ---: | ---: |
| 32, 8, 16, 1 | 9.7 µs | 19.8 µs |
| 128, 64, 64, 10 | 0.13 ms | 0.15 ms |
| 512, 256, 128, 10 | 1.83 ms | 1.82 ms |
| 1024, 784, 256, 10 | 17 ms | 16 ms |

Convolution with 3 x 3 filters and pooling over 2 x 2 windows, on one thread, for
8 images of 3 x 32 x 32 with 16 filters and 16 images of 16 x 32 x 32 with 32
filters. NumPy's side is written by hand for each case, without a tape. Max pooling
is faster here, mean pooling takes the same time, and NumPy is still faster at
convolution and at the gradient of mean pooling. Unlike
the other tables, this one comes from an Apple M4 Pro, where both sides run as
x86-64 programs under translation. Don't compare its times with the others:

| Operation | 8 images | NumPy | 16 images | NumPy |
| --- | ---: | ---: | ---: | ---: |
| `conv2d` | 1.06 ms | 0.78 ms | 12.9 ms | 10.0 ms |
| `conv2d` and its gradients | 3.74 ms | 1.92 ms | 44.0 ms | 28.9 ms |
| `max_pool2d` | 0.25 ms | 0.32 ms | 2.58 ms | 3.40 ms |
| `max_pool2d` and its gradient | 0.47 ms | 0.57 ms | 4.98 ms | 6.04 ms |
| `mean_pool2d` | 0.17 ms | 0.17 ms | 1.70 ms | 1.72 ms |
| `mean_pool2d` and its gradient | 0.30 ms | 0.21 ms | 3.15 ms | 2.03 ms |

One step of each optimizer, on one thread:

| Step | 1,000 cells | NumPy | 100,000 cells | NumPy | 1,000,000 cells | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `descent` | 0.1 µs | 1.3 µs | 18.5 µs | 33.5 µs | 0.26 ms | 0.42 ms |
| `Momentum` | 0.2 µs | 2.4 µs | 30.9 µs | 55.2 µs | 0.67 ms | 1.02 ms |
| `Adam` | 1.1 µs | 9.3 µs | 0.12 ms | 0.27 ms | 1.70 ms | 4.29 ms |

The same steps written over the weights, on one thread. NumPy writes over them too:

| Step | Cells | One thread | NumPy |
| --- | ---: | ---: | ---: |
| `descent_in_place` | 100,000 | 12.9 µs | 28.6 µs |
| `descent_in_place` | 1,000,000 | 0.15 ms | 0.27 ms |
| `Momentum` | 100,000 | 26.0 µs | 50.7 µs |
| `Momentum` | 1,000,000 | 0.35 ms | 0.63 ms |
| `Adam` | 100,000 | 0.12 ms | 0.27 ms |
| `Adam` | 1,000,000 | 1.70 ms | 4.92 ms |

Solving with random square matrices and one vector, and least squares for tall ones,
on one thread. NumPy is faster at the large ones. These times are from the Apple M4
Pro under translation too, with NumPy 2.3.5:

| Call | Size | Time | NumPy |
| --- | --- | ---: | ---: |
| `solve` | 10 x 10 | 0.7 µs | 3.9 µs |
| `solve` | 50 x 50 | 19.9 µs | 14.7 µs |
| `solve` | 200 x 200 | 0.61 ms | 0.27 ms |
| `solve` | 500 x 500 | 7.52 ms | 3.49 ms |
| `solve` and its gradients | 10 x 10 | 2.2 µs | 12.7 µs |
| `solve` and its gradients | 50 x 50 | 43.4 µs | 37.2 µs |
| `solve` and its gradients | 200 x 200 | 1.19 ms | 0.57 ms |
| `solve` and its gradients | 500 x 500 | 15.5 ms | 7.51 ms |
| `inverse` | 10 x 10 | 1.1 µs | 3.8 µs |
| `inverse` | 50 x 50 | 37.0 µs | 27.1 µs |
| `inverse` | 200 x 200 | 1.71 ms | 0.90 ms |
| `inverse` | 500 x 500 | 25.0 ms | 13.5 ms |
| `least_squares` | 200 x 10 | 27.5 µs | 0.13 ms |
| `least_squares` | 800 x 40 | 1.20 ms | 2.25 ms |
| `least_squares` | 2000 x 100 | 17.8 ms | 17.3 ms |

### Several threads

These are from another machine, an Apple M4 Pro that runs Linux for x86-64 in
Docker, so compare them only with each other.

| `matmul_on` | One thread | Up to eight threads |
| --- | ---: | ---: |
| 128 x 128 | 0.18 ms | 0.07 ms |
| 256 x 256 | 1.58 ms | 0.30 ms |
| 512 x 512 | 12.5 ms | 1.91 ms |
| 1024 x 1024 | 111 ms | 15.4 ms |

Operations in place use several threads from 300,000 cells on. For 1,000,000 cells:

| In place | One thread | Up to four threads |
| --- | ---: | ---: |
| `combine_in_place`, add | 0.18 ms | 0.05 ms |
| `scale_in_place` | 0.15 ms | 0.04 ms |
| `descent_in_place` | 0.21 ms | 0.06 ms |
| `Momentum` | 0.42 ms | 0.12 ms |
| `Adam` | 1.05 ms | 0.31 ms |

This is as fast as the thread pool of 0.2.1, which couldn't be proved in full, and
up to three times as fast as 0.3.0, which started its threads for each call.

Run `./run bench` with `matmul`, `solving`, `elementwise`, `functions`, `axes`, `moves`, `in_place`, `stacks`, `gradients`, `images` or `optimizers` for this library's
times, and the Python files in [`benches`](benches) for NumPy's.

[Compare a complete classifier training step with NumPy](benches/workload.md),
including the loss, gradients and parameter update.

## Contributing

Ask [usage questions](https://github.com/alexvresearch/rattle-tensor/discussions),
[report a bug](https://github.com/alexvresearch/rattle-tensor/issues) or
read the [contribution guide](CONTRIBUTING.md) for local tests and proof checks.

[Rattle DataFrame](https://github.com/alexvresearch/rattle-dataframe),
[Rattle Parallel](https://github.com/alexvresearch/rattle-parallel) and
[Rattle Machine Learning](https://github.com/alexvresearch/rattle-machine-learning)
are separate libraries. This one doesn't depend on them. It uses
[Rattle Linear Algebra](https://github.com/alexvresearch/rattle-linear-algebra)
to solve equations.

## License

Copyright 2026 [alexvresearch](https://github.com/alexvresearch). Licensed under the [Apache License 2.0](LICENSE).
