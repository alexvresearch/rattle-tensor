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

**rattle-tensor** stores 64-bit floats in row-major order and works on them
by shape, like [NumPy](https://numpy.org/doc/stable/user/basics.broadcasting.html)
arrays or [PyTorch](https://docs.pytorch.org/docs/stable/tensors.html) tensors.
It is written in plain [Rattle](https://github.com/anthropics/rattle), and each
operation is proved as it is added.

> [!NOTE]
> This is an early version. Names can still change.

## What works today

| Task | Call |
| --- | --- |
| Make an array and read a cell | `Tensor::new`, `get`, `shape`, `data` |
| Keep the cells and change the shape | `reshape` |
| Multiply two matrices | `matmul`, `matmul_on` |
| Multiply stacks of matrices | `matmul_each` |
| Add, subtract, multiply or divide two arrays, with broadcasting | `combine` |
| Take the larger or smaller cell, or compare two arrays | `combine` |
| Apply `exp`, `ln`, `tanh`, `sqrt`, `sigmoid` or `relu` to each cell | `map` |
| Exchange two axes, or transpose a matrix | `swap_axes` |
| Take a range of an axis, with a step | `slice` |
| Join two arrays along an axis | `join` |
| Take sums, extremes or means along an axis | `fold`, `mean` |
| Fold all cells into one | `fold_all`, `sum` |
| Add an array up into a smaller shape | `sum_to` |
| Repeat an array to fill a larger shape | `broadcast_to` |
| Do the same with one number | `scale` |
| Add up all cells | `sum` |
| Find the shape that two shapes broadcast to | `broadcast` |
| Record operations and find the gradient of each input | `Tape` |
| Record a dense layer or a loss | `dense`, `mean_squares`, `cross_entropy` |
| Turn scores into shares, or make random weights | `softmax`, `random` |
| Change weights along their gradients | `descent`, `Momentum`, `Adam` |

`combine` matches axes from the last one, and repeats an axis of length one.

## Installation

[Add the library to a Rattle project](docs/install.md#import-the-bazel-library)
with Bazel or try the example with Docker. The pinned toolchain runs on Linux
x86-64 with AVX2, under translation on Apple silicon.
You can also [use a compiler that you built](docs/install.md#use-a-compiler-that-you-built)
from Anthropic's source, without Docker.

```sh
git clone https://github.com/alexvresearch/rattle-tensor.git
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

The [network example](examples/network.rt) trains two dense layers with `Adam`
to tell whether two bits differ:

```text
0 0: 0.00 different
0 1: 1.00 different
1 0: 1.00 different
1 1: 0.00 different
```

## What the proofs say

A contract names the exact 64-bit operations behind a result and their
order. For `matmul`, each cell is its row times its column, summed from the
first term to the last, and each step multiplies and adds with one rounding.
The proofs make no claim about the distance to a real-number result, and they
don't cover speed.

For `Tape`, they cover each recorded operation and the whole walk backwards.
That the slope formula of each operation is its true derivative is only tested,
against small numeric steps.

## Speed

`matmul` works on twelve columns and four rows at a time with vector
instructions. `matmul_on` packs the right matrix once and splits the rows over
threads, which write straight into the result. The threads sleep between
products, so later calls don't start them again. Small matrices, such as
128 x 128, stay on one thread, because waking threads costs more than it saves.

These are the best times for square matrices in an x86-64 container with eight
cores on an Apple M4 Pro. That processor emulates x86-64, so other machines
will differ. NumPy is version 2.3.5 with OpenBLAS.

| Size | One thread | NumPy, one thread | Eight threads | NumPy, eight threads |
| --- | ---: | ---: | ---: | ---: |
| 8 x 8 | 0.1 µs | 0.8 µs | 0.1 µs | 0.9 µs |
| 64 x 64 | 24.0 µs | 21.7 µs | 24.0 µs | 23.9 µs |
| 256 x 256 | 1.42 ms | 1.28 ms | 0.72 ms | 0.19 ms |
| 512 x 512 | 12 ms | 9.86 ms | 2.50 ms | 1.47 ms |
| 1024 x 1024 | 107 ms | 81 ms | 17 ms | 11 ms |

`matmul_each` on stacks of square matrices, on one thread:

| Stack | Time | NumPy |
| --- | ---: | ---: |
| 1,000 of 4 x 4 | 70.8 µs | 61.1 µs |
| 1,000 of 16 x 16 | 0.67 ms | 0.48 ms |
| 100 of 64 x 64 | 2.63 ms | 2.07 ms |
| 10 of 256 x 256 | 16 ms | 13 ms |

Operations on every cell, on one thread:

| Operation | 1,000 cells | NumPy | 100,000 cells | NumPy | 1,000,000 cells | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `combine`, add | 0.2 µs | 0.6 µs | 30.6 µs | 21.3 µs | 0.33 ms | 0.37 ms |
| `combine`, divide | 0.2 µs | 0.6 µs | 31.0 µs | 23.5 µs | 0.33 ms | 0.37 ms |
| `scale` | 0.2 µs | 0.8 µs | 22.7 µs | 16.5 µs | 0.23 ms | 0.30 ms |
| `sum` | 0.1 µs | 1.0 µs | 12.0 µs | 19.5 µs | 0.13 ms | 0.17 ms |

Broadcasting, for a square result, on one thread:

| `combine` | 32 x 32 | NumPy | 316 x 316 | NumPy | 1,000 x 1,000 | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Table plus a row | 0.5 µs | 1.2 µs | 46.0 µs | 38.0 µs | 0.48 ms | 0.53 ms |
| Table plus a column | 0.5 µs | 1.1 µs | 47.0 µs | 35.6 µs | 0.47 ms | 0.50 ms |
| Column times a row | 0.9 µs | 1.5 µs | 60.5 µs | 54.5 µs | 0.61 ms | 0.65 ms |

Functions of each cell, on one thread:

| Function | 1,000 cells | NumPy | 100,000 cells | NumPy | 1,000,000 cells | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Exp` | 5.4 µs | 7.9 µs | 0.33 ms | 0.69 ms | 3.36 ms | 6.91 ms |
| `Ln` | 8.1 µs | 6.5 µs | 0.65 ms | 0.60 ms | 6.56 ms | 6.10 ms |
| `Tanh` | 13.3 µs | 21.3 µs | 1.07 ms | 2.27 ms | 10.97 ms | 23.17 ms |
| `Sigmoid` | 6.7 µs | 10.1 µs | 0.38 ms | 0.75 ms | 3.91 ms | 8.20 ms |
| `Sqrt` | 0.3 µs | 0.9 µs | 23.7 µs | 22.8 µs | 0.26 ms | 0.22 ms |
| `Relu` | 0.2 µs | 1.4 µs | 26.0 µs | 51.7 µs | 0.27 ms | 0.84 ms |
| `Max` with a number | 0.7 µs | 1.3 µs | 60.5 µs | 53.1 µs | 0.66 ms | 0.84 ms |
| `Less` than a number | 0.2 µs | 1.5 µs | 23.3 µs | 39.5 µs | 0.25 ms | 0.41 ms |

Folds of a square matrix along one axis, on one thread:

| `fold` | 32 x 32 | NumPy | 316 x 316 | NumPy | 1,000 x 1,000 | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sum` down each column | 0.2 µs | 2.5 µs | 15.7 µs | 21.9 µs | 0.16 ms | 0.18 ms |
| `Sum` along each row | 0.2 µs | 2.5 µs | 10.7 µs | 22.4 µs | 0.11 ms | 0.18 ms |
| `Largest` down each column | 0.3 µs | 2.0 µs | 28.9 µs | 33.0 µs | 0.29 ms | 0.30 ms |
| `Largest` along each row | 0.6 µs | 2.5 µs | 31.4 µs | 36.7 µs | 0.32 ms | 0.24 ms |

Copies of a square matrix, on one thread. NumPy can also give a view without
copying, and this library can't:

| Copy | 32 x 32 | NumPy | 316 x 316 | NumPy | 1,000 x 1,000 | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exchange the axes | 0.5 µs | 0.7 µs | 43.5 µs | 26.5 µs | 0.50 ms | 0.49 ms |
| Half of the rows | 0.2 µs | 0.5 µs | 8.8 µs | 8.3 µs | 79.4 µs | 0.11 ms |
| Half of the columns | 0.2 µs | 0.8 µs | 11.7 µs | 12.5 µs | 89.9 µs | 0.12 ms |
| Every second column | 0.3 µs | 0.7 µs | 21.5 µs | 11.8 µs | 0.22 ms | 0.11 ms |
| Join two one under the other | 0.2 µs | 1.0 µs | 30.4 µs | 31.8 µs | 0.31 ms | 0.40 ms |
| Join two side by side | 0.2 µs | 1.4 µs | 29.4 µs | 38.0 µs | 0.30 ms | 0.49 ms |

One step of training a network with two layers, on one thread. NumPy's side is
written by hand for this network, without a tape:

| Rows, inputs, middle, outputs | Time | NumPy |
| --- | ---: | ---: |
| 32, 8, 16, 1 | 15.8 µs | 25.3 µs |
| 128, 64, 64, 10 | 0.27 ms | 0.31 ms |
| 512, 256, 128, 10 | 4.48 ms | 4.28 ms |
| 1024, 784, 256, 10 | 47 ms | 39 ms |

One step of each optimizer, on one thread:

| Step | 1,000 cells | NumPy | 100,000 cells | NumPy | 1,000,000 cells | NumPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `descent` | 0.2 µs | 1.3 µs | 33.8 µs | 44.8 µs | 0.36 ms | 0.70 ms |
| `Momentum` | 0.5 µs | 2.3 µs | 68.1 µs | 78.9 µs | 0.70 ms | 1.28 ms |
| `Adam` | 1.2 µs | 8.3 µs | 0.16 ms | 0.25 ms | 1.60 ms | 3.67 ms |

Run `./run bench` with `matmul`, `elementwise`, `functions`, `axes`, `moves`, `stacks`, `gradients` or `optimizers` for this library's
times, and the Python files in [`benches`](benches) for NumPy's.

## Contributing

Ask [usage questions](https://github.com/alexvresearch/rattle-tensor/discussions),
[report a bug](https://github.com/alexvresearch/rattle-tensor/issues) or
read the [contribution guide](CONTRIBUTING.md) for local tests and proof checks.

[Rattle DataFrame](https://github.com/alexvresearch/rattle-dataframe),
[Rattle Parallel](https://github.com/alexvresearch/rattle-parallel) and
[Rattle Machine Learning](https://github.com/alexvresearch/rattle-machine-learning)
are separate libraries. This one doesn't depend on them.

## License

Copyright 2026 [alexvresearch](https://github.com/alexvresearch). Licensed under the [Apache License 2.0](LICENSE).
