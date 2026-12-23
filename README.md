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
> This is an early version without a release. Names can still change.
> Gradients and neural network layers are [planned](ROADMAP.md) and not
> available yet.

## What works today

| Task | Call |
| --- | --- |
| Make an array and read a cell | `Tensor::new`, `get`, `shape`, `data` |
| Keep the cells and change the shape | `reshape` |
| Multiply two matrices | `matmul` |
| Add, subtract, multiply or divide two arrays of one shape | `combine` |
| Do the same with one number | `scale` |
| Add up all cells | `sum` |
| Find the shape that two shapes broadcast to | `broadcast` |

`combine` doesn't broadcast yet. Both arrays need the same shape.

## Installation

[Add the library to a Rattle project](docs/install.md#import-the-bazel-library)
with Bazel or try the example with Docker. The pinned toolchain runs on Linux
x86-64 with AVX2, under translation on Apple silicon.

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

## What the proofs say

A contract names the exact 64-bit operations behind a result and their
order. For `matmul`, each cell is its row times its column, summed from the
first term to the last, and each step multiplies and adds with one rounding.
The proofs make no claim about the distance to a real-number result, and they
don't cover speed.

## Speed

`matmul` works on eight columns and four rows at a time with vector
instructions. These are the best times for square matrices on one core, in an
x86-64 container on an Apple M4 Pro. That processor emulates x86-64, so other
machines will differ. NumPy is version 2.3.5 with OpenBLAS.

| Size | `matmul` | NumPy |
| --- | ---: | ---: |
| 8 x 8 | 0.1 µs | 0.8 µs |
| 64 x 64 | 28.1 µs | 21.7 µs |
| 256 x 256 | 1.84 ms | 1.23 ms |
| 1024 x 1024 | 143 ms | 85.20 ms |
Run `./run bench` for the first column and
[`benches/matmul.py`](benches/matmul.py) for the second.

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
