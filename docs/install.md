# Use Rattle Tensor in a project

## Try a program with Docker

Use Git, tar and Docker with Linux x86-64 and AVX2 support. On Apple silicon
the Linux container runs under translation.

```sh
git clone --branch v0.7.0 https://github.com/alexvresearch/rattle-tensor.git
cd rattle-tensor
./run examples/quickstart.rt
```

You can put another program under `examples/` and pass its path to `./run`.

## Use a compiler that you built

By default `./run` uses a [container image](https://github.com/rattle-tools/rattle-toolchain)
that the Rattle community built from
[anthropics/rattle at 3237c14](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
You don't have to trust that build. Bootstrap the compiler from the same
revision and point `RATTLE_SOURCE` at the checkout. Then neither the image
nor Docker is used.

This needs x86-64 Linux with AVX2. The [bootstrap](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source)
takes four to six hours on 12 cores and needs 32 GiB of memory, rustup, gcc
and Bazelisk installed as `bazel`.

```sh
git clone https://github.com/anthropics/rattle.git
git -C rattle checkout 3237c1496bb7566637d2bacf51c67d8c984d4e56
(cd rattle/antt && rustup target add x86_64-unknown-linux-musl)
(cd rattle/rattle && ./bootstrap.sh)
export RATTLE_SOURCE=$PWD/rattle
```

This path was tested with the official source at that revision and the compiler
binary from the image. The full bootstrap has not been run for this library.

From this repository, run a program and check the proofs.

```sh
./run examples/quickstart.rt
./run prove
```

The first run also compiles the standard library, and the
first proof check covers the logic and the standard library too.

## Compile a separate project from main

The [orders library](../examples/consumer/src/lib.rt) uses Tensor as a
dependency. It multiplies a quantity matrix by a column of prices,
then sums the charges. Its [contract](../examples/consumer/specs/Lib.antt)
states how Tensor's shape errors, rounded products and sums determine
the result.

Run the example and the [failure checks](errors.md) at the repository root.

```sh
./run examples/consumer/main.rt
./run examples/failure.rt
```

The first command checks charges of 9 and 22, a total of 31 and a price
table with the wrong number of rows. The second checks what changes
after an error, including optimizer state and operations on the tape.
These commands run assertions using the ordinary example compiler.

To check the orders proof separately, use the Rattle checkout described
above and a clean Linear Algebra checkout at
[`d467fbb`](https://github.com/alexvresearch/rattle-linear-algebra/commit/d467fbb43415aa5d49e37642741016e75b3da45e).
Set `RATTLE_SOURCE` to the absolute path of the upstream `rattle` directory
and `LINEAR_ALGEBRA_SOURCE` to the absolute path of Linear Algebra.

```sh
work=$(mktemp -d)
sh examples/consumer/stage.sh "$work/orders"
(
    cd "$work/orders" || exit 1
    bazel --batch build --jobs=1 \
        --override_module=rattle="$RATTLE_SOURCE" \
        --override_module=rattle_linear_algebra="$LINEAR_ALGEBRA_SOURCE" \
        //:orders
)
```

The [staging script](../examples/consumer/stage.sh) needs a new directory.
It copies the example and the current Tensor sources there. Bazel sees
a [separate module](../examples/consumer/MODULE.bazel) with a local
override for Tensor. The [build rule](../examples/consumer/BUILD.bazel)
names both the public library and the crates referenced in the proof.
In your own project, point the override at your Tensor checkout.

## Import the Bazel library

Use an environment that can [build Rattle from source](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source)
at [revision 3237c14](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
Clone this repository and [Rattle Linear Algebra](https://github.com/alexvresearch/rattle-linear-algebra),
which it uses, beside your project.

```sh
git clone --branch v0.7.0 https://github.com/alexvresearch/rattle-tensor.git
git clone --branch v0.3.0 https://github.com/alexvresearch/rattle-linear-algebra.git
```

In your `MODULE.bazel`, declare both.

```starlark
bazel_dep(name = "rattle")
bazel_dep(name = "rattle_tensor", version = "0.7.0")
local_path_override(
    module_name = "rattle_tensor",
    path = "../rattle-tensor",
)
local_path_override(
    module_name = "rattle_linear_algebra",
    path = "../rattle-linear-algebra",
)
```

Then add `@rattle_tensor//:tensor` to the `deps` of your target and import
`tensor`:

```starlark
rattle_library(
    name = "your_library",
    deps = [
        "@rattle_tensor//:tensor",
        "@rattle//library/std",
    ],
)
```

Point the `rattle` module override at the `rattle` folder of the
upstream checkout.

## Use the contracts in a proof

The target above lets you call `svd` and `eigen` from a proved library.
If your own contracts name terms from another crate, Bazel needs that
crate as a direct dependency too. For example, to state how the values
are ordered with `Rattle.solving.specs` and describe errors with
`Rattle.tensors.specs`, add these two entries to `deps`.

```starlark
"@rattle_tensor//solving:solving",
"@rattle_tensor//tensors:tensors",
```
