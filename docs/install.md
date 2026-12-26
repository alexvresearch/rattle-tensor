# Use Rattle Tensor in a project

## Try a program with Docker

Use Git, tar and Docker with Linux x86-64 and AVX2 support. On Apple silicon
the Linux container runs under translation.

```sh
git clone https://github.com/alexvresearch/rattle-tensor.git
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

## Import the Bazel library

Use an environment that can [build Rattle from source](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source)
at [revision 3237c14](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
Clone this repository and [Rattle Linear Algebra](https://github.com/alexvresearch/rattle-linear-algebra),
which it uses, beside your project.

```sh
git clone --branch v0.6.0 https://github.com/alexvresearch/rattle-tensor.git
git clone --branch v0.2.1 https://github.com/alexvresearch/rattle-linear-algebra.git
```

In your `MODULE.bazel`, declare both.

```starlark
bazel_dep(name = "rattle")
bazel_dep(name = "rattle_tensor", version = "0.6.0")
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
