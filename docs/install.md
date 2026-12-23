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

## Import the Bazel library

Use an environment that can [build Rattle from source](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source)
at [revision 3237c14](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
Clone this repository beside your project. In your `MODULE.bazel`, declare it.

```starlark
bazel_dep(name = "rattle")
bazel_dep(name = "rattle_tensor", version = "0.0.1")
local_path_override(
    module_name = "rattle_tensor",
    path = "../rattle-tensor",
)
```

Then add `@rattle_tensor//:tensor` to the `deps` of your target and import
`tensor`. Point the `rattle` module override at the `rattle` folder of the
upstream checkout.
