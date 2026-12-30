# Share a Threads pool across matrix products

Use this optional module on main when your application already owns a
[Threads pool](https://github.com/alexvresearch/rattle-threads). You can
choose how many output rows travel together without dividing a dot product
between workers. The ordinary Tensor methods and dependencies stay the same.

```rust
let pool = threads::Pool::new(4);
let prices = [3.0, 5.0, 2.0, 7.0, 1.0, 0.0];
let units = [7.0, 2.0];
let totals = tiles::checked_matmul(&pool, &prices, &units, 3, 2, 1, 2);
assert_eq!(totals.unwrap(), vec![31.0, 28.0, 7.0]);
```

The first tile writes two totals. The last tile writes one. Both read the
same packed columns. On tiny inputs the serial kernel can cost less than
scheduling the work.

## Choose shapes and a tile height

Pass two flat row-major slices, then `rows`, `inner`, `cols` and `tile_rows`.
The left slice has `rows × inner` cells, the right has `inner × cols`.
The result is a row-major vector of `rows × cols` cells.

- `checked_matmul` returns `None` before packing or dispatch if an input
  length is wrong, a shape product overflows or the output reaches 2⁶⁰
  cells. This checks addressable sizes. You still need memory for the
  output, column panels and scheduling.
- `matmul` takes the same arguments and returns the vector directly. Its
  caller must already satisfy those size and length conditions.
- A zero tile height means one row. Heights above the row count use one
  tile for a nonempty result. Zero rows or columns return an empty vector.
  A zero inner dimension gives a zero for every output cell.

The [contract](specs/Lib.antt) covers the full product, each tile's rows
and nonoverlapping output ranges. Each cell follows the kernel's sequence
of fused multiply-adds. As in the kernel, the proof treats NaNs alike.
The two functions inherit the pool's progress assumptions. Their guarantees
apply on return. No particular thread count or scheduling order is promised.

## Run the comparison

Use the [Tensor toolchain](../docs/install.md) with the image cached, or a
compiler you built. From the Tensor root, pass a Git clone containing
[the pinned Threads commit](https://github.com/alexvresearch/rattle-threads/commit/d955c2a0eb505582b0b2b0f1b79dd874be517329).

```sh
sh tiles/test.sh ../rattle-threads
```

The [test](tests/main.rt) compares finite results bit for bit with
`kernels::matmul`, including cancellation, uneven final tiles, empty
dimensions and four simultaneous callers sharing one pool. It also
checks rejection and input preservation. A passing run prints `tiles ok`.

## Check the proofs

Set `RATTLE_SOURCE` to the absolute path of the upstream `rattle`
directory containing the bootstrapped compiler, as in the
[downstream build](../docs/install.md#compile-a-separate-project-from-main).

```sh
work=$(mktemp -d)
sh tiles/stage.sh ../rattle-threads "$work/product"
(
    cd "$work/product" || exit 1
    bazel --batch build --jobs=1 --override_module=rattle="$RATTLE_SOURCE" //:tiles
)
```

The staging command copies this module and the current Tensor kernel. It
extracts Threads from the pinned Git object, so edits in that clone do
not enter the build. Use a new directory outside both source trees.
The staged target is separate from the main library's `./run prove`.
