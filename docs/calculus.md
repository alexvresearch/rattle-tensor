# Are the gradients right?

The [calculus](../calculus/specs/Lib.antt) crate proves, on real numbers, that
the backward pass of a tape gives the derivatives of the cell that it starts
from. There is no code in it to run. `./run prove` checks it with the rest.

## The theorem

[`Tape.gradients`](../calculus/specs/Tape.antt) is about any list of steps, in
the order in which a tape records them. Move one cell of one given array, and
keep the other given cells where they are. Then the starting cell has a
derivative, and it is the number that the backward pass leaves at the moved cell.

`Tape.along` is the same for given arrays whose cells all move at once: the
derivative is the sum of each change times the speed of its cell.

[`inverse-square-slope`](../calculus/specs/Examples.antt) is a small example. It
runs `1 / x` through `inverse`, squares it with a matrix product, and reads
`-2 / x³` from the backward pass.

## Which steps are covered

| Recorded by the tape | Step in the theorem | Where it holds |
| --- | --- | --- |
| `Cells` | `cells` | `Negate`, `Exp`, `Tanh` and `Sigmoid` everywhere, `Ln` and `Sqrt` above zero, `Relu` and `Abs` away from zero |
| `Pairs`, also with broadcasting | `pairs` | `Add`, `Sub` and `Mul` everywhere, `Div` with a divisor that isn't zero, `Max`, `Min` and the tests where the two cells differ |
| `Shaped`, `Repeated`, `Turned`, `Cuts`, `Views`, `Pads` | `picks` | Everywhere |
| `Peaks` | `picks` | Where each line has a single largest or smallest cell |
| `Joins`, `Along` | `joins`, `adds` | Everywhere |
| `Product`, `Matrices` | `product` | Everywhere |
| `Inverts`, `Solves` | `inverts`, `solves` | Where the matrix has an inverse. That the inverse has a derivative is proved too. |
| `Determines`, `Logs` | `determines`, `logs` | Where the matrix has an inverse and one order of its rows works for the pivots all along |
| `Values` | `values` | Where the vectors change continuously |
| `Eigenvectors` | `eigenvectors` | Symmetric matrices with distinct eigenvalues, where the vectors change continuously |
| `SingularVectors` | `left-vectors`, `right-vectors` | Distinct singular values other than zero, where the vectors change continuously. The matrix can be square, tall or wide. |

For values and vectors, continuity is all that the theorem asks for. Their
derivatives follow from it. A column that changes sign between two calls to
`eigen` or `svd` breaks it.

## At ties and kinks

`Relu` and `Abs` have no derivative at zero, which is
[proved](../calculus/specs/Kinks.antt) too. The tape has to pass something there:

- `Relu` and `Abs` pass zero.
- `Max` and `Min` pass the whole change to the right cell when both are equal.
- `Less`, `AtMost` and `Equal` jump at a tie, and pass zero.
- A largest or smallest cell along an axis shares the change between all equal
  cells. The theorem doesn't cover that case.

For the first two, a straight line with the slope that the tape uses touches the
function at that place and never crosses it.

## What this doesn't say

- The theorem is about real numbers. The library rounds after each step, and
  nothing here bounds how far that takes a gradient.
- The slope formulas of single cells are the same ones that the
  [float contracts](../slopes/specs/Lib.antt) use, and
  [`code`](../calculus/specs/Formula.antt) and [`code-left`](../calculus/specs/Sides.antt)
  prove it. For arrays and matrices the
  steps of the theorem are written out again on real numbers. The table above is
  how they correspond, and no proof connects the two.
- Moving one cell of a symmetric matrix makes it lose its symmetry. For
  `eigenvectors` and `eigenvalues` use `Tape.along` with symmetric speeds, or
  build the symmetric matrix on the tape.
- The cofactor rule that `backward_with_cofactors` uses for a matrix without an
  inverse is only tested.
- For a determinant the theorem takes the product of the pivots with a fixed
  sign. It doesn't prove that another order of the rows gives the same number.
