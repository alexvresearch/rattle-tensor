# Reducing broadcast gradients

For addition, each input receives the incoming gradient reduced
to that input's shape. When the left operand and the gradient already
have the output shape, [backpropagation](../gradients/src/lib.rt) can
skip expanding the left operand and building an intermediate gradient.
It still validates broadcast compatibility. The [tests](../gradients/tests/main.rt)
check both a matrix gradient and a flat gradient in output order.

Each row reports the median and range of seven rounds of the
[same workload](workload.md). The reduction is relative to the
[previous revision](https://github.com/alexvresearch/rattle-tensor/tree/ac80b070d92878c7724d74abadc22cd1a1502e05).

| Run | Before (ms) | After (ms) | NumPy (ms) | Reduction |
| --- | ---: | ---: | ---: | ---: |
| First | 13.772 (13.535–14.093) | 13.281 (13.141–13.381) | 14.098 (13.961–14.497) | 3.6% |
| Repeat | 13.755 (13.526–13.971) | 13.309 (13.211–13.754) | 14.142 (13.796–14.192) | 3.2% |

The new build took less time in 13 of 14 paired rounds.

[Samples, checks and binary hashes](workload-bias.json) · [Driver](revisions.py)

Each run trains one minibatch of 2,048 spectra. The check covers
37,153 output values. The largest absolute difference from the NumPy
reference was 4.44e-16. Timings include the
forward pass, backward pass and parameter update.

## Reproduction

Build `./run build-workload` in each checkout using the
[workload instructions](workload.md). From this checkout run
`python3 benches/revisions.py /path/to/before /path/to/after` with
the two executables and the same Python dependencies.

On 27 December 2026 we used translated x86-64 Linux containers on an
Apple M4 Pro with eight virtual CPUs. The driver discards a warmup
round, rotates program order and starts each round in a fresh process.
It checks that the two builds print identical results and compares
them against the reference. We ran the proofs separately from the
`-O3 --unproved` timing builds. Results apply to this workload and host.
