# Training a spectrum classifier

[Latest comparison · Reducing broadcast gradients](workload-bias.md)

One sample is one CPU minibatch update on 2,048 synthetic spectra. Each row
has 128 noisy bins. One of 16 bands of eight bins carries an added unit signal.
The target is the band's one-hot label. The classes occur equally often.
Both programs generate the same features and initial parameters by modular
arithmetic in row-major order. This measures training throughput on a fixed
batch and says nothing about accuracy on measured spectra.

A dense layer with 128 tanh units feeds 16 class scores. Both programs
subtract the row maximum before computing mean cross entropy. They compute
gradients for both weight matrices and both bias vectors and apply one
SGD update with learning rate 0.05. They use float64 and one CPU thread.

[Rattle](workload.rt) builds a fresh tape, including the copies it owns,
and uses `dense`, `cross_entropy`, `Tape::backward` and `descent`.
[NumPy](workload.py) provides a vectorized CPU baseline with BLAS matrix
products. It uses the analytical score gradient (softmax minus target,
divided by batch size) and the tanh derivative. The comparison includes
the cost of automatic differentiation on the Rattle side. It cannot
isolate matrix multiplication speed or compare two autodiff engines.

Each process warms up once, then starts from the original inputs again.
The timer reports nanoseconds per update, including the forward pass, loss,
backward pass and creation of new parameters. Input generation, warm-up,
output formatting and comparison are outside the timer.

The check compares shapes and all 37,153 values across the loss, four
gradients and four updated tensors. It requires finite results within
`1e-12 + 1e-10 * abs(reference)` to allow for differences in reduction
order and math functions, with an absolute floor for gradients near zero.

## Local measurements

| Implementation | Median (ms) | Min–max (ms) |
| --- | ---: | ---: |
| Rattle | 13.946 | 13.447–14.441 |
| NumPy 2.5.5 | 14.228 | 13.911–14.642 |

All 37,153 values agreed to within 5 × 10⁻¹⁶. NumPy uses explicit gradients for this model. Rattle builds and differentiates a tape. The sample ranges overlap, so the ordering is inconclusive.

[All seven pairs and source hashes](workload.json) · [Rattle program](workload.rt) · [Reference and checks](workload.py) · [Timing driver](measure.py)

Measured on 27 December 2026 using [library revision 81ad85b](https://github.com/alexvresearch/rattle-tensor/tree/81ad85b6f94b22ff7172b9df257404146d5e9493).
An Apple M4 Pro ran Linux x86-64 containers under translation in an eight-vCPU
ARM Linux VM. These timings describe this workload and environment. Native
hardware, other inputs and different compiler settings can change the result.

The driver checks a preliminary pair and rejects missing, extra and malformed
output. It then runs seven pairs in fresh processes with one warm-up per side,
alternating which side goes first. Every pair must pass the output checks.
The library proof build ran separately. The timed program uses `-O3` and
`--unproved`. The timing harness and comparison are runtime checks.

## Reproduce the comparison

Use a Linux x86-64 environment with Python 3.12 and the repository’s usual build prerequisites. From the repository root run

```sh
set -e
mkdir -p .work/bench
python3.12 -m venv .work/bench/venv
.work/bench/venv/bin/python -m pip install numpy==2.5.5
./run build-workload > .work/bench/workload
chmod +x .work/bench/workload
.work/bench/venv/bin/python -B benches/measure.py .work/bench/workload
```

Append `--smoke` to the last command for a single correctness check.
