# LayerNorm rounding

`kernels/layernorm_rows.ptx` uses only IEEE round-to-nearest-even instructions, each named explicitly:

- `add.rn.f32` for the sums, `div.rn.f32` for mean and variance, and `fma.rn.f32` for the squared deviations (one rounding per term);
- `add.rn.f32` for var + eps, then `sqrt.rn.f32`, and `div.rn.f32` for 1 / sqrt;
- `mul.rn.f32` and `fma.rn.f32` for the output.

No approximate instruction (`rsqrt.approx`, `div.approx`, `div.full`, `sqrt.approx`) appears (`kernels/layernorm_rows.ptx:10-12`). The output is therefore a fixed function of the input and B. `harness/specs.py` (`layernorm_reference`) replays the same rounding steps, and the interpreter matches it bit for bit on every LayerNorm case.

The expected error against the float64 definition was measured with `python tools/layernorm_error.py`:

<!-- begin tools/layernorm_error.py -->
| x per row | cols | layernorm_rows.ptx, B = 128 | NumPy float32 two-pass | float64 result rounded to float32 | max abs y |
|---|---|---|---|---|---|
| N(0, 1) | 32 | 4.15e-07 | 4.15e-07 | 1.16e-07 | 3.27 |
| N(0, 1) | 128 | 4.33e-07 | 4.59e-07 | 1.19e-07 | 3.62 |
| N(0, 1) | 1024 | 5.24e-07 | 5.86e-07 | 2.30e-07 | 4.45 |
| N(0, 1) | 4096 | 5.92e-07 | 7.35e-07 | 2.29e-07 | 5.48 |
| U(0, 1) | 32 | 4.42e-07 | 3.99e-07 | 1.18e-07 | 2.40 |
| U(0, 1) | 128 | 4.33e-07 | 4.21e-07 | 1.17e-07 | 2.35 |
| U(0, 1) | 1024 | 4.31e-07 | 4.67e-07 | 1.19e-07 | 2.49 |
| U(0, 1) | 4096 | 5.29e-07 | 5.35e-07 | 1.19e-07 | 2.42 |
| 1000 + N(0, 1) | 32 | 7.57e-05 | 8.98e-05 | 1.19e-07 | 3.38 |
| 1000 + N(0, 1) | 128 | 8.11e-05 | 1.07e-04 | 1.19e-07 | 3.88 |
| 1000 + N(0, 1) | 1024 | 9.13e-05 | 1.04e-04 | 2.32e-07 | 4.30 |
| 1000 + N(0, 1) | 4096 | 7.99e-05 | 7.99e-05 | 2.26e-07 | 5.09 |
| N(0, 1e-3) | 32 | 1.19e-07 | 1.17e-07 | 5.77e-08 | 1.25 |
| N(0, 1e-3) | 128 | 1.32e-07 | 1.32e-07 | 5.85e-08 | 1.27 |
| N(0, 1e-3) | 1024 | 2.12e-07 | 1.82e-07 | 5.90e-08 | 1.49 |
| N(0, 1e-3) | 4096 | 1.80e-07 | 2.31e-07 | 5.96e-08 | 1.78 |

Largest error of layernorm_rows.ptx above: 9.13e-05 (the tests' bound is 0.0001).
<!-- end tools/layernorm_error.py -->

The error grows with |mean| / std of a row. It stays below 6e-7 for N(0, 1) rows and lies between 7.5e-5 and 9.2e-5 when the mean is 1000 times the standard deviation. A plain float32 two-pass computation in NumPy shows the same pattern. The tests' bound of 1e-4 assumes rows with |mean| at most 1000 times their standard deviation (`harness/specs.py:222-224`).

For comparison, Triton's LayerNorm PTX uses `div.full.f32` and `sqrt.approx.ftz.f32` (`triton_ref/ptx/layernorm_rows.sm75.ptx:103-107`). Their error was not measured: the Triton kernels have not been run, since Triton has no Windows build and the GPU run in `RESULTS.md` was on Windows.
