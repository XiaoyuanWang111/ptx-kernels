# GPU results

Written by `run_gpu.py` on 2026-12-13 14:10:04 UTC. Regenerate with `python run_gpu.py`; do not edit by hand.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| Compute capability | sm_120 |
| NVIDIA driver | 610.74 |
| CUDA version supported by the driver | 13.3 |
| CUDA runtime used by CuPy | 12.9 |
| OS | Windows-11-10.0.26300-SP0 |
| Python | 3.12.10 |
| NumPy | 2.5.5 |
| CuPy | 14.2.0 |
| torch | not available |
| Triton | not installed (skipped on Windows: Triton publishes no native Windows wheels (run under WSL2 or Linux)) |

## Correctness

The cases of `harness/specs.py`, loaded from `kernels/*.ptx` through `gpu/loader.py`. A case passes when the output equals the exact reference bit for bit (NaN compared as NaN except where the kernel only moves bits), no guard cell after an output buffer changed, and, for `layernorm_rows`, the float64 bound holds.

| kernel | cases | passed | bit-exact | max abs error vs float64 (finite outputs) |
|---|---|---|---|---|
| vec_add | 35 | 35 | 35 | 2.38e-07 |
| vec_add_v4 | 35 | 35 | 35 | 2.38e-07 |
| saxpy | 39 | 39 | 39 | 4.77e-07 |
| relu_max | 35 | 35 | 35 | 0 |
| relu_selp | 35 | 35 | 35 | 0 |
| row_sum | 24 | 24 | 24 | 7.97e-06 |
| block_sum | 20 | 20 | 20 | 3.06e-06 |
| layernorm_rows | 15 | 15 | 15 | 8.08e-05 |

**238 of 238 cases passed.**

## Timing

Median over 7 trials of the mean time per launch of 100 back-to-back launches, measured with two CUDA events on the launching stream after 20 warm-up launches (`gpu/loader.py`: `time_cupy` for PTX and CuPy, `time_torch` for torch and Triton). Nominal GB/s = bytes of inputs plus outputs, each counted once, divided by the PTX time; it is not a measured DRAM figure.

| kernel | size | PTX (us) | nominal GB/s | baseline | baseline (us) | Triton (us) | Triton max abs error vs float64 |
|---|---|---|---|---|---|---|---|
| vec_add | n = 16777216 | 597.4 | 337.0 | cupy.add | 597.8 | - | - |
| vec_add_v4 | n = 16777216 | 594.7 | 338.5 | cupy.add | 597.3 | - | - |
| saxpy | n = 16777216 | 592.7 | 339.7 | cupy.ElementwiseKernel fmaf, out of place | 597.5 | - | - |
| relu_max | n = 16777216 | 409.4 | 327.8 | cupy.maximum | 409.1 | - | - |
| relu_selp | n = 16777216 | 407.9 | 329.0 | cupy.maximum | 422.7 | - | - |
| row_sum | 65536 x 256 | 443.6 | 151.9 | cupy.sum(axis=1) | 196.2 | - | - |
| block_sum | n = 16777216, B = 256 | 451.1 | 149.4 | cupy reshape(-1, 256).sum(axis=1) | 196.5 | - | - |
| layernorm_rows | 65536 x 128, B = 128 | 452.1 | 148.4 | CuPy expression (several kernels) | 1490.2 | - | - |

LayerNorm at the timing size: max |PTX - float64 definition| = 8.9e-07.

## Notes

- torch: torch is not installed; the LayerNorm baseline is a CuPy expression instead.
- Triton column: skipped on Windows: Triton publishes no native Windows wheels (run under WSL2 or Linux).
