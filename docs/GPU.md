# Running on a GPU

`run_gpu.py` runs the 238 cases of `harness/specs.py` on an NVIDIA GPU, times every kernel and writes `RESULTS.md`. It works on Windows and Linux. From the repository folder:

```bash
pip install cupy-cuda12x "cuda-toolkit[cudart,nvrtc]==12.*" numpy pytest
python run_gpu.py
```

`python run_gpu.py --no-timing` checks correctness only. `python -m pytest` also runs the GPU cases when CuPy finds a device.

## What it needs

- **Driver.** An NVIDIA driver that supports the GPU. `RESULTS.md` records the driver version and the CUDA version it supports.
- **No CUDA Toolkit installation.** In the CuPy 14.2.0 source, `cupy.RawModule(path=...)` hands the file to `cuModuleLoad`, so the driver compiles the PTX; no compiler is involved (`gpu/loader.py`, module docstring). CuPy itself calls the CUDA runtime library (cudart) for device queries, memory and events. Its Windows build loads that library at the first call (`cupy_backends/cuda/api/_runtime_softlink.pxi`, located through `cuda-pathfinder`), and the `cuda-toolkit[cudart]` wheel on PyPI provides it (4 MB). This was read in the source and in the wheel; the install line above is the one used for the run in `RESULTS.md` (Windows 11, Python 3.12, CUDA runtime 12.9).
- **NVRTC for the baselines.** CuPy compiles its own kernels with NVRTC, and they serve as the baselines (`cupy.add`, `cupy.maximum`, `cupy.sum`, an `ElementwiseKernel` for saxpy). `cuda-toolkit[nvrtc]` provides it (76 MB). Without it, the baseline column says "not measured", and `RESULTS.md` notes why. The PTX kernels do not need it.
- **Python and NumPy.** cupy-cuda12x 14.2.0 has wheels for Python 3.10 to 3.14 on win_amd64 and manylinux x86_64, and requires `numpy>=2.0,<2.6` (PyPI metadata).
- **Optional extras.**
  - `pip install "cupy-cuda12x[ctk]"` installs every CUDA library CuPy can use (cuBLAS, cuSOLVER and the rest, about 1.6 GB on Windows). This run needs only the two above.
  - torch with CUDA adds `torch.nn.functional.layer_norm` as the LayerNorm baseline. Without torch, a CuPy expression is used.
  - Triton publishes no Windows wheels: Triton 3.9.0 on PyPI has manylinux wheels only. On Windows, `run_gpu.py` skips the Triton column and writes a one-line note in `RESULTS.md`. To fill that column, run under WSL2 or Linux with `pip install torch triton`.
- **Windows warning.** On Windows without a CUDA Toolkit, CuPy 14.2.0 may print "CUDA path could not be detected. Set CUDA_PATH environment variable if CuPy fails to load." (`cupy/_environment.py`, `_setup_win32_dll_directory`). It is a warning, and the PTX path does not use the toolkit.

## What `run_gpu.py` does

1. It prints the environment.
2. It runs the 238 cases on the GPU through `gpu/loader.py`. 4096 guard cells after every output buffer catch writes past the end, and they are checked after each launch.
3. It times each kernel.
4. It writes `RESULTS.md` with these fields:
   - GPU name and compute capability;
   - driver version and the CUDA version the driver supports, and the CUDA runtime CuPy uses;
   - OS and the Python, NumPy, CuPy, torch and Triton versions;
   - PASS/FAIL counts and the maximum error per kernel;
   - the timings.

## How timing is done

The timing code is `time_cupy` and `time_torch` in `gpu/loader.py`.

1. Each function runs 20 times to warm up, followed by a device synchronisation.
2. A trial records a CUDA event, issues 100 back-to-back launches on the same stream, records a second event and waits for it.
3. The time per launch is the elapsed time between the events divided by 100.
4. This is repeated for 7 trials, and the median is reported.

CuPy calls use CuPy events; torch and Triton calls use torch events on torch's current stream. The events bracket the launches on the GPU's timeline. If the host issues launches more slowly than the GPU runs them, the gaps count toward the result. The sizes are fixed in `run_gpu.py`:

- elementwise kernels: n = 2^24, 64 MiB per array;
- `row_sum`: 65536 x 256;
- `layernorm_rows`: 65536 x 128 with B = 128;
- `block_sum`: n = 2^24, B = 256.

"Nominal GB/s" in `RESULTS.md` is the bytes of the inputs and outputs, each counted once, divided by the time. It is not a measured DRAM rate.

## Target and PTX version

Every kernel declares the same three directives (`kernels/vec_add.ptx:7-9`): `.version 7.0`, `.target sm_52` and `.address_size 64`.

- **Why it loads on newer GPUs.** `.target sm_52` asks for nothing that a GPU from sm_52 on lacks. The CUDA driver compiles PTX for the GPU it runs on. `cuda.h` of CUDA 12.9 documents this in two places:
  - `cuModuleLoad` takes "a PTX file either as output by nvcc or handwritten" (line 7590).
  - The JIT target defaults to `CU_JIT_TARGET_FROM_CUCONTEXT`, which "Determines the target based on the current attached context (default)" (line 1206).

  These line numbers refer to the header in the `nvidia-cuda-runtime-cu12` 12.9.79 wheel, which is not part of this repository.
- **Why `.version 7.0`.** It is the PTX ISA version that CUDA 11.0 introduced, according to the CUDA 11.0 release notes. Any driver that supports sm_75 to sm_120 GPUs is newer than that.
- **What was checked.** ptxas 12.9.86 and ptxas 13.5.79 assemble every file with no error and no warning for sm_75, sm_80, sm_86, sm_89, sm_90, sm_100 and sm_120 (`tests/test_kernels.py`, `test_kernel_assembles_with_ptxas`).
- **On a GPU.** The driver (610.74, CUDA 13.3) compiled all seven files for an RTX 5060 Laptop GPU (sm_120), and every case passed (`RESULTS.md`). Other GPUs and drivers were not tried. If a driver refuses a file, `gpu/loader.py` (`explain_load_error`) reports the driver's error and runs ptxas, when one is found, to point at the line.
