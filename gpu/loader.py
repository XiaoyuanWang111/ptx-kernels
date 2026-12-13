"""Run the PTX files on an NVIDIA GPU through CuPy, on Linux or Windows.

Loading: cupy.RawModule(path=...) hands the file, as written, to the CUDA driver.
In CuPy 14.2.0 the call chain is RawModule.get_function -> _get_raw_module ->
Module.load_file (cupy/_core/raw.pyx, cupy/cuda/function.pyx) -> driver.moduleLoad
-> cuModuleLoad (cupy_backends/cuda/api/driver.pyx), and cuModuleLoad accepts "a PTX
file either as output by nvcc or handwritten" (cuda.h of CUDA 12.9). The driver
JIT-compiles the PTX for the GPU present. This path compiles no CUDA C, and the
buffers are moved with plain copies (cupy.asarray, .get()), so it needs no CUDA
Toolkit installation and no NVRTC. CuPy itself needs the CUDA runtime library
(cudart) for device queries, memory and events; `pip install
"cuda-toolkit[cudart]==12.*"` provides it. The CuPy baselines in run_gpu.py also
need NVRTC (`cuda-toolkit[nvrtc]`).

Arguments: a cupy.ndarray is passed as its device address (8 bytes, for .u64);
numpy.uint32 and numpy.float32 as 4 bytes (.u32, .f32). A Python int would be passed
as 8 bytes and a Python float as float64, which would not match the parameters.
"""

import sys
from pathlib import Path

import numpy as np

try:
    import cupy as cp
except ImportError:  # the CPU tests and the interpreter do not need CuPy
    cp = None

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.specs import SENTINEL  # noqa: E402
from ptxsim.ptxas import assemble, find_ptxas  # noqa: E402

GUARD = 4096  # float32 guard cells after every writable buffer (>= 1024 threads x 4 elements)
WARMUP, TRIALS = 20, 7  # timing: launches before measuring; timed trials (the median is reported)
_SENTINEL_BITS = int(np.array(SENTINEL, dtype=np.float32).view(np.uint32))


class GpuUnavailable(RuntimeError):
    pass


def gpu_status():
    """(True, "") when CuPy can see a CUDA device, else (False, reason)."""
    if cp is None:
        return False, "CuPy is not installed (see README.md, Running on a GPU)"
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except Exception as e:  # no driver, or no device
        return False, f"no usable CUDA device ({type(e).__name__}: {e})"
    if count < 1:
        return False, "no CUDA device"
    return True, ""


class _Handle:
    def __init__(self, dev, shape, size, writable):
        self.dev, self.shape, self.size, self.writable = dev, shape, size, writable


class GpuBackend:
    """The backend interface of harness.specs, on the current CUDA device."""

    name = "gpu"

    def __init__(self):
        ok, why = gpu_status()
        if not ok:
            raise GpuUnavailable(why)
        self._kernels = {}

    def array(self, host, writable=False):
        host = np.ascontiguousarray(host, dtype=np.float32)
        flat = host.ravel()
        if writable:  # guard cells after the data catch writes past the end
            flat = np.concatenate([flat, np.full(GUARD, SENTINEL, dtype=np.float32)])
        dev = cp.asarray(flat)
        if dev.data.ptr % 16:
            raise RuntimeError("device buffer is not 16-byte aligned; vec_add_v4 requires it")
        return _Handle(dev, host.shape, host.size, writable)

    def kernel(self, ptx_path, entry):
        """The CuPy RawKernel for `entry` in the PTX file (loaded once, then cached)."""
        key = (str(ptx_path), entry)
        if key not in self._kernels:
            path = Path(ptx_path).resolve()
            try:
                module = cp.RawModule(path=str(path))
                # CuPy loads lazily: cuModuleLoad and cuModuleGetFunction both run here.
                self._kernels[key] = module.get_function(entry)
            except cp.cuda.driver.CUDADriverError as e:
                raise RuntimeError(explain_load_error(e, path, entry)) from e
        return self._kernels[key]

    def launch(self, ptx_path, entry, grid, block, args):
        kernel = self.kernel(ptx_path, entry)
        dev_args = tuple(a.dev if isinstance(a, _Handle) else a for a in args)
        kernel(tuple(grid), tuple(block), dev_args)
        cp.cuda.Device().synchronize()  # surface launch and memory faults here

    def read(self, handle):
        return handle.dev[:handle.size].get().reshape(handle.shape)

    def guard_intact(self, handle):
        if not handle.writable:
            return True
        guard = handle.dev[handle.size:].get()
        return bool(np.all(guard.view(np.uint32) == _SENTINEL_BITS))


def explain_load_error(err, path, entry):
    text = str(err)
    lines = [f"Loading {entry!r} from {path} failed: {text}"]
    if "NOT_FOUND" in text:
        lines.append(f"The module loaded but has no '.visible .entry {entry}'.")
        return "\n".join(lines)
    if "UNSUPPORTED_PTX_VERSION" in text:
        lines.append("The driver is older than the file's .version line.")
    lines.append("The driver reports only an error code; ptxas gives the line number.")
    ptxas = find_ptxas()
    if ptxas is not None:
        cc = cp.cuda.Device().compute_capability
        rc, out = assemble(ptxas, path, f"sm_{cc}")
        lines.append(f"{ptxas} -arch=sm_{cc} (exit code {rc}):\n{out}")
    else:
        lines.append("No ptxas found (pip install nvidia-cuda-nvcc-cu12 provides one).")
    return "\n".join(lines)


def time_cupy(fn, warmup=WARMUP, repeats=100, trials=TRIALS):
    """Median and minimum time per call of fn() in microseconds, measured with CUDA
    events on the current CuPy stream around `repeats` back-to-back calls."""
    for _ in range(warmup):
        fn()
    cp.cuda.Device().synchronize()
    per_call = []
    for _ in range(trials):
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        per_call.append(cp.cuda.get_elapsed_time(start, end) * 1000.0 / repeats)
    return float(np.median(per_call)), float(np.min(per_call))


def time_torch(fn, warmup=WARMUP, repeats=100, trials=TRIALS):
    """As time_cupy, with torch.cuda events on torch's current stream."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    per_call = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        per_call.append(start.elapsed_time(end) * 1000.0 / repeats)
    return float(np.median(per_call)), float(np.min(per_call))
