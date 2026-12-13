"""Stand-ins for CuPy, torch and the Triton launcher, so that run_gpu.py and
gpu/loader.py can be run without a GPU (tests/test_run_gpu.py).

They implement only the calls those two files make. Arrays are NumPy arrays; a
RawKernel launch runs the PTX in ptxsim, with every array copied into an allocation of
exactly its size. A Python int or float passed as a kernel argument is rejected, as
CuPy would pass it with the wrong size (8 bytes). Times come from time.perf_counter
and mean nothing.
"""

import time
import types

import numpy as np

import ptxsim


# ------------------------------------------------------------------ CuPy
class FakeCudaDriverError(RuntimeError):
    pass


class _Data:
    def __init__(self, ptr):
        self.ptr = ptr


class FakeDeviceArray(np.ndarray):
    """A NumPy array with CuPy's .data.ptr (16-byte aligned) and .get()."""

    _next = [0x7F0000000000]

    @property
    def data(self):
        ptr = getattr(self, "_ptr", None)
        if ptr is None:
            ptr = self._ptr = FakeDeviceArray._next[0]
            FakeDeviceArray._next[0] += -(-self.nbytes // 256) * 256 + 256
        return _Data(ptr)

    def get(self):
        return np.array(self).view(np.ndarray)


def _asarray(a):
    return np.array(a, copy=True).view(FakeDeviceArray)


def _empty(shape, dtype=np.float32):
    return _asarray(np.full(shape, np.nan, dtype=dtype))


class _RawKernel:
    def __init__(self, module, entry):
        self.module, self.entry = module, entry

    def __call__(self, grid, block, args, *, shared_mem=0):
        mem, bound, copies = ptxsim.GlobalMemory(), [], []
        for a in args:
            if isinstance(a, FakeDeviceArray):
                buf = mem.alloc(np.ascontiguousarray(a).reshape(-1))
                bound.append(buf)
                copies.append((a, buf))
            elif isinstance(a, (np.uint32, np.int32, np.float32)):
                bound.append(a)
            else:
                raise TypeError(f"argument of type {type(a).__name__} would be passed with the wrong size")
        self.module.launch(self.entry, grid, block, bound, mem)
        for a, buf in copies:
            a[...] = mem.read(buf).reshape(a.shape)


class _RawModule:
    def __init__(self, *, path):
        self._module = ptxsim.load(path)

    def get_function(self, entry):
        if entry not in self._module.kernels:
            raise FakeCudaDriverError("CUDA_ERROR_NOT_FOUND: named symbol not found")
        return _RawKernel(self._module, entry)


class _ElementwiseKernel:
    def __init__(self, in_params, out_params, operation, name):
        assert operation == "z = fmaf(a, x, y)", operation

    def __call__(self, a, x, y, z):
        np.copyto(z, (np.float64(a) * x + y).astype(np.float32))
        return z


class _Event:
    def record(self, stream=None):
        self.t = time.perf_counter()

    def synchronize(self):
        pass


class _Device:
    compute_capability = "120"

    def __init__(self, i=0):
        self.id = i

    def synchronize(self):
        pass


def make_cupy():
    runtime = types.SimpleNamespace(
        getDeviceCount=lambda: 1,
        getDeviceProperties=lambda i: {"name": b"stand-in device (ptxsim)"},
        driverGetVersion=lambda: 12090,
        runtimeGetVersion=lambda: 12090,
    )
    cuda = types.SimpleNamespace(
        driver=types.SimpleNamespace(CUDADriverError=FakeCudaDriverError),
        runtime=runtime, Device=_Device, Event=_Event,
        get_elapsed_time=lambda start, end: (end.t - start.t) * 1000.0,
    )
    cp = types.ModuleType("cupy")
    cp.__version__ = "stand-in"
    cp.float32 = np.float32
    cp.cuda, cp.RawModule, cp.ElementwiseKernel = cuda, _RawModule, _ElementwiseKernel
    cp.asarray, cp.empty = _asarray, _empty
    cp.empty_like = lambda a: _empty(a.shape, a.dtype)
    cp.add, cp.maximum, cp.sum, cp.sqrt = np.add, np.maximum, np.sum, np.sqrt
    return cp


# ----------------------------------------------------------------- torch
class FakeTensor(np.ndarray):
    def cuda(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.array(self).view(np.ndarray)

    def clone(self):
        return np.array(self, copy=True).view(FakeTensor)

    def numel(self):
        return self.size


class _TorchEvent:
    def __init__(self, enable_timing=False):
        assert enable_timing

    def record(self):
        self.t = time.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        return (end.t - self.t) * 1000.0


def _layer_norm(x, shape, w, b, eps):
    x64 = np.asarray(x, dtype=np.float64)
    mu = x64.mean(axis=-1, keepdims=True)
    var = ((x64 - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x64 - mu) / np.sqrt(var + eps) * np.asarray(w) + np.asarray(b)).astype(np.float32).view(FakeTensor)


def make_torch():
    """The modules torch, torch.nn and torch.nn.functional, as a dict for sys.modules."""
    torch = types.ModuleType("torch")
    torch.__version__ = "stand-in"
    torch.version = types.SimpleNamespace(cuda="12.8")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, Event=_TorchEvent, synchronize=lambda: None)
    torch.from_numpy = lambda a: np.array(a, copy=True).view(FakeTensor)
    torch.empty_like = lambda t: np.full(t.shape, np.nan, dtype=t.dtype).view(FakeTensor)
    torch.empty = lambda n, device=None: np.full(n, np.nan, dtype=np.float32).view(FakeTensor)
    nn, functional = types.ModuleType("torch.nn"), types.ModuleType("torch.nn.functional")
    functional.layer_norm = _layer_norm
    torch.nn, nn.functional = nn, functional
    return {"torch": torch, "torch.nn": nn, "torch.nn.functional": functional}


# ------------------------------------------------- triton_ref.kernels.launch
def triton_launch(name, *args):
    """Same signature as triton_ref.kernels.launch, computed with NumPy."""
    if name == "vec_add":
        a, b, c = args
        c[...] = a + b
    elif name == "saxpy":
        x, y, a = args
        y[...] = np.float32(a) * x + y
    elif name in ("relu_max", "relu_where"):
        x, y = args
        y[...] = np.maximum(x, 0)
    elif name == "row_sum":
        m, out = args
        out[...] = m.sum(axis=1)
    elif name == "block_sum":
        x, partial = args
        partial[...] = x.reshape(-1, 256).sum(axis=1)
    elif name == "layernorm_rows":
        x, y, w, b, eps = args
        y[...] = _layer_norm(x, (x.shape[1],), w, b, eps)
    else:
        raise KeyError(name)
