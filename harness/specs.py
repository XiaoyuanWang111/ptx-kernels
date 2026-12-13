"""Kernel specifications shared by the CPU tests, the GPU tests and run_gpu.py.

For every kernel: the PTX file and entry, the launch shape, the test cases, and two
references computed with NumPy on the host:
- an exact reference that performs the kernel's float32 operations in the kernel's
  order with the same rounding, so a correct run must match it bit for bit
  (NaN results compared as NaN, except where the kernel only moves bits);
- a float64 reference of the mathematical definition, reported as an error figure.

A backend supplies four operations, so the same cases run on the interpreter
(harness.backends.SimBackend) and on a GPU (gpu.loader.GpuBackend):
    array(host, writable=False) -> handle     copy of a host array
    launch(ptx_path, entry, grid, block, args)
    read(handle) -> host array               the logical elements only
    guard_intact(handle) -> bool             no write landed past the end
"""

import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ptxsim import fp

ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = ROOT / "kernels"
SENTINEL = np.float32(-12345.0)  # initial value of every output element


@dataclass
class Outcome:
    ok: bool
    bit_exact: bool
    max_err_exact: float  # max |got - exact reference| over elements that differ in bits
    max_err_f64: float  # max |got - float64 reference| over finite elements
    guard_ok: bool
    detail: str = ""


@dataclass
class Case:
    kernel: str
    label: str
    params: dict = field(default_factory=dict)

    @property
    def id(self):
        return f"{self.kernel}-{self.label}"


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def f32_from_bits(bits):
    return np.asarray(bits, dtype=np.uint32).view(np.float32)


def compare(got, want, want64=None, keep_nan_bits=False):
    """(bit_exact, max_err_exact, max_err_f64) for float32 arrays of the same shape."""
    got = np.ascontiguousarray(got, dtype=np.float32).ravel()
    want = np.ascontiguousarray(want, dtype=np.float32).ravel()
    same = _bits(got) == _bits(want)
    if not keep_nan_bits:
        same |= np.isnan(got) & np.isnan(want)
    bit_exact = bool(same.all())
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
        diff[same] = 0.0
        diff[np.isnan(diff)] = np.inf
        err_exact = float(diff.max()) if diff.size else 0.0
        err64 = 0.0
        if want64 is not None:
            w64 = np.asarray(want64, dtype=np.float64).ravel()
            fin = np.isfinite(w64) & np.isfinite(got)
            if fin.any():
                err64 = float(np.abs(got[fin].astype(np.float64) - w64[fin]).max())
    return bit_exact, err_exact, err64


def is_power_of_two(b):
    return b >= 1 and (b & (b - 1)) == 0


# --------------------------------------------------------------------- data
def special_values():
    """float32 values that exercise IEEE edge cases: NaNs (quiet, negative, signalling
    payload), infinities, signed zeros, subnormals, extremes and ordinary numbers."""
    bits = [
        0x7FC00000, 0xFFC00001, 0x7F800001,  # NaNs
        0x7F800000, 0xFF800000,  # +inf, -inf
        0x00000000, 0x80000000,  # +0, -0
        0x00000001, 0x80000001, 0x007FFFFF,  # smallest subnormals, largest subnormal
        0x00800000, 0x80800000,  # smallest normals
        0x7F7FFFFF, 0xFF7FFFFF,  # largest finite
        0x3F800000, 0xBF800000, 0x3F000000, 0x40490FDB,  # 1, -1, 0.5, pi
        0x3F800001, 0x33800000,  # 1 + 2^-23, 2^-24
    ]
    return f32_from_bits(np.array(bits, dtype=np.uint32))


def _pairs():
    s = special_values()
    a = np.repeat(s, len(s))
    b = np.tile(s, len(s))
    return a, b


def _rng(case):
    """A generator seeded from the case id, so every run sees the same data."""
    return np.random.default_rng(zlib.crc32(case.id.encode()))


def _random(rng, n, scale=1.0):
    return (rng.standard_normal(n) * scale).astype(np.float32)


# ---------------------------------------------------------------- launches
def grid_1d(threads, block):
    return (max(1, -(-threads // block)),)


def _check_power_of_two(block):
    if not is_power_of_two(block):
        raise ValueError(f"block size {block} must be a power of two for this kernel")


# --------------------------------------------------------------- references
def exact_fma(a, b, c):
    """Elementwise a * b + c rounded once, via ptxsim.fp (checked against exact
    rational arithmetic in tests/test_fp.py)."""
    a, b, c = np.broadcast_arrays(*(np.asarray(v, dtype=np.float32) for v in (a, b, c)))
    out = [fp.fma(int(x), int(y), int(z)) for x, y, z in zip(_bits(a).ravel(), _bits(b).ravel(), _bits(c).ravel())]
    return f32_from_bits(np.array(out, dtype=np.uint32)).reshape(a.shape)


def relu_max_reference(x):
    """max.f32(x, +0.0) per the PTX ISA: NaN -> +0.0 (the non-NaN operand), -0.0 -> +0.0."""
    x = np.asarray(x, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        return np.where(x > 0, x, np.float32(0.0)).astype(np.float32)


def relu_selp_reference(x):
    """(x < 0) ? +0.0 : x with an ordered compare: NaN and -0.0 pass through unchanged."""
    x = np.asarray(x, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        return np.where(x < 0, np.float32(0.0), x).astype(np.float32)


def row_sum_reference(m):
    """Left-to-right float32 sum of each row, starting from +0.0, as row_sum.ptx does."""
    m = np.asarray(m, dtype=np.float32)
    acc = np.zeros(m.shape[0], dtype=np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        for j in range(m.shape[1]):
            acc = (acc + m[:, j]).astype(np.float32)
    return acc


def tree_sum_reference(parts):
    """parts: (groups, B) float32 with B a power of two; the shared-memory tree of
    block_sum.ptx and layernorm_rows.ptx applied to each row."""
    v = np.array(parts, dtype=np.float32, copy=True)
    s = v.shape[1] // 2
    with np.errstate(invalid="ignore", over="ignore"):
        while s >= 1:
            v[:, :s] = (v[:, :s] + v[:, s:2 * s]).astype(np.float32)
            s //= 2
    return v[:, 0].copy()


def block_sum_reference(x, block):
    x = np.asarray(x, dtype=np.float32)
    groups = max(1, -(-x.size // block))
    padded = np.zeros(groups * block, dtype=np.float32)  # +0.0 for i >= n, as the kernel
    padded[:x.size] = x
    return tree_sum_reference(padded.reshape(groups, block))


def _strided_partials(x, block, term):
    """Per-thread partial sums of layernorm_rows.ptx: thread t adds term(x[:, j]) for
    j = t, t+B, ... in increasing j, starting from +0.0."""
    rows, cols = x.shape
    acc = np.zeros((rows, block), dtype=np.float32)
    for t in range(min(block, cols)):
        for j in range(t, cols, block):
            acc[:, t] = term(acc[:, t], x[:, j])
    return acc


def layernorm_reference(x, w, b, eps, block):
    """The exact float32 computation of layernorm_rows.ptx, step by step."""
    x = np.asarray(x, dtype=np.float32)
    rows, cols = x.shape
    if rows == 0:
        return np.zeros((0, cols), dtype=np.float32)
    ncols = np.float32(cols)
    with np.errstate(all="ignore"):
        total = tree_sum_reference(_strided_partials(x, block, lambda acc, v: (acc + v).astype(np.float32)))
        mean = (total / ncols).astype(np.float32)
        sq = _strided_partials(x, block, lambda acc, v, m=mean: exact_fma(v - m, v - m, acc))
        var = (tree_sum_reference(sq) / ncols).astype(np.float32)
        s = np.sqrt((var + np.float32(eps)).astype(np.float32)).astype(np.float32)
        rstd = (np.float32(1.0) / s).astype(np.float32)
        xhat = ((x - mean[:, None]).astype(np.float32) * rstd[:, None]).astype(np.float32)
        return exact_fma(xhat, np.broadcast_to(w, x.shape), np.broadcast_to(b, x.shape))


def layernorm_float64(x, w, b, eps):
    """torch.nn.functional.layer_norm semantics in float64: biased variance, eps inside sqrt."""
    x64 = np.asarray(x, dtype=np.float64)
    if x64.shape[0] == 0:
        return x64.copy()
    with np.errstate(all="ignore"):
        mu = x64.mean(axis=1, keepdims=True)
        var = ((x64 - mu) ** 2).mean(axis=1, keepdims=True)
        return (x64 - mu) / np.sqrt(var + float(eps)) * np.asarray(w, np.float64) + np.asarray(b, np.float64)


# Tolerance of layernorm_rows against the float64 definition, on rows whose |mean| is
# at most 1000 times their standard deviation: see docs/LAYERNORM.md.
LAYERNORM_F64_TOL = 1e-4


# ------------------------------------------------------------ the kernels
class KernelSpec:
    name = file = entry = None

    @property
    def ptx(self):
        return KERNEL_DIR / self.file

    def cases(self):
        raise NotImplementedError

    def run(self, backend, case):
        """Run one case; the special-value inputs make NumPy's float warnings expected noise."""
        with np.errstate(all="ignore"):
            return self._run(backend, case)

    def _run(self, backend, case):
        raise NotImplementedError


def _finish(backend, handles, got, want, want64, keep_nan_bits=False, extra_ok=True, detail=""):
    bit_exact, err_exact, err64 = compare(got, want, want64, keep_nan_bits)
    guard_ok = all(backend.guard_intact(h) for h in handles)
    ok = bit_exact and guard_ok and extra_ok
    if not guard_ok:
        detail += " wrote past the end of an output buffer;"
    return Outcome(ok, bit_exact, err_exact, err64, guard_ok, detail.strip())


ELEMENTWISE_SIZES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 31, 33, 255, 257, 1000, 4099)


def _elementwise_cases(name):
    cases = [Case(name, f"n{n}-b{b}", {"n": n, "block": b, "data": "random"})
             for n in ELEMENTWISE_SIZES for b in (32, 256)]
    cases += [Case(name, f"n{n}-b{b}", {"n": n, "block": b, "data": "random"})
              for n, b in ((5, 1), (100, 1), (1000, 96), (777, 1024))]
    cases.append(Case(name, "special-b64", {"n": None, "block": 64, "data": "special"}))
    return cases


class VecAdd(KernelSpec):
    name = entry = "vec_add"
    file = "vec_add.ptx"
    per_thread = 1

    def cases(self):
        return _elementwise_cases(self.name)

    def threads(self, n):
        return n if self.per_thread == 1 else -(-n // self.per_thread)

    def _run(self, backend, case):
        p = case.params
        rng = _rng(case)
        if p["data"] == "special":
            a, b = _pairs()
        else:
            a, b = _random(rng, p["n"]), _random(rng, p["n"])
        n = a.size
        da, db = backend.array(a), backend.array(b)
        dc = backend.array(np.full(n, SENTINEL), writable=True)
        backend.launch(self.ptx, self.entry, grid_1d(self.threads(n), p["block"]), (p["block"],),
                       [da, db, dc, np.uint32(n)])
        got = backend.read(dc)
        with np.errstate(invalid="ignore", over="ignore"):
            want = (a + b).astype(np.float32)
        return _finish(backend, [dc], got, want, a.astype(np.float64) + b)


class VecAddV4(VecAdd):
    name = entry = "vec_add_v4"
    file = "vec_add_v4.ptx"
    per_thread = 4


class Saxpy(KernelSpec):
    name = entry = "saxpy"
    file = "saxpy.ptx"

    def cases(self):
        cases = [Case(self.name, c.label, dict(c.params, a=2.5)) for c in _elementwise_cases(self.name)]
        for a in (0.0, -1.0, float("inf")):
            cases.append(Case(self.name, f"special-a{a}", {"n": None, "block": 64, "data": "special", "a": a}))
        # 1+2^-12 squared is 1 + 2^-11 + 2^-24, exactly halfway between two floats; the
        # tiny addend decides the rounding only if the product is not rounded first.
        cases.append(Case(self.name, "fma-witness", {"n": None, "block": 32, "data": "witness",
                                                     "a": 1.0 + 2.0 ** -12}))
        return cases

    def _run(self, backend, case):
        p = case.params
        rng = _rng(case)
        a = np.float32(p["a"])
        if p["data"] == "special":
            x, y = _pairs()
        elif p["data"] == "witness":
            x = np.array([1 + 2 ** -12, 1 + 2 ** -12, -(1 + 2 ** -12), 1 + 2 ** -12], dtype=np.float32)
            y = np.array([2.0 ** -80, -2.0 ** -80, 2.0 ** -80, 0.0], dtype=np.float32)
        else:
            x, y = _random(rng, p["n"]), _random(rng, p["n"])
        n = x.size
        dx, dy = backend.array(x), backend.array(y, writable=True)
        backend.launch(self.ptx, self.entry, grid_1d(n, p["block"]), (p["block"],), [dx, dy, a, np.uint32(n)])
        got = backend.read(dy)
        want = exact_fma(np.full(n, a, dtype=np.float32), x, y)
        with np.errstate(invalid="ignore", over="ignore"):
            want64 = np.float64(a) * x.astype(np.float64) + y
        return _finish(backend, [dy], got, want, want64)


class Relu(KernelSpec):
    file = "relu.ptx"

    def __init__(self, entry):
        self.name = self.entry = entry
        self.reference = relu_max_reference if entry == "relu_max" else relu_selp_reference

    def cases(self):
        return _elementwise_cases(self.name)

    def _run(self, backend, case):
        p = case.params
        rng = _rng(case)
        if p["data"] == "special":
            x = np.concatenate([special_values(), _random(rng, 45)])
        else:
            x = _random(rng, p["n"])
        n = x.size
        dx = backend.array(x)
        dy = backend.array(np.full(n, SENTINEL), writable=True)
        backend.launch(self.ptx, self.entry, grid_1d(n, p["block"]), (p["block"],), [dx, dy, np.uint32(n)])
        got = backend.read(dy)
        want = self.reference(x)
        # selp moves bits, so even NaN payloads must survive; max.f32 never returns NaN here.
        return _finish(backend, [dy], got, want, np.maximum(x.astype(np.float64), 0.0), keep_nan_bits=True)


class RowSum(KernelSpec):
    name = entry = "row_sum"
    file = "row_sum.ptx"

    def cases(self):
        shapes = ((0, 5), (1, 0), (3, 0), (1, 1), (5, 1), (2, 2), (37, 13), (100, 77), (257, 3), (64, 129))
        cases = [Case(self.name, f"{r}x{c}-b{b}", {"rows": r, "cols": c, "block": b, "data": "random"})
                 for (r, c) in shapes for b in (32, 256)]
        cases += [Case(self.name, f"{r}x{c}-b{b}", {"rows": r, "cols": c, "block": b, "data": "random"})
                  for r, c, b in ((9, 5, 1), (300, 10, 96))]
        cases.append(Case(self.name, "integers-200x31-b64", {"rows": 200, "cols": 31, "block": 64, "data": "integers"}))
        cases.append(Case(self.name, "special-b32", {"rows": None, "cols": None, "block": 32, "data": "special"}))
        return cases

    def _run(self, backend, case):
        p = case.params
        rng = _rng(case)
        if p["data"] == "special":
            m = special_values().reshape(4, 5)  # rows with NaN, +-inf, signed zeros, extremes
        elif p["data"] == "integers":
            m = rng.integers(-8, 9, size=(p["rows"], p["cols"])).astype(np.float32)
        else:
            m = _random(rng, p["rows"] * p["cols"]).reshape(p["rows"], p["cols"])
        rows, cols = m.shape
        dm = backend.array(m)
        dout = backend.array(np.full(rows, SENTINEL), writable=True)
        backend.launch(self.ptx, self.entry, grid_1d(rows, p["block"]), (p["block"],),
                       [dm, dout, np.uint32(rows), np.uint32(cols)])
        got = backend.read(dout)
        with np.errstate(invalid="ignore", over="ignore"):
            want64 = m.astype(np.float64).sum(axis=1)
        return _finish(backend, [dout], got, row_sum_reference(m), want64)


class BlockSum(KernelSpec):
    name = entry = "block_sum"
    file = "block_sum.ptx"

    def cases(self):
        combos = [(n, b) for n in (0, 1, 2, 31, 33, 257, 1000) for b in (32, 256)]
        combos += [(5, 1), (9, 2), (64, 64), (3000, 1024), (4096, 128)]
        cases = [Case(self.name, f"n{n}-b{b}", {"n": n, "block": b, "data": "random"}) for n, b in combos]
        cases.append(Case(self.name, "special-b8", {"n": None, "block": 8, "data": "special"}))
        return cases

    def _run(self, backend, case):
        p = case.params
        block = p["block"]
        _check_power_of_two(block)
        rng = _rng(case)
        x = special_values() if p["data"] == "special" else _random(rng, p["n"])
        n = x.size
        grid = grid_1d(n, block)
        dx = backend.array(x)
        dpart = backend.array(np.full(grid[0], SENTINEL), writable=True)
        backend.launch(self.ptx, self.entry, grid, (block,), [dx, dpart, np.uint32(n)])
        got = backend.read(dpart)
        padded = np.zeros(grid[0] * block)
        padded[:n] = x
        with np.errstate(invalid="ignore"):
            want64 = padded.reshape(grid[0], block).sum(axis=1)
        return _finish(backend, [dpart], got, block_sum_reference(x, block), want64)


class LayerNorm(KernelSpec):
    name = entry = "layernorm_rows"
    file = "layernorm_rows.ptx"

    def cases(self):
        combos = [((0, 8), 32), ((1, 1), 1), ((1, 1), 32), ((1, 5), 32), ((3, 31), 32), ((3, 31), 1),
                  ((4, 128), 128), ((4, 128), 32), ((5, 300), 64), ((2, 1000), 256), ((2, 77), 1024)]
        cases = [Case(self.name, f"{r}x{c}-b{b}", {"rows": r, "cols": c, "block": b, "data": "random", "eps": 1e-5})
                 for (r, c), b in combos]
        for label, rows, cols, block, data, eps in [
                ("offset1000-4x128-b64", 4, 128, 64, "offset", 1e-5),
                ("constant-rows-3x16-b16", 3, 16, 16, "constant", 1e-5),
                ("eps0.1-3x40-b32", 3, 40, 32, "random", 0.1),
                ("special-4x20-b8", None, None, 8, "special", 1e-5)]:
            cases.append(Case(self.name, label, {"rows": rows, "cols": cols, "block": block, "data": data, "eps": eps}))
        return cases

    def _run(self, backend, case):
        p = case.params
        block = p["block"]
        _check_power_of_two(block)
        rng = _rng(case)
        if p["data"] == "special":
            x = np.concatenate([special_values(), _random(rng, 60)]).reshape(4, 20)
        else:
            rows, cols = p["rows"], p["cols"]
            x = _random(rng, rows * cols).reshape(rows, cols)
            if p["data"] == "offset":
                x = (np.float32(1000.0) + x).astype(np.float32)
            elif p["data"] == "constant":
                x = np.repeat(_random(rng, rows)[:, None], cols, axis=1)
        rows, cols = x.shape
        w = (1.0 + 0.1 * rng.standard_normal(cols)).astype(np.float32)
        b = (0.1 * rng.standard_normal(cols)).astype(np.float32)
        eps = np.float32(p["eps"])
        dx, dw, db = backend.array(x), backend.array(w), backend.array(b)
        dy = backend.array(np.full((rows, cols), SENTINEL), writable=True)
        backend.launch(self.ptx, self.entry, (max(1, rows),), (block,),
                       [dx, dy, dw, db, np.uint32(rows), np.uint32(cols), eps])
        got = backend.read(dy)
        want = layernorm_reference(x, w, b, eps, block)
        want64 = layernorm_float64(x, w, b, eps)
        _, _, err64 = compare(got, want, want64)
        tol_ok = p["data"] == "special" or err64 <= LAYERNORM_F64_TOL
        detail = "" if tol_ok else f"float64 error {err64:.3g} above {LAYERNORM_F64_TOL:g};"
        return _finish(backend, [dy], got, want, want64, extra_ok=tol_ok, detail=detail)


SPECS = [VecAdd(), VecAddV4(), Saxpy(), Relu("relu_max"), Relu("relu_selp"), RowSum(), BlockSum(), LayerNorm()]
SPEC_BY_NAME = {s.name: s for s in SPECS}


def all_cases():
    return [c for s in SPECS for c in s.cases()]
