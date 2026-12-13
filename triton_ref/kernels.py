"""Triton versions of the kernels in ../kernels, written as Triton code usually is.

Used by dump_ptx.py (Triton's PTX for comparison, no GPU needed) and by run_gpu.py
(timing on a GPU, which needs torch). There is no separate Triton vec_add_v4: in
Triton the vector width is chosen by the compiler, not written in the source.
"""

import triton
import triton.language as tl


@triton.jit
def vec_add(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)


@triton.jit
def saxpy(x_ptr, y_ptr, a, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, a * x + y, mask=mask)


@triton.jit
def relu_max(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def relu_where(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, tl.where(x < 0.0, 0.0, x), mask=mask)


@triton.jit
def row_sum(m_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    # Each of the BLOCK lanes of a program owns one row and loops over its columns,
    # the same mapping as row_sum.ptx (one thread per row).
    pid = tl.program_id(0)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    mask = r < rows
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in range(0, cols):
        acc += tl.load(m_ptr + r * cols + j, mask=mask, other=0.0)
    tl.store(out_ptr + r, acc, mask=mask)


@triton.jit
def block_sum(x_ptr, partial_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(partial_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def layernorm_rows(x_ptr, y_ptr, w_ptr, b_ptr, rows, cols, eps, BLOCK: tl.constexpr):
    # One program per row, the whole row in registers (BLOCK >= cols), as in Triton's
    # layer-norm tutorial.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / cols
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / cols
    rstd = 1 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(y_ptr + row * cols + offs, d * rstd * w + b, mask=mask)


# Compile-time description of each kernel for dump_ptx.py: the argument types and the
# constexpr values used for the dump.
SIGNATURES = {
    "vec_add": (vec_add, {"a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32", "n": "i32"}, {"BLOCK": 1024}),
    "saxpy": (saxpy, {"x_ptr": "*fp32", "y_ptr": "*fp32", "a": "fp32", "n": "i32"}, {"BLOCK": 1024}),
    "relu_max": (relu_max, {"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32"}, {"BLOCK": 1024}),
    "relu_where": (relu_where, {"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32"}, {"BLOCK": 1024}),
    "row_sum": (row_sum, {"m_ptr": "*fp32", "out_ptr": "*fp32", "rows": "i32", "cols": "i32"}, {"BLOCK": 128}),
    "block_sum": (block_sum, {"x_ptr": "*fp32", "partial_ptr": "*fp32", "n": "i32"}, {"BLOCK": 256}),
    "layernorm_rows": (layernorm_rows, {"x_ptr": "*fp32", "y_ptr": "*fp32", "w_ptr": "*fp32", "b_ptr": "*fp32",
                                        "rows": "i32", "cols": "i32", "eps": "fp32"}, {"BLOCK": 128}),
}


# Launchers for run_gpu.py: torch CUDA tensors in, results written in place.
def launch(name, *args):
    if name == "vec_add":
        a, b, c = args
        vec_add[(triton.cdiv(a.numel(), 1024),)](a, b, c, a.numel(), BLOCK=1024)
    elif name == "saxpy":
        x, y, a = args
        saxpy[(triton.cdiv(x.numel(), 1024),)](x, y, a, x.numel(), BLOCK=1024)
    elif name in ("relu_max", "relu_where"):
        x, y = args
        kernel = relu_max if name == "relu_max" else relu_where
        kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024)
    elif name == "row_sum":
        m, out = args
        rows, cols = m.shape
        row_sum[(triton.cdiv(rows, 128),)](m, out, rows, cols, BLOCK=128)
    elif name == "block_sum":
        x, partial = args
        block_sum[(triton.cdiv(x.numel(), 256),)](x, partial, x.numel(), BLOCK=256)
    elif name == "layernorm_rows":
        x, y, w, b, eps = args
        rows, cols = x.shape
        layernorm_rows[(rows,)](x, y, w, b, rows, cols, eps, BLOCK=triton.next_power_of_2(cols))
    else:
        raise KeyError(name)
