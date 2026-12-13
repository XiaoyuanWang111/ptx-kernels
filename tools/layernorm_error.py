"""Error of layernorm_rows.ptx against the float64 definition (the table in docs/LAYERNORM.md).

    python tools/layernorm_error.py

The kernel's output is computed with harness.specs.layernorm_reference, the step-by-step
float32 computation of kernels/layernorm_rows.ptx; tests/test_kernels.py shows that the
interpreter's run of the PTX equals it bit for bit, and run_gpu.py checks the GPU against
it. Each row: 64 rows of the given distribution, w = 1 + 0.1 N(0, 1), b = 0.1 N(0, 1),
eps = 1e-5, B = 128 threads.
"""

import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.specs import LAYERNORM_F64_TOL, layernorm_float64, layernorm_reference  # noqa: E402

ROWS, BLOCK, EPS = 64, 128, np.float32(1e-5)
DISTRIBUTIONS = {
    "N(0, 1)": lambda rng, shape: rng.standard_normal(shape),
    "U(0, 1)": lambda rng, shape: rng.random(shape),
    "1000 + N(0, 1)": lambda rng, shape: 1000.0 + rng.standard_normal(shape),
    "N(0, 1e-3)": lambda rng, shape: 1e-3 * rng.standard_normal(shape),
}
COLS = [32, 128, 1024, 4096]


def numpy_two_pass(x, w, b, eps):
    """A plain float32 two-pass LayerNorm in NumPy (pairwise summation), for scale."""
    mu = x.mean(axis=1, dtype=np.float32, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, dtype=np.float32, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps) * w + b).astype(np.float32)


def measure():
    rows = []
    for name, draw in DISTRIBUTIONS.items():
        for cols in COLS:
            rng = np.random.default_rng(zlib.crc32(f"{name}/{cols}".encode()))
            x = draw(rng, (ROWS, cols)).astype(np.float32)
            w = (1.0 + 0.1 * rng.standard_normal(cols)).astype(np.float32)
            b = (0.1 * rng.standard_normal(cols)).astype(np.float32)
            y64 = layernorm_float64(x, w, b, EPS)
            err = lambda y: float(np.max(np.abs(y.astype(np.float64) - y64)))  # noqa: E731
            rows.append((name, cols, err(layernorm_reference(x, w, b, EPS, BLOCK)),
                         err(numpy_two_pass(x, w, b, EPS)), err(y64.astype(np.float32)),
                         float(np.max(np.abs(y64)))))
    return rows


def render(rows=None):
    rows = measure() if rows is None else rows
    lines = ["| x per row | cols | layernorm_rows.ptx, B = 128 | NumPy float32 two-pass | float64 result rounded "
             "to float32 | max abs y |", "|---|---|---|---|---|---|"]
    for name, cols, e_ptx, e_np, e_best, ymax in rows:
        lines.append(f"| {name} | {cols} | {e_ptx:.2e} | {e_np:.2e} | {e_best:.2e} | {ymax:.2f} |")
    worst = max(r[2] for r in rows)
    lines += ["", f"Largest error of layernorm_rows.ptx above: {worst:.2e} (the tests' bound is "
              f"{LAYERNORM_F64_TOL:g})."]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.write(render() + "\n")
