"""Do the 32 lanes of a warp agree on the variance in Triton's LayerNorm PTX?

    python tools/triton_var_lanes.py

triton_ref/ptx/layernorm_rows.sm75.ptx, lines 84-96, for one warp (d = x - mean per lane):
  84  mul.f32             %r38, %r37, %r37        q = d * d, rounded
  86  shfl.sync.bfly.b32  %r39, %r38, 16, 31, -1  q of lane ^ 16
  87  fma.rn.f32          %r40, %r37, %r37, %r39  d * d + q(lane ^ 16), rounded once
  88-95                                           add.f32 with lane ^ 8, ^ 4, ^ 2, ^ 1
  96  st.shared.b32       [%r25], %r48            every lane stores to one word per warp
Line 87 combines this lane's exact square with the partner's rounded square, so lanes i
and i ^ 16 can hold different values. This script replays lines 84-95 with exact float32
arithmetic (ptxsim.fp: round to nearest even, checked in tests/test_fp.py) and counts the
warps whose 32 lanes do not all end with the same bits. As a control it replays the same
reduction without the contraction (mul.f32, then add.f32 with the partner), which is
symmetric, so its lanes always agree.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ptxsim import fp  # noqa: E402

WARPS, SEED = 10000, 2026


def reduce_warp(d, contracted):
    q = [fp.mul(v, v) for v in d]                                      # line 84
    if contracted:
        lane = [fp.fma(d[i], d[i], q[i ^ 16]) for i in range(32)]     # lines 86-87
    else:
        lane = [fp.add(q[i], q[i ^ 16]) for i in range(32)]
    for k in (8, 4, 2, 1):                                             # lines 88-95
        lane = [fp.add(lane[i], lane[i ^ k]) for i in range(32)]
    return lane


def measure():
    rng = np.random.default_rng(SEED)
    d_all = rng.standard_normal((WARPS, 32)).astype(np.float32).view(np.uint32)
    result = {}
    for contracted in (True, False):
        split, most, spread = 0, 1, 0.0
        for row in d_all:
            lane = reduce_warp([int(v) for v in row], contracted)
            distinct = set(lane)
            if len(distinct) > 1:
                split += 1
                most = max(most, len(distinct))
                vals = [fp.to_float(v) for v in distinct]
                spread = max(spread, (max(vals) - min(vals)) / min(vals))
        result[contracted] = (split, most, spread)
    return result


def render(result=None):
    result = measure() if result is None else result
    lines = [f"{WARPS} warps, d = x - mean drawn from N(0, 1) in float32 (seed {SEED}):", "",
             "| reduction | warps whose lanes disagree | most distinct values in one warp | "
             "largest (max - min) / min |", "|---|---|---|---|"]
    for contracted, label in ((True, "as in the PTX (fma.rn.f32 at line 87)"),
                              (False, "control: mul.f32 then add.f32")):
        split, most, spread = result[contracted]
        lines.append(f"| {label} | {split} | {most} | {spread:.2e} |")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.write(render() + "\n")
