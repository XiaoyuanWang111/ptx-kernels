#!/usr/bin/env python3
"""Run every kernel on an NVIDIA GPU: the test cases, timings, and RESULTS.md.

    python run_gpu.py              # from the repository folder, on Linux or Windows
    python run_gpu.py --no-timing  # correctness only

Required: an NVIDIA driver, numpy and CuPy (see README.md, "Running on a GPU").
Optional: torch with CUDA (LayerNorm baseline); triton and torch on Linux or WSL2
(Triton column). Every optional part is skipped with a note when it is missing.
"""

import argparse
import datetime
import platform
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gpu.loader import TRIALS, WARMUP, GpuBackend, gpu_status, time_cupy, time_torch  # noqa: E402
from harness.specs import KERNEL_DIR, SPECS, layernorm_float64  # noqa: E402

N_ELEMENTWISE = 1 << 24  # 16,777,216 floats, 64 MiB per array
ROWS_SUM, COLS_SUM = 1 << 16, 256
ROWS_LN, COLS_LN = 1 << 16, 128
BLOCK = 256


def _decode(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def nvidia_smi_driver():
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out.splitlines()[0] if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def optional_torch():
    try:
        import torch
    except ImportError:
        return None, "torch is not installed"
    if not torch.cuda.is_available():
        return None, "torch is installed without a usable CUDA device"
    return torch, None


def optional_triton(torch):
    if sys.platform.startswith("win"):
        return None, "skipped on Windows: Triton publishes no native Windows wheels (run under WSL2 or Linux)"
    if torch is None:
        return None, "skipped: the Triton column needs torch with CUDA"
    try:
        import triton  # noqa: F401
        from triton_ref import kernels as tk
    except ImportError as e:
        return None, f"skipped: Triton is not importable ({e})"
    return tk, None


def environment(torch, triton_note):
    import cupy as cp

    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    drv = cp.cuda.runtime.driverGetVersion()
    rt = cp.cuda.runtime.runtimeGetVersion()
    info = {
        "GPU": _decode(props["name"]),
        "Compute capability": f"sm_{dev.compute_capability}",
        "NVIDIA driver": nvidia_smi_driver() or "not reported (nvidia-smi not found)",
        "CUDA version supported by the driver": f"{drv // 1000}.{(drv % 1000) // 10}",
        "CUDA runtime used by CuPy": f"{rt // 1000}.{(rt % 1000) // 10}",
        "OS": platform.platform(),
        "Python": platform.python_version(),
        "NumPy": np.__version__,
        "CuPy": cp.__version__,
        "torch": f"{torch.__version__} (CUDA {torch.version.cuda})" if torch is not None else "not available",
    }
    try:
        import triton

        info["Triton"] = triton.__version__
    except ImportError:
        info["Triton"] = "not installed"
    if triton_note:
        info["Triton"] += f" ({triton_note})"
    return info


# ------------------------------------------------------------------ correctness
def run_correctness(backend):
    rows, fatal = [], None
    for spec in SPECS:
        cases = spec.cases()
        row = {"kernel": spec.name, "cases": len(cases), "passed": 0, "bit_exact": 0, "err64": 0.0, "failures": []}
        for case in cases:
            try:
                o = spec.run(backend, case)
            except Exception as e:  # a fault on the device, or a load error
                row["failures"].append(f"{case.label}: {type(e).__name__}: {e}")
                if "ILLEGAL" in str(e).upper() or "LAUNCH_FAILED" in str(e).upper():
                    fatal = f"{spec.name} {case.label}: {e} (the CUDA context is unusable after this fault)"
                    break
                continue
            row["passed"] += o.ok
            row["bit_exact"] += o.bit_exact
            row["err64"] = max(row["err64"], o.max_err_f64)
            if not o.ok:
                row["failures"].append(f"{case.label}: {o.detail or 'differs from the exact reference'} "
                                       f"(max |error| vs exact reference {o.max_err_exact:.3g})")
        rows.append(row)
        print(f"{spec.name:16s} {row['passed']}/{row['cases']} passed, {row['bit_exact']} bit-exact")
        if fatal:
            break
    return rows, fatal


# ----------------------------------------------------------------------- timing
def _try(label, fn, timer, repeats, notes):
    try:
        return timer(fn, repeats=repeats)[0]
    except Exception as e:
        notes.append(f"{label}: not measured ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''})")
        return None


def run_timing(backend, torch, tk, repeats, notes):
    import cupy as cp

    rng = np.random.default_rng(0)
    n = N_ELEMENTWISE
    a_h = rng.standard_normal(n).astype(np.float32)
    b_h = rng.standard_normal(n).astype(np.float32)
    m_h = rng.standard_normal((ROWS_SUM, COLS_SUM)).astype(np.float32)
    x_h = rng.standard_normal((ROWS_LN, COLS_LN)).astype(np.float32)
    w_h = (1 + 0.1 * rng.standard_normal(COLS_LN)).astype(np.float32)
    bias_h = (0.1 * rng.standard_normal(COLS_LN)).astype(np.float32)
    eps = np.float32(1e-5)

    a, b, y = cp.asarray(a_h), cp.asarray(b_h), cp.asarray(b_h)
    c = cp.empty_like(a)
    m, out = cp.asarray(m_h), cp.empty(ROWS_SUM, dtype=cp.float32)
    partial = cp.empty(n // BLOCK, dtype=cp.float32)
    x, w, bias = cp.asarray(x_h), cp.asarray(w_h), cp.asarray(bias_h)
    yln = cp.empty((ROWS_LN, COLS_LN), dtype=cp.float32)

    def ptx(file, entry, grid, block, args):
        kern = backend.kernel(KERNEL_DIR / file, entry)  # resolved once, outside the timed loop
        return lambda: kern(grid, block, args)

    g1 = (-(-n // BLOCK),)
    g4 = (-(-(n // 4) // BLOCK),)
    ln_args = (x, yln, w, bias, np.uint32(ROWS_LN), np.uint32(COLS_LN), eps)
    ptx_fns = {
        "vec_add": ptx("vec_add.ptx", "vec_add", g1, (BLOCK,), (a, b, c, np.uint32(n))),
        "vec_add_v4": ptx("vec_add_v4.ptx", "vec_add_v4", g4, (BLOCK,), (a, b, c, np.uint32(n))),
        "saxpy": ptx("saxpy.ptx", "saxpy", g1, (BLOCK,), (a, y, np.float32(2.5), np.uint32(n))),
        "relu_max": ptx("relu.ptx", "relu_max", g1, (BLOCK,), (a, c, np.uint32(n))),
        "relu_selp": ptx("relu.ptx", "relu_selp", g1, (BLOCK,), (a, c, np.uint32(n))),
        "row_sum": ptx("row_sum.ptx", "row_sum", (-(-ROWS_SUM // BLOCK),), (BLOCK,),
                       (m, out, np.uint32(ROWS_SUM), np.uint32(COLS_SUM))),
        "block_sum": ptx("block_sum.ptx", "block_sum", g1, (BLOCK,), (a, partial, np.uint32(n))),
        "layernorm_rows": ptx("layernorm_rows.ptx", "layernorm_rows", (ROWS_LN,), (128,), ln_args),
    }

    # Baselines: (name, function, timer). CuPy's own kernels are compiled with NVRTC.
    try:
        saxpy_ref = cp.ElementwiseKernel("float32 a, float32 x, float32 y", "float32 z",
                                         "z = fmaf(a, x, y)", "saxpy_ref")
        saxpy_base = lambda: saxpy_ref(np.float32(2.5), a, b, c)  # noqa: E731
    except Exception as e:
        saxpy_base = None
        notes.append(f"saxpy baseline unavailable: {type(e).__name__}: {e}")
    relu_base = ("cupy.maximum", lambda: cp.maximum(a, np.float32(0), out=c), time_cupy)
    if torch is not None:
        import torch.nn.functional as F

        tx, tw, tb = (torch.from_numpy(v).cuda() for v in (x_h, w_h, bias_h))
        ln_base = ("torch.nn.functional.layer_norm", lambda: F.layer_norm(tx, (COLS_LN,), tw, tb, 1e-5), time_torch)
    else:
        def ln_expr():
            mu = x.mean(axis=1, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
            return (x - mu) / cp.sqrt(var + eps) * w + bias
        ln_base = ("CuPy expression (several kernels)", ln_expr, time_cupy)
    baselines = {
        "vec_add": ("cupy.add", lambda: cp.add(a, b, out=c), time_cupy),
        "vec_add_v4": ("cupy.add", lambda: cp.add(a, b, out=c), time_cupy),
        "saxpy": ("cupy.ElementwiseKernel fmaf, out of place", saxpy_base, time_cupy),
        "relu_max": relu_base,
        "relu_selp": relu_base,
        "row_sum": ("cupy.sum(axis=1)", lambda: cp.sum(m, axis=1, out=out), time_cupy),
        "block_sum": ("cupy reshape(-1, 256).sum(axis=1)",
                      lambda: a.reshape(-1, BLOCK).sum(axis=1, out=partial), time_cupy),
        "layernorm_rows": ln_base,
    }

    # Triton: (launch function, reference in float64 or None).
    triton_fns = {}
    if tk is not None:
        T = {k: torch.from_numpy(v).cuda() for k, v in (("a", a_h), ("b", b_h), ("m", m_h), ("x", x_h),
                                                         ("w", w_h), ("bias", bias_h))}
        T["c"], T["y"] = torch.empty_like(T["a"]), T["b"].clone()
        T["out"], T["partial"] = torch.empty(ROWS_SUM, device="cuda"), torch.empty(n // 256, device="cuda")
        T["yln"] = torch.empty_like(T["x"])
        a64, b64 = a_h.astype(np.float64), b_h.astype(np.float64)
        triton_fns = {
            "vec_add": (lambda: tk.launch("vec_add", T["a"], T["b"], T["c"]), "c", lambda: a64 + b64),
            "saxpy": (lambda: tk.launch("saxpy", T["a"], T["y"], 2.5), None, None),
            "relu_max": (lambda: tk.launch("relu_max", T["a"], T["c"]), "c", lambda: np.maximum(a64, 0)),
            "relu_selp": (lambda: tk.launch("relu_where", T["a"], T["c"]), "c", lambda: np.maximum(a64, 0)),
            "row_sum": (lambda: tk.launch("row_sum", T["m"], T["out"]), "out",
                        lambda: m_h.astype(np.float64).sum(axis=1)),
            "block_sum": (lambda: tk.launch("block_sum", T["a"], T["partial"]), "partial",
                          lambda: a64.reshape(-1, 256).sum(axis=1)),
            "layernorm_rows": (lambda: tk.launch("layernorm_rows", T["x"], T["yln"], T["w"], T["bias"], 1e-5),
                               "yln", lambda: layernorm_float64(x_h, w_h, bias_h, eps)),
        }

    sizes = {"row_sum": (f"{ROWS_SUM} x {COLS_SUM}", 4 * ROWS_SUM * (COLS_SUM + 1)),
             "block_sum": (f"n = {n}, B = {BLOCK}", 4 * n + 4 * (n // BLOCK)),
             "layernorm_rows": (f"{ROWS_LN} x {COLS_LN}, B = 128", 4 * (2 * ROWS_LN * COLS_LN + 2 * COLS_LN))}
    rows = []
    for name, fn in ptx_fns.items():
        size, nbytes = sizes.get(name, (f"n = {n}", (8 if name.startswith("relu") else 12) * n))
        base_name, base_fn, base_timer = baselines[name]
        row = {"kernel": name, "size": size, "nbytes": nbytes, "base_name": base_name,
               "ptx": _try(f"{name} PTX", fn, time_cupy, repeats, notes),
               "base": _try(f"{name} {base_name}", base_fn, base_timer, repeats, notes) if base_fn else None,
               "triton": None, "triton_err": None}
        if name in triton_fns:
            launch, result, reference = triton_fns[name]
            row["triton"] = _try(f"{name} Triton", launch, time_torch, repeats, notes)
            if result is not None:
                try:
                    launch()
                    got = T[result].cpu().numpy().astype(np.float64)
                    row["triton_err"] = float(np.max(np.abs(got - reference())))
                except Exception as e:
                    notes.append(f"{name} Triton check failed: {type(e).__name__}: {e}")
        rows.append(row)
        print(f"{name:16s} PTX {_fmt(row['ptx'])} us | {base_name} {_fmt(row['base'])} us | "
              f"Triton {_fmt(row['triton'])} us")

    # Accuracy of the PTX LayerNorm at the timing size, against float64 and torch.
    ptx_fns["layernorm_rows"]()
    cp.cuda.Device().synchronize()
    y_ptx = yln.get()
    ref64 = layernorm_float64(x_h, w_h, bias_h, eps)
    extra = {"ln_err64": float(np.max(np.abs(y_ptx.astype(np.float64) - ref64)))}
    if torch is not None:
        y_t = F.layer_norm(tx, (COLS_LN,), tw, tb, 1e-5).cpu().numpy()
        extra["ln_vs_torch"] = float(np.max(np.abs(y_ptx - y_t)))
        extra["torch_err64"] = float(np.max(np.abs(y_t.astype(np.float64) - ref64)))
    return rows, extra


# ---------------------------------------------------------------------- report
def _fmt(v, digits=1):
    return "-" if v is None else f"{v:.{digits}f}"


def write_results(path, env, correctness, fatal, timing, extra, notes, repeats):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    L = ["# GPU results", "", f"Written by `run_gpu.py` on {now}. Regenerate with `python run_gpu.py`; "
         "do not edit by hand.", "", "## Environment", "", "| | |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in env.items()]
    L += ["", "## Correctness", "",
          "The cases of `harness/specs.py`, loaded from `kernels/*.ptx` through `gpu/loader.py`. "
          "A case passes when the output equals the exact reference bit for bit (NaN compared as NaN "
          "except where the kernel only moves bits), no guard cell after an output buffer changed, "
          "and, for `layernorm_rows`, the float64 bound holds.", "",
          "| kernel | cases | passed | bit-exact | max abs error vs float64 (finite outputs) |",
          "|---|---|---|---|---|"]
    for r in correctness:
        L.append(f"| {r['kernel']} | {r['cases']} | {r['passed']} | {r['bit_exact']} | {r['err64']:.3g} |")
    total = sum(r["cases"] for r in correctness)
    passed = sum(r["passed"] for r in correctness)
    L += ["", f"**{passed} of {total} cases passed.**"]
    if fatal:
        L += ["", f"Run stopped early: {fatal}"]
    failures = [f"- {r['kernel']} {f}" for r in correctness for f in r["failures"]]
    if failures:
        L += ["", "Failures:", ""] + failures
    if timing is not None:
        L += ["", "## Timing", "",
              f"Median over {TRIALS} trials of the mean time per launch of {repeats} back-to-back launches, "
              f"measured with two CUDA events on the launching stream after {WARMUP} warm-up launches "
              "(`gpu/loader.py`: `time_cupy` for PTX and CuPy, `time_torch` for torch and Triton). "
              "Nominal GB/s = bytes of inputs plus outputs, each counted once, divided by the PTX time; "
              "it is not a measured DRAM figure.",
              "", "| kernel | size | PTX (us) | nominal GB/s | baseline | baseline (us) | Triton (us) | "
              "Triton max abs error vs float64 |", "|---|---|---|---|---|---|---|---|"]
        for r in timing:
            gbs = r["nbytes"] / (r["ptx"] * 1e3) if r["ptx"] else None
            terr = "-" if r["triton_err"] is None else f"{r['triton_err']:.3g}"
            L.append(f"| {r['kernel']} | {r['size']} | {_fmt(r['ptx'])} | {_fmt(gbs)} | {r['base_name']} | "
                     f"{_fmt(r['base'])} | {_fmt(r['triton'])} | {terr} |")
        if extra:
            L += ["", f"LayerNorm at the timing size: max |PTX - float64 definition| = {extra['ln_err64']:.3g}"]
            if "ln_vs_torch" in extra:
                L[-1] += (f"; max |PTX - torch.layer_norm| = {extra['ln_vs_torch']:.3g}; "
                          f"max |torch.layer_norm - float64 definition| = {extra['torch_err64']:.3g}")
            L[-1] += "."
    if notes:
        L += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-timing", action="store_true", help="run the correctness cases only")
    ap.add_argument("--repeats", type=int, default=100, help="launches per timing trial (default 100)")
    ap.add_argument("--out", default=str(ROOT / "RESULTS.md"), help="report path (default RESULTS.md)")
    args = ap.parse_args(argv)

    ok, why = gpu_status()
    if not ok:
        print(f"No GPU run possible: {why}")
        return 2
    backend = GpuBackend()
    torch, torch_note = optional_torch()
    tk, triton_note = optional_triton(torch)
    notes = []
    if torch_note:
        notes.append(f"torch: {torch_note}; the LayerNorm baseline is a CuPy expression instead.")
    if triton_note:
        notes.append(f"Triton column: {triton_note}.")
    env = environment(torch, triton_note)
    for key, value in env.items():
        print(f"{key}: {value}")

    correctness, fatal = run_correctness(backend)
    timing = extra = None
    if not args.no_timing and not fatal:
        try:
            timing, extra = run_timing(backend, torch, tk, args.repeats, notes)
        except Exception:
            notes.append("Timing stopped by an error:\n\n```\n" + traceback.format_exc() + "```")
    write_results(args.out, env, correctness, fatal, timing, extra, notes, args.repeats)
    passed = sum(r["passed"] for r in correctness)
    total = sum(r["cases"] for r in correctness)
    print(f"{passed}/{total} cases passed; wrote {args.out}")
    return 0 if passed == total and not fatal else 1


if __name__ == "__main__":
    sys.exit(main())
