"""run_gpu.py and gpu/loader.py, run end to end on stand-ins for CuPy and torch.

No GPU is involved: tests/fakes.py runs the PTX in ptxsim. This checks the Python of
the GPU path (argument types, guard cells, the report) so that a GPU run does not stop
on a Python error. It says nothing about CUDA, the driver or timing.
"""

import functools
import re
import sys
import types

import numpy as np
import pytest

import run_gpu
from gpu import loader
from harness.specs import KERNEL_DIR, all_cases

import fakes  # tests/fakes.py (pytest puts tests/ on sys.path)

KERNELS = ["vec_add", "vec_add_v4", "saxpy", "relu_max", "relu_selp", "row_sum", "block_sum", "layernorm_rows"]


@pytest.fixture
def stand_in(monkeypatch):
    cp = fakes.make_cupy()
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(loader, "cp", cp)
    monkeypatch.setattr(run_gpu, "N_ELEMENTWISE", 4096)
    monkeypatch.setattr(run_gpu, "ROWS_SUM", 512)
    monkeypatch.setattr(run_gpu, "COLS_SUM", 8)
    monkeypatch.setattr(run_gpu, "ROWS_LN", 8)
    monkeypatch.setattr(run_gpu, "COLS_LN", 128)
    monkeypatch.setattr(run_gpu, "time_cupy", functools.partial(loader.time_cupy, warmup=1, trials=2))
    monkeypatch.setattr(run_gpu, "time_torch", functools.partial(loader.time_torch, warmup=1, trials=2))
    monkeypatch.setattr(run_gpu, "nvidia_smi_driver", lambda: None)
    return monkeypatch


def _timing_rows(text):
    return {m.group(1): m.group(0) for m in re.finditer(r"^\| (\w+) \| (?:n = |\d+ x ).*$", text, re.M)}


def test_run_gpu_without_torch(stand_in, tmp_path):
    stand_in.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    out = tmp_path / "RESULTS.md"
    assert run_gpu.main(["--repeats", "2", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert f"**{len(all_cases())} of {len(all_cases())} cases passed.**" in text
    for key in ("GPU", "Compute capability", "NVIDIA driver", "CUDA version supported by the driver", "OS",
                "Python", "NumPy", "CuPy", "torch", "Triton"):
        assert f"| {key} | " in text
    assert "| Compute capability | sm_120 |" in text
    rows = _timing_rows(text)
    assert sorted(rows) == sorted(KERNELS)
    assert "CuPy expression (several kernels)" in rows["layernorm_rows"]
    assert "Triton column: skipped: the Triton column needs torch with CUDA." in text
    assert "not measured" not in text


def test_run_gpu_with_torch_and_triton_column(stand_in, tmp_path):
    for name, module in fakes.make_torch().items():
        stand_in.setitem(sys.modules, name, module)
    triton = types.SimpleNamespace(launch=fakes.triton_launch)
    stand_in.setattr(run_gpu, "optional_triton", lambda torch: (triton, None))
    out = tmp_path / "RESULTS.md"
    assert run_gpu.main(["--repeats", "2", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    rows = _timing_rows(text)
    assert "torch.nn.functional.layer_norm" in rows["layernorm_rows"]
    for name in KERNELS:
        triton_us = rows[name].split(" | ")[6]
        assert (triton_us == "-") == (name == "vec_add_v4"), rows[name]  # no Triton vec_add_v4
    assert "max |PTX - torch.layer_norm|" in text


def test_triton_column_is_skipped_on_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    tk, note = run_gpu.optional_triton(torch=object())
    assert tk is None and "Windows" in note and "WSL2" in note


def test_guard_cells_catch_a_write_past_the_end(stand_in, tmp_path):
    # vec_add without its bounds check: threads i >= n write c[i], into the guard cells.
    src = (KERNEL_DIR / "vec_add.ptx").read_text(encoding="utf-8")
    mutated = re.sub(r"@%p1 bra +DONE;", "// bounds check removed", src, count=1)
    assert mutated != src
    path = tmp_path / "vec_add.ptx"
    path.write_text(mutated, encoding="utf-8")
    be = loader.GpuBackend()
    # inputs padded like outputs, so the stand-in can read past their end without faulting
    a = be.array(np.ones(100, np.float32), writable=True)
    b = be.array(np.ones(100, np.float32), writable=True)
    c = be.array(np.zeros(100, np.float32), writable=True)
    be.launch(path, "vec_add", (1,), (128,), (a, b, c, np.uint32(100)))
    assert np.all(be.read(c) == 2.0)
    assert not be.guard_intact(c)


def test_python_int_argument_is_rejected(stand_in):
    be = loader.GpuBackend()
    x = be.array(np.ones(4, np.float32))
    y = be.array(np.zeros(4, np.float32), writable=True)
    with pytest.raises(TypeError, match="wrong size"):
        be.launch(KERNEL_DIR / "relu.ptx", "relu_max", (1,), (4,), (x, y, 4))


def test_missing_entry_is_explained(stand_in):
    be = loader.GpuBackend()
    with pytest.raises(RuntimeError, match="has no '.visible .entry nope'"):
        be.kernel(KERNEL_DIR / "vec_add.ptx", "nope")
