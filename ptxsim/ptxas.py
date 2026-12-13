"""Locate NVIDIA's ptxas and assemble PTX with it (used by the tests and the GPU loader).

ptxas is optional: it comes with the CUDA Toolkit, or with the pip wheel
nvidia-cuda-nvcc-cu12 (bin/ptxas inside site-packages/nvidia/cuda_nvcc) or
nvidia-cuda-nvcc for CUDA 13 (site-packages/nvidia/cu13/bin). Set PTXAS to a
full path to choose one explicitly.
"""

import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

_EXE = "ptxas.exe" if sys.platform.startswith("win") else "ptxas"


def find_ptxas():
    """Path of a ptxas executable, or None."""
    env = os.environ.get("PTXAS")
    candidates = [Path(env)] if env else []
    on_path = shutil.which("ptxas")
    if on_path:
        candidates.append(Path(on_path))
    for var in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]) / "bin" / _EXE)
    candidates.append(Path("/usr/local/cuda/bin") / _EXE)
    site = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    if site.is_dir():
        candidates += sorted(site.glob(f"*/bin/{_EXE}")) + sorted(site.glob(f"*/bin/*/{_EXE}"))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def version(ptxas):
    out = subprocess.run([str(ptxas), "--version"], capture_output=True, text=True).stdout
    return out.strip().splitlines()[-2] if out.strip() else "unknown"


def assemble(ptxas, path, arch):
    """Run `ptxas -arch=<arch> <path> -o <tmp>`; return (exit code, combined output)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.cubin"
        r = subprocess.run([str(ptxas), f"-arch={arch}", str(path), "-o", str(out)],
                           capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def assemble_text(ptxas, text, arch):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "snippet.ptx"
        src.write_text(text, encoding="utf-8")
        return assemble(ptxas, src, arch)
