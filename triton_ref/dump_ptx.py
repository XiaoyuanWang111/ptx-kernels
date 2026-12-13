#!/usr/bin/env python3
"""Compile triton_ref/kernels.py to PTX on the CPU and save it under triton_ref/ptx/.

Triton lowers to PTX through LLVM on the host; no GPU, CUDA driver or torch is needed.
This uses the compile entry point of Triton 3.9 (triton.compile with an ASTSource and
an explicit GPUTarget); other Triton versions may name things differently.

    python triton_ref/dump_ptx.py            # all kernels, sm_75 and sm_90

Specialisation used for every dump (stated again in each file's header):
- pointer arguments are 16-byte aligned (tt.divisibility = 16), which Triton infers
  at launch for tensors whose address is a multiple of 16;
- integer arguments are not specialised, except in the *.n16.* variant, where n is
  declared a multiple of 16 (what Triton infers when n % 16 == 0 at launch);
- num_warps = 4 (Triton's default), line info disabled (no .loc/.file directives),
  enable_fp_fusion = True (Triton 3.9's default), except in the *.nofusion.* variant.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "1")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernels  # noqa: E402

OUT = HERE / "ptx"
ARCHS = (75, 90)
# (kernel, arch, variant suffix, integer args declared divisible by 16, fp fusion)
VARIANTS = [(name, arch, "", (), True) for name in kernels.SIGNATURES for arch in ARCHS]
VARIANTS += [("vec_add", 75, ".n16", ("n",), True), ("saxpy", 75, ".nofusion", (), False)]


def compile_one(name, arch, div_ints, fusion):
    fn, sig, constexprs = kernels.SIGNATURES[name]
    signature = dict(sig)
    signature.update({k: "constexpr" for k in constexprs})
    names = list(signature)
    attrs = {(names.index(k),): [["tt.divisibility", 16]]
             for k, t in sig.items() if t.startswith("*") or k in div_ints}
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    target = GPUTarget("cuda", arch, 32)
    compiled = triton.compile(src, target=target, options={"num_warps": 4, "enable_fp_fusion": fusion})
    return compiled.asm["ptx"]


def header(name, arch, div_ints, fusion):
    _, _, constexprs = kernels.SIGNATURES[name]
    cx = ", ".join(f"{k}={v}" for k, v in constexprs.items())
    ints = ("integer arguments declared multiples of 16: " + ", ".join(div_ints)) if div_ints \
        else "integer arguments not specialised"
    return (
        f"// Triton {triton.__version__} PTX for triton_ref/kernels.py:{name}, written by triton_ref/dump_ptx.py.\n"
        f"// Target GPUTarget(\"cuda\", {arch}, 32); num_warps=4; {cx}; enable_fp_fusion={fusion};\n"
        f"// pointer arguments 16-byte aligned (tt.divisibility=16); {ints}; line info disabled.\n"
        f"// Everything below this header is Triton's output, unchanged.\n"
    )


def main():
    OUT.mkdir(exist_ok=True)
    for name, arch, suffix, div_ints, fusion in VARIANTS:
        ptx = compile_one(name, arch, div_ints, fusion)
        path = OUT / f"{name}{suffix}.sm{arch}.ptx"
        path.write_text(header(name, arch, div_ints, fusion) + ptx, encoding="utf-8")
        print(f"wrote {path.relative_to(HERE.parent)} ({len(ptx)} bytes of PTX)")


if __name__ == "__main__":
    main()
