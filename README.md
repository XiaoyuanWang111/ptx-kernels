# ptx-kernels

[![tests](https://github.com/XiaoyuanWang111/ptx-kernels/actions/workflows/tests.yml/badge.svg)](https://github.com/XiaoyuanWang111/ptx-kernels/actions/workflows/tests.yml)

Seven float32 GPU kernels written directly in [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/), the instruction set that CUDA compilers, Triton among them, emit before `ptxas` turns it into machine code. They go from a vector add to a LayerNorm with two shared-memory reductions.

Three things come with the kernels:

- **`ptxsim`**, a small Python interpreter for exactly the PTX these kernels use. Its float32 arithmetic is bit-exact, and it reports what a GPU run does not: out-of-bounds accesses, uninitialized reads, data races and missed barriers, each with the instruction, the thread and the address.
- **A comparison with Triton.** `triton_ref/` holds the same kernels written in Triton and the PTX that Triton 3.9.0 generates for them. [`docs/COMPARISON.md`](docs/COMPARISON.md) reads the two texts side by side.
- **Tests.** 238 cases with exact references. All of them pass bit for bit in the interpreter and on a GPU ([`RESULTS.md`](RESULTS.md)).

This is the body of saxpy:

`kernels/saxpy.ptx`, lines 27-42:

```ptx
    mov.u32             %r2, %ctaid.x;
    mov.u32             %r3, %ntid.x;
    mov.u32             %r4, %tid.x;
    mad.lo.u32          %r5, %r2, %r3, %r4;         // %r5 = i
    setp.ge.u32         %p1, %r5, %r1;              // %p1 = (i >= n)
    @%p1 bra            DONE;                       // bounds check

    cvta.to.global.u64  %rd3, %rd1;
    cvta.to.global.u64  %rd4, %rd2;
    mul.wide.u32        %rd5, %r5, 4;               // byte offset of element i
    add.s64             %rd6, %rd3, %rd5;           // %rd6 = &x[i]
    add.s64             %rd7, %rd4, %rd5;           // %rd7 = &y[i]
    ld.global.f32       %f2, [%rd6];                // %f2 = x[i]
    ld.global.f32       %f3, [%rd7];                // %f3 = y[i]
    fma.rn.f32          %f4, %f1, %f2, %f3;         // %f4 = a * x[i] + y[i], one rounding
    st.global.f32       [%rd7], %f4;                // y[i] = %f4 (same address the load used)
```

## Kernels

| kernel | computes | PTX it exercises |
|---|---|---|
| [`vec_add`](kernels/vec_add.ptx) | c = a + b | thread index (`mad.lo.u32`), bounds check (`setp` + `bra`), `cvta.to.global`, 64-bit offsets (`mul.wide.u32`), `add.rn.f32` |
| [`vec_add_v4`](kernels/vec_add_v4.ptx) | c = a + b, four elements per thread | `ld/st.global.v4.f32`, a predicated scalar tail for n mod 4, `bra.uni` |
| [`saxpy`](kernels/saxpy.ptx) | y = a x + y, in place | `fma.rn.f32`, an `.f32` parameter |
| [`relu_max`, `relu_selp`](kernels/relu.ptx) | y = max(x, 0) | `max.f32`; `setp.lt.f32` + `selp.f32` (NaN and -0.0 behaviour in the file header) |
| [`row_sum`](kernels/row_sum.ptx) | out[r] = sum of row r | loop with a bottom-tested conditional branch, 64-bit pointer arithmetic |
| [`block_sum`](kernels/block_sum.ptx) | one partial sum per block | `.shared` array, tree reduction, `bar.sync` inside a loop |
| [`layernorm_rows`](kernels/layernorm_rows.ptx) | `torch.nn.functional.layer_norm` over each row (biased variance, eps, weight, bias) | three passes, two shared-memory reductions, `div.rn`, `sqrt.rn`, `fma.rn` |

Each file's header gives the exact contract and the launch shape, and its comments trace what every register holds. [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) reads `vec_add_v4` and `layernorm_rows` instruction by instruction.

## Quick start

### Running the tests

```bash
pip install numpy pytest
python -m pytest
```

No GPU is needed: the tests run every kernel in the interpreter against its exact reference. With a `ptxas` on the machine (`pip install nvidia-cuda-nvcc-cu12` provides one), they also assemble every kernel for sm_75 through sm_120.

### Running on a GPU

```bash
pip install cupy-cuda12x "cuda-toolkit[cudart,nvrtc]==12.*"
python run_gpu.py
```

`run_gpu.py` hands each `.ptx` file to the driver through `cuModuleLoad`, so the driver compiles the PTX and no CUDA Toolkit installation is needed. It runs the 238 cases, times every kernel against CuPy's own kernels and writes `RESULTS.md`. It works on Windows and Linux; [`docs/GPU.md`](docs/GPU.md) has the requirements and the timing method.

## Using the interpreter

```python
import numpy as np
import ptxsim

mem = ptxsim.GlobalMemory()
x = mem.alloc(np.arange(8, dtype=np.float32))
y = mem.alloc(np.ones(8, dtype=np.float32))

saxpy = ptxsim.load("kernels/saxpy.ptx")
saxpy.launch("saxpy", grid=(1,), block=(16,), args=[x, y, np.float32(2.0), np.uint32(8)], memory=mem)
print(mem.read(y))  # [ 1.  3.  5.  7.  9. 11. 13. 15.]
```

Launch it with `np.uint32(9)` for arrays of eight elements, and the ninth thread stops at its first load:

```
MemoryFault: kernels/saxpy.ptx:39 `ld.global.f32 %f2, [%rd6]` (block (0, 0, 0), thread (8, 0, 0)):
global access of 4 bytes at 0x7f0000000020 is outside every allocation
(0 bytes past the end of the allocation at 0x7f0000000000, size 32)
```

[`docs/INTERPRETER.md`](docs/INTERPRETER.md) lists what is modelled, what is reported and what is refused, and shows three one-line bugs that ptxas accepts and the interpreter pins to a line.

## What Triton's PTX does differently

Four things stand out when Triton's PTX is read next to these kernels. The excerpts are in [`docs/COMPARISON.md`](docs/COMPARISON.md).

1. **In Triton's LayerNorm, the lanes of a warp can hold different variances when they all store to one shared word.**
   - Line 87 contracts each lane's square into the first butterfly add, as an fma with the partner's rounded square (`triton_ref/ptx/layernorm_rows.sm75.ptx:84-87`). The two halves of a warp can therefore end with different values.
   - All 32 lanes then store to one shared word (`triton_ref/ptx/layernorm_rows.sm75.ptx:96`), and the PTX text does not determine which half's value is kept.
   - Replaying lines 84-95 with exact float32 arithmetic gives differing halves in 1665 of 10000 random warps; without the contraction, 0 of 10000 (`tools/triton_var_lanes.py`). Both values are float32 sums of the same 32 squares, associated differently.
   - These dumps are from the 3.9.0 release. Triton's main branch has since changed how stores with several writers to one shared address are emitted ([triton-lang/triton#13201](https://github.com/triton-lang/triton/pull/13201)); that version was not dumped here.
2. **Triton predicates every element unless it knows n is a multiple of 16.**
   - With n unspecialised, each thread of `vec_add` evaluates 8 predicates and issues 16 scalar loads (`triton_ref/ptx/vec_add.sm75.ptx:47-54`).
   - With n declared a multiple of 16, there are 2 predicates and `ld.global.v4.b32` (`triton_ref/ptx/vec_add.n16.sm75.ptx:41-42`, `triton_ref/ptx/vec_add.n16.sm75.ptx:51`).
   - `kernels/vec_add_v4.ptx` decides per thread instead; its vector path carries no predicate (`kernels/vec_add_v4.ptx:44-55`).
3. **Triton forms row offsets in 32 bits.**
   - Triton computes row * cols with `mul.lo.s32` and sign-extends the product afterwards (`triton_ref/ptx/row_sum.sm75.ptx:46-47`, `triton_ref/ptx/layernorm_rows.sm75.ptx:45-47`). The address is wrong once row * cols reaches 2^31.
   - The kernels here multiply with `mul.wide.u32` (`kernels/row_sum.ptx:41`, `kernels/layernorm_rows.ptx:53`).
   - This follows from the instructions. The tests do not exercise it: such a matrix is 8 GiB.
4. **The rounding mode is written in the text.**
   - `kernels/` names `.rn` on every float operation that rounds, and the LayerNorm uses no approximate instruction ([`docs/LAYERNORM.md`](docs/LAYERNORM.md) measures its error against float64).
   - With fusion on, Triton emits `fma.rn.f32` (`triton_ref/ptx/saxpy.sm75.ptx:124-131`). Where there is nothing to fuse, it writes plain `add.f32` (`triton_ref/ptx/vec_add.sm75.ptx:126`).
   - `ptxsim` refuses add/sub/mul without `.rn`, the forms ptxas may contract, so it only runs text whose rounding is fixed (`ptxsim/machine.py:471-473`).

Every claim in the documents points to a file and line, or to a script that reproduces the number. `tests/test_docs.py` checks the quotes, the line numbers and the tables.

## Target and PTX version

Every kernel declares `.version 7.0`, `.target sm_52` and `.address_size 64` (`kernels/vec_add.ptx:7-9`). The driver compiles PTX for the GPU it runs on, so the files load on newer GPUs unchanged. ptxas 12.9.86 and ptxas 13.5.79 assemble every file with no error and no warning for sm_75, sm_80, sm_86, sm_89, sm_90, sm_100 and sm_120, and the driver compiled them for an RTX 5060 Laptop GPU (sm_120). More in [`docs/GPU.md`](docs/GPU.md).

## Layout

```
kernels/        the seven kernels (relu.ptx holds two entries)
ptxsim/         the interpreter: parser.py, machine.py, fp.py, errors.py, ptxas.py
harness/        test cases and exact references (specs.py), interpreter backend
gpu/            loading, launching and timing through CuPy (loader.py)
tests/          pytest: arithmetic, interpreter, kernels, broken kernels, run_gpu.py
                against stand-ins (fakes.py), documents
triton_ref/     Triton kernels, dump_ptx.py, and the generated PTX in ptx/
tools/          scripts behind the tables in the documents
docs/           COMPARISON.md, WALKTHROUGH.md, INTERPRETER.md, GPU.md, LAYERNORM.md
run_gpu.py      GPU run that writes RESULTS.md
```

## Limitations

- **`ptxsim` is a checker for these kernels, not a GPU simulator.** It has no warps, so there is no `shfl` and it cannot run Triton's PTX. It models no approximate instruction and no `.ftz`.
- **One GPU run.** `RESULTS.md` covers one GPU (RTX 5060 Laptop, sm_120), one driver and Windows. The Triton kernels were compiled but not launched, since Triton has no Windows build, so nothing here compares speed with Triton. The timings are one run on one machine.
- **PTX ISA statements given without a citation to the specification.** These are the NaN and signed-zero semantics of `max.f32` (`kernels/relu.ptx:3-5`), the ordered `setp` comparisons, and the rule that f32 add/sub/mul without a rounding modifier may be contracted into an fma. The GPU cases with NaN, infinities and signed zeros test the first two, and they pass bit for bit on the GPU of `RESULTS.md`.

## License

MIT
