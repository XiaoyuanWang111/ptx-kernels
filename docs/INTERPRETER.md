# What `ptxsim` covers

`ptxsim/` is a Python and NumPy interpreter for exactly the subset of PTX that the kernels in `kernels/` use. It runs one launch thread by thread. Any instruction outside the subset is refused when the module is loaded, never skipped. `README.md` shows how to call it.

## Modelled

- `.reg`, `.param`, `.global` and `.shared` state spaces;
- `%tid`, `%ntid`, `%ctaid` and `%nctaid`;
- predicates and guarded instructions, `bra` and `bra.uni`, and `bar.sync` with an immediate barrier 0;
- the integer, conversion, comparison, select, load/store and float32 instructions that the kernels use, with `.rn` float arithmetic computed exactly (`ptxsim/fp.py`; checked against NumPy float32 and against exact rational arithmetic in `tests/test_fp.py`).

The threads of a block run as coroutines that stop at each barrier.

## Reported

- an access outside every allocation, or a misaligned one, as `MemoryFault`;
- a read of a register or of `.shared` bytes before anything wrote it, as `UninitializedRead`;
- two threads touching the same word with at least one write, as `DataRace`. In `.shared` this applies between two barriers; in `.global` it applies anywhere in the launch, because these kernels never communicate through global memory;
- a thread that exits while others wait at a barrier, as `BarrierError`;
- a launch whose arguments do not match the parameter types, as `LaunchError`;
- a loop that runs more than 20,000,000 steps in one thread (`ptxsim/machine.py:36`).

## Refused at load time

- any other opcode or modifier;
- `add.f32`, `sub.f32` and `mul.f32` without `.rn`, which ptxas may contract into an fma, so the result would not be defined by the text alone (`ptxsim/machine.py:471-473`);
- decimal float literals that are not exactly a float32.

## Not modelled

- warps, so there is no `shfl` and Triton's PTX cannot run here;
- approximate instructions;
- `.ftz`;
- NaN payloads of arithmetic results (the tests compare those by NaN-ness);
- timing.

It is a checker for these kernels, not a GPU simulator.

## Three broken kernels

The interpreter names the instruction, thread and address of a bug. `tests/test_mutations.py` breaks three kernels with one-line changes that ptxas still accepts:

- Without the bounds check of `vec_add` at `kernels/vec_add.ptx:34`, 33 of 35 cases fail with `MemoryFault`.
- With `setp.le.u64` instead of `setp.lt.u64` in the `row_sum` loop (`kernels/row_sum.ptx:50`), 18 of 24 fail with `MemoryFault`.
- Without the barrier between the two LayerNorm passes (`kernels/layernorm_rows.ptx:97`), 12 of 15 fail with `DataRace`.

The remaining cases are those in which the bug cannot show: blocks of one thread, or empty inputs. A GPU run would show these bugs differently:

- The first writes past the end of `c`, which the guard cells of `gpu/loader.py` catch without naming a line (`tests/test_run_gpu.py`, `test_guard_cells_catch_a_write_past_the_end`).
- The second gives wrong row sums.
- The third gives wrong values only when one thread runs ahead of another between the passes.

## ptxas in the tests

With a ptxas available, the tests also assemble each kernel for the seven architectures, and they assemble every interpreter snippet with ptxas before interpreting it, so the interpreter only ever runs text that ptxas accepts. `pip install nvidia-cuda-nvcc-cu12` provides ptxas 12.9. `ptxsim/ptxas.py` looks in `$PTXAS`, then `PATH`, then `CUDA_PATH`/`CUDA_HOME`, then `/usr/local/cuda/bin`, then the `nvidia` package folder in site-packages. Without ptxas, those checks are skipped.
