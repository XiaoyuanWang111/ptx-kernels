# Triton's PTX next to the directly written PTX

Kernel by kernel, this document compares the PTX that Triton 3.9.0 generates for `triton_ref/kernels.py` with the PTX in `kernels/`. Everything here is read off the two texts. Each excerpt is copied from its file with line numbers, and each cited instruction carries its `file:line`. `tests/test_docs.py` checks every excerpt, every citation and every table against the files and the scripts that produce them. Nothing here says anything about speed; timings exist only once `run_gpu.py` has written `RESULTS.md` on a GPU.

## How the Triton PTX was produced

`triton_ref/dump_ptx.py` compiles each kernel on the CPU with `triton.compile` for `GPUTarget("cuda", 75, 32)` and `GPUTarget("cuda", 90, 32)`, with `num_warps=4` and line information disabled. Each file starts with a four-line header that records how it was made. Below the header is Triton's output, unchanged:

`triton_ref/ptx/vec_add.sm75.ptx`, lines 1-4:

```ptx
// Triton 3.9.0 PTX for triton_ref/kernels.py:vec_add, written by triton_ref/dump_ptx.py.
// Target GPUTarget("cuda", 75, 32); num_warps=4; BLOCK=1024; enable_fp_fusion=True;
// pointer arguments 16-byte aligned (tt.divisibility=16); integer arguments not specialised; line info disabled.
// Everything below this header is Triton's output, unchanged.
```

Pointer arguments are compiled as 16-byte aligned. Integer arguments are not specialised, except in `vec_add.n16.sm75.ptx`, where `n` is declared a multiple of 16. At launch, Triton 3.9.0 applies the same attribute (`tt.divisibility` 16) to a tensor argument whose address is a multiple of 16 and to an integer argument that is a multiple of 16. This happens in `get_tensor_specialization` and `get_int_specialization` in `triton/backends/compiler.py` of the Triton 3.9.0 wheel, which is not part of this repository. At the size `run_gpu.py` times (`n = 2^24`), and with tensor addresses that are multiples of 16, Triton's `vec_add` is therefore compiled with the specialisation of the `n16` variant, not that of `vec_add.sm75.ptx`.

The sm_90 files differ from the sm_75 files only in the header's target line and in lines 9-10. `tests/test_docs.py` checks this for every pair:

`triton_ref/ptx/vec_add.sm90.ptx`, lines 9-10:

```ptx
.version 9.4
.target sm_90a
```

The rest of this document cites the sm_75 files.

## Instruction counts

The counts below come from `tools/ptx_stats.py`; its docstring gives the counting rules. They are static counts of the instructions in each text, not the number executed: a loop body counts once. Read the "work per thread" column first. A Triton program of `BLOCK` elements runs on 128 threads (`.reqntid 128`, `num_warps=4`), so each thread of `vec_add.sm75.ptx` handles 8 elements, while each thread of `kernels/vec_add.ptx` handles 1.

<!-- begin tools/ptx_stats.py -->
| kernel | file | work per thread | instr. | ld.global scalar / v4 | st.global scalar / v4 | ld/st.shared | predicated (not bra) | setp | selp | bra guarded / other | bar.sync | shfl | fma | f32 add/sub/mul without .rn | approx. or .full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vec_add | `kernels/vec_add.ptx` | 1 element | 22 | 2 / 0 | 1 / 0 | 0 | 0 | 1 | 0 | 1 / 0 | 0 | 0 | 0 | 0 | 0 |
| vec_add | `triton_ref/ptx/vec_add.sm75.ptx` | 8 elements (BLOCK 1024 / 128 threads) | 81 | 16 / 0 | 8 / 0 | 0 | 24 | 8 | 0 | 0 / 0 | 0 | 0 | 0 | 8 | 0 |
| vec_add | `triton_ref/ptx/vec_add.n16.sm75.ptx` | 8 elements (BLOCK 1024 / 128 threads) | 51 | 0 / 4 | 0 / 2 | 0 | 6 | 2 | 0 | 0 / 0 | 0 | 0 | 0 | 8 | 0 |
| vec_add_v4 | `kernels/vec_add_v4.ptx` | 4 elements | 45 | 6 / 2 | 3 / 1 | 0 | 12 | 5 | 0 | 2 / 1 | 0 | 0 | 0 | 0 | 0 |
| saxpy | `kernels/saxpy.ptx` | 1 element | 20 | 2 / 0 | 1 / 0 | 0 | 0 | 1 | 0 | 1 / 0 | 0 | 0 | 1 | 0 | 0 |
| saxpy | `triton_ref/ptx/saxpy.sm75.ptx` | 8 elements (BLOCK 1024 / 128 threads) | 79 | 16 / 0 | 8 / 0 | 0 | 24 | 8 | 0 | 0 / 0 | 0 | 0 | 8 | 0 | 0 |
| saxpy | `triton_ref/ptx/saxpy.nofusion.sm75.ptx` | 8 elements (BLOCK 1024 / 128 threads) | 87 | 16 / 0 | 8 / 0 | 0 | 24 | 8 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 |
| relu_max | `kernels/relu.ptx` (relu_max) | 1 element | 18 | 1 / 0 | 1 / 0 | 0 | 0 | 1 | 0 | 1 / 0 | 0 | 0 | 0 | 0 | 0 |
| relu_max | `triton_ref/ptx/relu_max.sm75.ptx` | 8 elements (BLOCK 1024 / 128 threads) | 62 | 8 / 0 | 8 / 0 | 0 | 16 | 8 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 0 |
| relu_selp | `kernels/relu.ptx` (relu_selp) | 1 element | 19 | 1 / 0 | 1 / 0 | 0 | 0 | 2 | 1 | 1 / 0 | 0 | 0 | 0 | 0 | 0 |
| relu_selp | `triton_ref/ptx/relu_where.sm75.ptx` | 8 elements (BLOCK 1024 / 128 threads) | 70 | 8 / 0 | 8 / 0 | 0 | 16 | 16 | 8 | 0 / 0 | 0 | 0 | 0 | 0 | 0 |
| row_sum | `kernels/row_sum.ptx` | 1 row (loop over cols) | 29 | 1 / 0 | 1 / 0 | 0 | 0 | 3 | 0 | 3 / 0 | 0 | 0 | 0 | 0 | 0 |
| row_sum | `triton_ref/ptx/row_sum.sm75.ptx` | 1 row (loop over cols) (BLOCK 128 / 128 threads) | 29 | 1 / 0 | 1 / 0 | 0 | 2 | 3 | 0 | 2 / 0 | 0 | 0 | 0 | 1 | 0 |
| block_sum | `kernels/block_sum.ptx` | 1 element | 41 | 1 / 0 | 1 / 0 | 5 | 1 | 5 | 0 | 4 / 0 | 2 | 0 | 0 | 0 | 0 |
| block_sum | `triton_ref/ptx/block_sum.sm75.ptx` | 2 elements (BLOCK 256 / 128 threads) | 47 | 2 / 0 | 1 / 0 | 2 | 3 | 3 | 0 | 0 / 0 | 1 | 7 | 0 | 8 | 0 |
| layernorm_rows | `kernels/layernorm_rows.ptx` | ceil(cols / B) elements per pass | 105 | 5 / 0 | 1 / 0 | 10 | 0 | 10 | 0 | 10 / 3 | 5 | 0 | 2 | 0 | 0 |
| layernorm_rows | `triton_ref/ptx/layernorm_rows.sm75.ptx` | 1 element (cols <= BLOCK) (BLOCK 128 / 128 threads) | 82 | 3 / 0 | 1 / 0 | 4 | 4 | 1 | 1 | 0 / 0 | 3 | 14 | 2 | 17 | 4 |
<!-- end tools/ptx_stats.py -->

## Entry interface (every kernel)

The directly written kernels declare their pointers as plain 64-bit parameters:

`kernels/vec_add.ptx`, lines 11-16:

```ptx
.visible .entry vec_add(
    .param .u64 vec_add_param_a,        // device address of a[0]
    .param .u64 vec_add_param_b,        // device address of b[0]
    .param .u64 vec_add_param_c,        // device address of c[0] (output)
    .param .u32 vec_add_param_n         // number of elements
)
```

Triton's entry for the same source signature:

`triton_ref/ptx/vec_add.sm75.ptx`, lines 15-27:

```ptx
.visible .entry vec_add(
	.param .u64 .ptr .global .align 1 vec_add_param_0,
	.param .u64 .ptr .global .align 1 vec_add_param_1,
	.param .u64 .ptr .global .align 1 vec_add_param_2,
	.param .u32 vec_add_param_3,
	.param .u64 .ptr .global .align 1 vec_add_param_4,
	.param .u64 .ptr .global .align 1 vec_add_param_5
)
.reqntid 128
{
	.reg .pred 	%p<9>;
	.reg .b32 	%r<39>;
	.reg .b64 	%rd<11>;
```

- **Pointers.** Triton declares pointer parameters `.ptr .global .align 1` and addresses memory through them directly. The direct PTX declares plain `.u64` parameters and converts each one from a generic to a `.global` address (`kernels/vec_add.ptx:36-38`).
- **Extra parameters.** Triton appends two pointer parameters that the source signature does not have, `vec_add_param_4` and `vec_add_param_5`. Nothing in this body loads them.
- **Block size.** Triton fixes the block size in the text with `.reqntid 128` and never reads `%ntid.x`. Each direct kernel reads it, for example `mov.u32 %r3, %ntid.x;` (`kernels/vec_add.ptx:29`), and takes its block size at launch: any size up to 1024, and a power of two for `block_sum` and `layernorm_rows`.
- **Register types.** Triton keeps float values in `.b32` registers and moves them with `ld.global.b32`/`st.global.b32`. The direct PTX uses `.f32` registers and `ld.global.f32`. Both are 32-bit; only the register typing differs.
- **Versions.** Triton emits `.version 8.8` with `.target sm_75`, and `.version 9.4` with `.target sm_90a`. The direct PTX uses `.version 7.0` with `.target sm_52` (`kernels/vec_add.ptx:7-8`), a choice explained in README.md under "Target and PTX version".
  - The version decides which ptxas accepts a file. ptxas 13.5.79 assembles all 16 Triton files for their own targets. ptxas 12.9.86 assembles the sm_75 files and stops at line 9 of every sm_90 file with `Unsupported .version 9.4; current version is '8.8'`. The command was `ptxas -arch=<target> <file> -o /dev/null`.

## Index formation and address arithmetic

The direct `vec_add` gives each thread one element, i = ctaid.x * ntid.x + tid.x, and forms the 64-bit byte offset 4i:

`kernels/vec_add.ptx`, lines 28-31:

```ptx
    mov.u32             %r2, %ctaid.x;              // %r2 = block index
    mov.u32             %r3, %ntid.x;               // %r3 = threads per block
    mov.u32             %r4, %tid.x;                // %r4 = thread index in the block
    mad.lo.u32          %r5, %r2, %r3, %r4;         // %r5 = i = ctaid.x * ntid.x + tid.x
```

`kernels/vec_add.ptx`, lines 39-42:

```ptx
    mul.wide.u32        %rd7, %r5, 4;               // %rd7 = (u64) i * 4, byte offset of element i
    add.s64             %rd8, %rd4, %rd7;           // %rd8  = &a[i]
    add.s64             %rd9, %rd5, %rd7;           // %rd9  = &b[i]
    add.s64             %rd10, %rd6, %rd7;          // %rd10 = &c[i]
```

Triton's `vec_add`:

`triton_ref/ptx/vec_add.sm75.ptx`, lines 32-46:

```ptx
	mov.u32 	%r25, %ctaid.x;
	shl.b32 	%r26, %r25, 10;
	ld.param.b64 	%rd9, [vec_add_param_2];
	ld.param.b32 	%r27, [vec_add_param_3];
	mov.u32 	%r28, %tid.x;
	shl.b32 	%r29, %r28, 2;
	and.b32 	%r30, %r29, 508;
	or.b32 	%r31, %r30, %r26;
	or.b32 	%r32, %r31, 1;
	or.b32 	%r33, %r31, 2;
	or.b32 	%r34, %r31, 3;
	or.b32 	%r35, %r31, 512;
	or.b32 	%r36, %r31, 513;
	or.b32 	%r37, %r31, 514;
	or.b32 	%r38, %r31, 515;
```

`triton_ref/ptx/vec_add.sm75.ptx`, lines 55-57:

```ptx
	mul.wide.s32 	%rd10, %r31, 4;
	add.s64 	%rd1, %rd7, %rd10;
	add.s64 	%rd2, %rd1, 2048;
```

How these lines combine:

- `%r26` = ctaid.x << 10, which is pid * 1024 (`BLOCK` = 1024).
- `%r30` = (tid.x << 2) & 508. Under `.reqntid 128`, tid.x < 128, so this equals 4 * tid.x.
- `%r31` = `%r30` | `%r26` is the thread's first element. An `or` gives the same result as an add here because the operands share no set bit: `%r30` < 1024 and `%r26` is a multiple of 1024.
- `%r32` to `%r34` add 1, 2 and 3 with `or`. `%r35` to `%r38` add 512 to 515 the same way.

Each thread therefore handles elements pid*1024 + 4t + {0, 1, 2, 3} and pid*1024 + 512 + 4t + {0, 1, 2, 3}. Line 57 forms the address of the second group as the first plus 2048 bytes (512 floats).

**Signedness.** Triton compares and widens indices as signed 32-bit values: `setp.lt.s32 %p1, %r31, %r27;` (`triton_ref/ptx/vec_add.sm75.ptx:47`) and `mul.wide.s32 %rd10, %r31, 4;` (`triton_ref/ptx/vec_add.sm75.ptx:55`). The direct PTX does both unsigned: `setp.ge.u32 %p1, %r5, %r1;` (`kernels/vec_add.ptx:33`) and `mul.wide.u32 %rd7, %r5, 4;` (`kernels/vec_add.ptx:39`). In `triton_ref/kernels.py` the argument `n` is `i32`; in the direct PTX it is `.u32`.

**Row offsets.** In the two-dimensional kernels, Triton forms row * cols as a 32-bit product and widens it afterwards:

- `row_sum`: `mul.lo.s32 %r9, %r5, %r8;` (`triton_ref/ptx/row_sum.sm75.ptx:46`), then `mad.wide.s32 %rd4, %r9, 4, %rd1;` (`triton_ref/ptx/row_sum.sm75.ptx:47`).
- `layernorm_rows`: `mul.lo.s32 %r10, %r9, %r6;` (`triton_ref/ptx/layernorm_rows.sm75.ptx:45`), then `mul.wide.s32 %rd9, %r10, 4;` (`triton_ref/ptx/layernorm_rows.sm75.ptx:47`).

The direct PTX widens first and multiplies in 64 bits: `mul.wide.u32 %rd5, %r6, %r2;` (`kernels/row_sum.ptx:41`) and `mul.wide.u32 %rd9, %r3, %r2;` (`kernels/layernorm_rows.ptx:53`). In the Triton text the element offset of a row is reduced modulo 2^32 and then sign-extended, so the address is wrong once row * cols reaches 2^31. In the direct PTX the 64-bit product is exact for every 32-bit row and cols. This follows from the instructions, and the tests do not exercise it: a matrix of 2^31 floats is 8 GiB.

## Mask predicates and vector width (vec_add, vec_add_v4)

With `n` not specialised, Triton gives every element its own predicate:

`triton_ref/ptx/vec_add.sm75.ptx`, lines 47-54:

```ptx
	setp.lt.s32 	%p1, %r31, %r27;
	setp.lt.s32 	%p2, %r32, %r27;
	setp.lt.s32 	%p3, %r33, %r27;
	setp.lt.s32 	%p4, %r34, %r27;
	setp.lt.s32 	%p5, %r35, %r27;
	setp.lt.s32 	%p6, %r36, %r27;
	setp.lt.s32 	%p7, %r37, %r27;
	setp.lt.s32 	%p8, %r38, %r27;
```

Each load is an inline-asm pair. The first statement zeroes the destination; the second loads under the element's predicate:

`triton_ref/ptx/vec_add.sm75.ptx`, lines 58-65:

```ptx
	// begin inline asm
	mov.u32 %r1, 0x0;
	@%p1 ld.global.b32 { %r1 }, [ %rd1 + 0 ];
	// end inline asm
	// begin inline asm
	mov.u32 %r2, 0x0;
	@%p2 ld.global.b32 { %r2 }, [ %rd1 + 4 ];
	// end inline asm
```

Per thread, that makes 16 predicated scalar loads and 8 predicated scalar stores (see the table). With `n` declared a multiple of 16, there are two predicates, one for each group of four contiguous elements, and the accesses become 16-byte vectors:

`triton_ref/ptx/vec_add.n16.sm75.ptx`, lines 39-51:

```ptx
	or.b32 	%r31, %r30, %r26;
	or.b32 	%r32, %r31, 512;
	setp.lt.s32 	%p1, %r31, %r27;
	setp.lt.s32 	%p2, %r32, %r27;
	mul.wide.s32 	%rd10, %r31, 4;
	add.s64 	%rd1, %rd7, %rd10;
	add.s64 	%rd2, %rd1, 2048;
	// begin inline asm
	mov.u32 %r1, 0x0;
	mov.u32 %r2, 0x0;
	mov.u32 %r3, 0x0;
	mov.u32 %r4, 0x0;
	@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
```

One predicate per group is exact in that case. A group starts at a multiple of 4, and `n` is a multiple of 4, so either all four elements of a group are below `n` or none is.

`kernels/vec_add_v4.ptx` decides per thread instead of per element. A thread whose four elements are all in range takes the vector path, which has no predicate:

`kernels/vec_add_v4.ptx`, lines 44-55:

```ptx
    shr.u32             %r6, %r1, 2;                    // %r6 = n / 4, the number of full vectors
    setp.ge.u32         %p1, %r5, %r6;                  // %p1 = (j >= n/4): no full vector here
    @%p1 bra            TAIL;

    ld.global.v4.f32    {%f1, %f2, %f3, %f4}, [%rd8];   // a[4j .. 4j+3], one 16-byte load
    ld.global.v4.f32    {%f5, %f6, %f7, %f8}, [%rd9];   // b[4j .. 4j+3]
    add.rn.f32          %f9, %f1, %f5;
    add.rn.f32          %f10, %f2, %f6;
    add.rn.f32          %f11, %f3, %f7;
    add.rn.f32          %f12, %f4, %f8;
    st.global.v4.f32    [%rd10], {%f9, %f10, %f11, %f12};   // c[4j .. 4j+3], one 16-byte store
    bra.uni             DONE;
```

The single thread j = n/4 (integer division) then handles the remaining n mod 4 elements with scalar accesses, each under its own predicate:

`kernels/vec_add_v4.ptx`, lines 58-67:

```ptx
    setp.ne.u32         %p2, %r5, %r6;                  // only thread j == n/4 owns the tail
    @%p2 bra            DONE;
    and.b32             %r7, %r1, 3;                    // %r7 = n % 4, tail length 0..3
    setp.ge.u32         %p3, %r7, 1;                    // element 4j   exists
    setp.ge.u32         %p4, %r7, 2;                    // element 4j+1 exists
    setp.ge.u32         %p5, %r7, 3;                    // element 4j+2 exists
    @%p3 ld.global.f32  %f1, [%rd8];
    @%p3 ld.global.f32  %f5, [%rd9];
    @%p3 add.rn.f32     %f9, %f1, %f5;
    @%p3 st.global.f32  [%rd10], %f9;
```

Both forms need 16-byte alignment. The direct PTX states it as a precondition:

`kernels/vec_add_v4.ptx`, lines 10-11:

```ptx
// Precondition: a, b and c are 16-byte aligned (a .v4.f32 access must be);
// gpu/loader.py checks this when it allocates; ptxsim faults on a misaligned access.
```

`gpu/loader.py` checks it for every buffer it allocates, with `if dev.data.ptr % 16:` (`gpu/loader.py:81`), and ptxsim raises `MemoryFault` on a misaligned vector access (`tests/test_ptxsim.py`, `test_misaligned_vector_access_is_a_memory_fault`). Triton's form depends on the `tt.divisibility=16` attribute of the pointers, which header line 3 records.

## FMA contraction (saxpy)

The direct `saxpy` asks for one rounding explicitly: `fma.rn.f32 %f4, %f1, %f2, %f3;` (`kernels/saxpy.ptx:41`). Every rounding float operation in `kernels/` (add, sub, mul, div, sqrt, fma and the int-to-float cvt) names its rounding mode (`.rn`). `ptxsim` refuses `add.f32`, `sub.f32` and `mul.f32` written without one, because ptxas may contract those into an fma, so the text alone would not define the result (`ptxsim/machine.py:471-473`).

With Triton's default `enable_fp_fusion=True`, the multiply and add become one `fma.rn.f32` per element, with operands a, x, y:

`triton_ref/ptx/saxpy.sm75.ptx`, lines 124-131:

```ptx
	fma.rn.f32 	%r17, %r27, %r1, %r9;
	fma.rn.f32 	%r18, %r27, %r2, %r10;
	fma.rn.f32 	%r19, %r27, %r3, %r11;
	fma.rn.f32 	%r20, %r27, %r4, %r12;
	fma.rn.f32 	%r21, %r27, %r5, %r13;
	fma.rn.f32 	%r22, %r27, %r6, %r14;
	fma.rn.f32 	%r23, %r27, %r7, %r15;
	fma.rn.f32 	%r24, %r27, %r8, %r16;
```

With fusion off, Triton writes `mul.rn.f32` followed by `add.rn.f32`. Writing `.rn` explicitly keeps ptxas from fusing the pair:

`triton_ref/ptx/saxpy.nofusion.sm75.ptx`, lines 124-139:

```ptx
	mul.rn.f32 	%r40, %r27, %r1;
	mul.rn.f32 	%r41, %r27, %r2;
	mul.rn.f32 	%r42, %r27, %r3;
	mul.rn.f32 	%r43, %r27, %r4;
	mul.rn.f32 	%r44, %r27, %r5;
	mul.rn.f32 	%r45, %r27, %r6;
	mul.rn.f32 	%r46, %r27, %r7;
	mul.rn.f32 	%r47, %r27, %r8;
	add.rn.f32 	%r17, %r40, %r9;
	add.rn.f32 	%r18, %r41, %r10;
	add.rn.f32 	%r19, %r42, %r11;
	add.rn.f32 	%r20, %r43, %r12;
	add.rn.f32 	%r21, %r44, %r13;
	add.rn.f32 	%r22, %r45, %r14;
	add.rn.f32 	%r23, %r46, %r15;
	add.rn.f32 	%r24, %r47, %r16;
```

Where there is nothing to fuse, Triton emits the form with no rounding modifier, for example `add.f32 %r17, %r1, %r9;` (`triton_ref/ptx/vec_add.sm75.ptx:126`). The table column "f32 add/sub/mul without .rn" counts these forms in each text.

## relu

`tl.maximum(x, 0.0)` becomes `max.f32 %r9, %r1, 0f00000000;` (`triton_ref/ptx/relu_max.sm75.ptx:90`). This is the same instruction as `max.f32 %f2, %f1, 0f00000000;` (`kernels/relu.ptx:41`), so the two agree on NaN and on -0.0 as well. The header of `kernels/relu.ptx` (lines 3-5) states those cases.

`tl.where(x < 0.0, 0.0, x)` becomes `setp.lt.f32 %p16, %r1, 0f00000000;` (`triton_ref/ptx/relu_where.sm75.ptx:97`) followed by `selp.b32 %r9, 0, %r1, %p16;` (`triton_ref/ptx/relu_where.sm75.ptx:98`). The compare is the same ordered `setp.lt.f32` as `setp.lt.f32 %p2, %f1, 0f00000000;` (`kernels/relu.ptx:73`). The select is a `selp.b32` with the integer 0, which has the bits of +0.0, where the direct PTX has `selp.f32 %f2, 0f00000000, %f1, %p2;` (`kernels/relu.ptx:74`).

## row_sum: shape of the loop

The direct PTX:

`kernels/row_sum.ptx`, lines 32-51:

```ptx
    setp.ge.u32         %p1, %r6, %r1;
    @%p1 bra            DONE;                       // bounds check on the row

    cvta.to.global.u64  %rd3, %rd1;
    cvta.to.global.u64  %rd4, %rd2;
    mov.f32             %f1, 0f00000000;            // %f1 = acc = +0.0
    setp.eq.u32         %p2, %r2, 0;
    @%p2 bra            STORE;                      // empty row: nothing to add

    mul.wide.u32        %rd5, %r6, %r2;             // %rd5 = r * cols (64-bit element index)
    shl.b64             %rd6, %rd5, 2;              // %rd6 = 4 r cols, byte offset of row r
    add.s64             %rd7, %rd3, %rd6;           // %rd7 = p = &m[r][0]
    mul.wide.u32        %rd8, %r2, 4;               // %rd8 = 4 cols, bytes per row
    add.s64             %rd9, %rd7, %rd8;           // %rd9 = end = &m[r][cols]
LOOP:
    ld.global.f32       %f2, [%rd7];                // %f2 = *p = m[r][j]
    add.rn.f32          %f1, %f1, %f2;              // acc = acc + m[r][j]
    add.s64             %rd7, %rd7, 4;              // p = p + 1 element
    setp.lt.u64         %p3, %rd7, %rd9;            // %p3 = (p < end)
    @%p3 bra            LOOP;                       // back edge, taken cols - 1 times
```

Triton:

`triton_ref/ptx/row_sum.sm75.ptx`, lines 38-60:

```ptx
	setp.lt.s32 	%p1, %r5, 1;
	mov.b32 	%r12, 0;
	setp.lt.s32 	%p3, %r3, %r4;
	@%p1 bra 	$L__BB0_3;
// %bb.1:                               // %.lr.ph.preheader
	ld.param.b64 	%rd1, [row_sum_param_0];
	cvt.u64.u32 	%rd5, %r5;
	add.s32 	%r8, %r1, %r2;
	mul.lo.s32 	%r9, %r5, %r8;
	mad.wide.s32 	%rd4, %r9, 4, %rd1;
	mov.b32 	%r12, 0f00000000;
$L__BB0_2:                              // %.lr.ph
                                        // =>This Inner Loop Header: Depth=1
	mov.b32 	%r11, 0;
	// begin inline asm
	mov.u32 %r10, %r11;
	@%p3 ld.global.b32 { %r10 }, [ %rd4 + 0 ];
	// end inline asm
	add.f32 	%r12, %r12, %r10;
	add.s64 	%rd5, %rd5, -1;
	add.s64 	%rd4, %rd4, 4;
	setp.ne.b64 	%p2, %rd5, 0;
	@%p2 bra 	$L__BB0_2;
```

- **Rows past the end.** In the direct PTX, a thread whose row is out of range leaves at `kernels/row_sum.ptx:33`. Triton keeps every lane in the loop: it loads under `%p3` (`@%p3 ld.global.b32 { %r10 }, [ %rd4 + 0 ];` (`triton_ref/ptx/row_sum.sm75.ptx:54`)) and stores under `%p3` (`@%p3 st.global.b32 [ %rd3 + 0 ], { %r12 };` (`triton_ref/ptx/row_sum.sm75.ptx:64`)).
- **Loop control.** The direct PTX compares a moving pointer with an end pointer (`setp.lt.u64 %p3, %rd7, %rd9;` (`kernels/row_sum.ptx:50`)). Triton counts down a 64-bit counter initialised from cols (`cvt.u64.u32 %rd5, %r5;` (`triton_ref/ptx/row_sum.sm75.ptx:44`), `setp.ne.b64 %p2, %rd5, 0;` (`triton_ref/ptx/row_sum.sm75.ptx:59`)). Both loops test at the bottom. Both skip the loop for an empty row: `setp.eq.u32 %p2, %r2, 0;` (`kernels/row_sum.ptx:38`) and `setp.lt.s32 %p1, %r5, 1;` (`triton_ref/ptx/row_sum.sm75.ptx:38`).
- **Accumulation.** Both add a row's elements left to right into an accumulator that starts at +0.0: `mov.f32 %f1, 0f00000000;` (`kernels/row_sum.ptx:37`) and `add.rn.f32 %f1, %f1, %f2;` (`kernels/row_sum.ptx:48`) in the direct PTX, `mov.b32 %r12, 0f00000000;` (`triton_ref/ptx/row_sum.sm75.ptx:48`) and `add.f32 %r12, %r12, %r10;` (`triton_ref/ptx/row_sum.sm75.ptx:56`) in Triton's. Read off the texts, the two perform the same sequence of float32 additions. That `add.f32` cannot be contracted, because no multiply feeds it.

## block_sum: structure of the reduction

Triton:

`triton_ref/ptx/block_sum.sm75.ptx`, lines 52-80:

```ptx
	mad.wide.u32 	%rd2, %r5, 4, %rd4;
	add.f32 	%r13, %r1, %r3;
	shfl.sync.bfly.b32 	%r14, %r13, 16, 31, -1;
	add.f32 	%r15, %r13, %r14;
	shfl.sync.bfly.b32 	%r16, %r15, 8, 31, -1;
	add.f32 	%r17, %r15, %r16;
	shfl.sync.bfly.b32 	%r18, %r17, 4, 31, -1;
	add.f32 	%r19, %r17, %r18;
	shfl.sync.bfly.b32 	%r20, %r19, 2, 31, -1;
	add.f32 	%r21, %r19, %r20;
	shfl.sync.bfly.b32 	%r22, %r21, 1, 31, -1;
	add.f32 	%r23, %r21, %r22;
	shr.u32 	%r24, %r8, 3;
	and.b32 	%r25, %r24, 12;
	mov.b32 	%r26, global_smem;
	add.s32 	%r27, %r26, %r25;
	st.shared.b32 	[%r27], %r23;
	bar.sync 	0;
	shl.b32 	%r28, %r8, 2;
	and.b32 	%r29, %r28, 12;
	add.s32 	%r30, %r26, %r29;
	ld.shared.b32 	%r31, [%r30];
	shfl.sync.bfly.b32 	%r32, %r31, 2, 31, -1;
	add.f32 	%r33, %r31, %r32;
	shfl.sync.bfly.b32 	%r34, %r33, 1, 31, -1;
	add.f32 	%r4, %r33, %r34;
	setp.eq.b32 	%p3, %r8, 0;
	// begin inline asm
	@%p3 st.global.b32 [ %rd2 + 0 ], { %r4 };
```

The direct PTX:

`kernels/block_sum.ptx`, lines 40-62:

```ptx
    mov.u32             %r6, sdata;                         // %r6 = .shared address of sdata[0]
    shl.b32             %r7, %r4, 2;
    add.s32             %r8, %r6, %r7;                      // %r8 = &sdata[t]
    st.shared.f32       [%r8], %f1;                         // sdata[t] = v
    bar.sync            0;                                  // all of sdata[0 .. B-1] written

    shr.u32             %r9, %r3, 1;                        // %r9 = s = B / 2
    setp.eq.u32         %p2, %r9, 0;
    @%p2 bra            WRITE;                              // B == 1: no tree
TREE:
    setp.ge.u32         %p3, %r4, %r9;                      // %p3 = (t >= s): no add this step
    @%p3 bra            SYNC;
    shl.b32             %r10, %r9, 2;
    add.s32             %r11, %r8, %r10;                    // %r11 = &sdata[t + s]
    ld.shared.f32       %f2, [%r8];                         // %f2 = sdata[t]
    ld.shared.f32       %f3, [%r11];                        // %f3 = sdata[t + s]
    add.rn.f32          %f2, %f2, %f3;
    st.shared.f32       [%r8], %f2;                         // sdata[t] = sdata[t] + sdata[t + s]
SYNC:
    bar.sync            0;                                  // reached by all B threads every step
    shr.u32             %r9, %r9, 1;                        // s = s / 2
    setp.ne.u32         %p2, %r9, 0;
    @%p2 bra            TREE;
```

Triton's reduction runs in these steps (line numbers of `triton_ref/ptx/block_sum.sm75.ptx`):

1. Each of 128 threads loads two neighbouring elements (lines 36-50).
2. It adds them (line 53).
3. Five butterfly shuffles reduce within the warp (lines 54-63).
4. One word per warp goes to shared memory, at `global_smem` + ((tid >> 3) & 12), which is 4 * (warp index) for tid < 128 (lines 64-68).
5. A single `bar.sync` follows (line 69).
6. Each thread reads word (tid & 3) (lines 70-73).
7. Two more butterflies combine the four words (lines 74-77).
8. Thread 0 stores the result (lines 78-80).

The direct PTX gives each of B threads one element and keeps every partial sum in shared memory. It then runs log2(B) rounds, each ending in a `bar.sync` that every thread executes (`kernels/block_sum.ptx:59`). The two association orders differ, so the two sums can differ in the last bits. `harness/specs.py` models the order of the direct PTX (`tree_sum_reference`, `block_sum_reference`).

## layernorm_rows

**Data movement.** Triton loads each x element once (`@%p1 ld.global.b32 { %r1 }, [ %rd1 + 0 ];` (`triton_ref/ptx/layernorm_rows.sm75.ptx:54`)) and keeps it in `%r1`, and the deviation in `%r37`, for the rest of the kernel. The direct PTX loads x in each of its three passes: `ld.global.f32 %f4, [%rd14];` (`kernels/layernorm_rows.ptx:70`), `ld.global.f32 %f4, [%rd14];` (`kernels/layernorm_rows.ptx:107`) and `ld.global.f32 %f4, [%rd14];` (`kernels/layernorm_rows.ptx:149`).

The Triton text handles cols <= `BLOCK` = 128, one element per thread, and masks off lanes past cols with `setp.lt.s32 %p1, %r8, %r9;` (`triton_ref/ptx/layernorm_rows.sm75.ptx:44`). `triton_ref/kernels.py` launches it with `BLOCK=triton.next_power_of_2(cols)` (`triton_ref/kernels.py:124`). The direct PTX loops over any 1 <= cols <= 2^24 (`kernels/layernorm_rows.ptx:13-15`).

**Rounding.** Triton's mean and inverse standard deviation:

`triton_ref/ptx/layernorm_rows.sm75.ptx`, lines 80-81:

```ptx
	cvt.rn.f32.s32 	%r34, %r9;
	div.full.f32 	%r35, %r33, %r34;
```

`triton_ref/ptx/layernorm_rows.sm75.ptx`, lines 103-107:

```ptx
	div.full.f32 	%r54, %r53, %r34;
	add.f32 	%r55, %r11, %r54;
	sqrt.approx.ftz.f32 	%r56, %r55;
	mov.b32 	%r57, 0f3F800000;
	div.full.f32 	%r58, %r57, %r56;
```

The same steps in the direct PTX:

`kernels/layernorm_rows.ptx`, lines 134-137:

```ptx
    div.rn.f32          %f12, %f11, %f2;                // %f12 = var
    add.rn.f32          %f13, %f12, %f1;                // %f13 = var + eps
    sqrt.rn.f32         %f14, %f13;                     // %f14 = sqrt(var + eps), correctly rounded
    div.rn.f32          %f15, 0f3F800000, %f14;         // %f15 = rstd = 1 / sqrt(var + eps)
```

- Triton divides with `div.full.f32` (`triton_ref/ptx/layernorm_rows.sm75.ptx:81`, `triton_ref/ptx/layernorm_rows.sm75.ptx:103`, `triton_ref/ptx/layernorm_rows.sm75.ptx:107`) and takes the square root with `sqrt.approx.ftz.f32` (`triton_ref/ptx/layernorm_rows.sm75.ptx:105`). The direct PTX uses `div.rn.f32` and `sqrt.rn.f32` (`kernels/layernorm_rows.ptx:96`, `kernels/layernorm_rows.ptx:134`, `kernels/layernorm_rows.ptx:136`, `kernels/layernorm_rows.ptx:137`), the IEEE round-to-nearest forms.
- `div.full.f32` and `sqrt.approx.ftz.f32` are not the round-to-nearest forms. Their error bounds are in the PTX ISA and were not re-checked here.
- The block comment at `triton_ref/ptx/layernorm_rows.sm75.ptx:35` names `__nv_sqrtf` (libdevice's `sqrtf`).
- The two byte arrays at lines 15-16 hold the strings `__CUDA_FTZ` and `__CUDA_PREC_SQRT`. `tests/test_docs.py` decodes them.

`triton_ref/ptx/layernorm_rows.sm75.ptx`, lines 15-16:

```ptx
.global .align 1 .b8 _$_str[11] = {95, 95, 67, 85, 68, 65, 95, 70, 84, 90};
.global .align 1 .b8 _$_str_$_2[17] = {95, 95, 67, 85, 68, 65, 95, 80, 82, 69, 67, 95, 83, 81, 82, 84};
```

**The variance is not warp-uniform before it is stored.** The second reduction (the line numbers in the list below are those of this file):

`triton_ref/ptx/layernorm_rows.sm75.ptx`, lines 82-98:

```ptx
	sub.f32 	%r36, %r1, %r35;
	selp.f32 	%r37, %r36, 0f00000000, %p1;
	mul.f32 	%r38, %r37, %r37;
	bar.sync 	0;
	shfl.sync.bfly.b32 	%r39, %r38, 16, 31, -1;
	fma.rn.f32 	%r40, %r37, %r37, %r39;
	shfl.sync.bfly.b32 	%r41, %r40, 8, 31, -1;
	add.f32 	%r42, %r40, %r41;
	shfl.sync.bfly.b32 	%r43, %r42, 4, 31, -1;
	add.f32 	%r44, %r42, %r43;
	shfl.sync.bfly.b32 	%r45, %r44, 2, 31, -1;
	add.f32 	%r46, %r44, %r45;
	shfl.sync.bfly.b32 	%r47, %r46, 1, 31, -1;
	add.f32 	%r48, %r46, %r47;
	st.shared.b32 	[%r25], %r48;
	bar.sync 	0;
	ld.shared.b32 	%r49, [%r28];
```

1. Line 84 rounds this lane's square d * d.
2. Line 86 fetches the rounded square of lane ^ 16.
3. Line 87 contracts the multiply into the first butterfly add: fma(d, d, partner's rounded square). Lane i thus adds its own exact square to its partner's rounded square, and lane i ^ 16 does the reverse. The two results can differ in the last bit.
4. The remaining butterflies (lines 88-95) stay inside each half-warp, so lanes 0-15 end with one value and lanes 16-31 with one value, possibly different.
5. At line 96 all 32 lanes store to one word. The address `%r25` comes from tid >> 3 at lines 66-69, so it is the same for every lane of a warp.

`tools/triton_var_lanes.py` replays lines 84-95 with exact float32 arithmetic for random warps, with a control that has no contraction:

<!-- begin tools/triton_var_lanes.py -->
10000 warps, d = x - mean drawn from N(0, 1) in float32 (seed 2026):

| reduction | warps whose lanes disagree | most distinct values in one warp | largest (max - min) / min |
|---|---|---|---|
| as in the PTX (fma.rn.f32 at line 87) | 1665 | 2 | 2.31e-07 |
| control: mul.f32 then add.f32 | 0 | 1 | 0.00e+00 |
<!-- end tools/triton_var_lanes.py -->

Both values are float32 sums of the same 32 squares, associated differently; neither is wrong. What the text shows is that the PTX does not determine which of the two values the word holds after line 96. After the `bar.sync` at line 97, each thread reads one of the four words (line 98), and two more butterflies (lines 99-102) combine all four, so the threads of a block still agree on one variance. The first reduction (lines 56-65) uses only `add.f32`, and a butterfly pair adds the same two operands in both lanes, so all lanes agree there; the control row replays that case.

**Output.** `mul.f32 %r59, %r37, %r58;` (`triton_ref/ptx/layernorm_rows.sm75.ptx:120`) and `fma.rn.f32 %r5, %r59, %r3, %r4;` (`triton_ref/ptx/layernorm_rows.sm75.ptx:121`) compute (d * rstd) * w + b with one fma, the same shape as `mul.rn.f32 %f18, %f10, %f15;` (`kernels/layernorm_rows.ptx:153`) and `fma.rn.f32 %f19, %f18, %f16, %f17;` (`kernels/layernorm_rows.ptx:154`).

## Not covered here

- **SASS.** ptxas or the driver compiles both texts again. Register allocation, scheduling and any later transformation do not show in the PTX.
- **Speed.** See `RESULTS.md` after a GPU run.
- **Dynamic counts.** These are not given. The table counts each loop body once.
- **Later Triton versions.** Everything here is the 3.9.0 release. Triton's main branch has since changed how stores with several writers to one shared address are emitted ([triton-lang/triton#13201](https://github.com/triton-lang/triton/pull/13201)), which bears on the `layernorm_rows` section above; that version was not dumped here.
