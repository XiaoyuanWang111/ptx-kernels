# Line-by-line reading of vec_add_v4 and layernorm_rows

This document reads every instruction of two kernels. For each one it gives what the instruction leaves in its destination and which memory it reads or writes. The instruction column is copied from the file with the comment removed and the spacing collapsed. `tests/test_docs.py` checks that each row matches its line and that no instruction line of either entry is missing. Labels are not instructions, so they get no row of their own. The row of the first instruction after a label names the label in parentheses.

Notation:

- **Kernel arguments.** `a`, `b` and `c` (in `vec_add_v4`) and `x`, `y`, `w` and `b` (in `layernorm_rows`, where `b` is the bias) stand for the device addresses passed as kernel arguments.
- **Launch values.** `n`, `rows`, `cols` and `eps` are the scalar arguments. B = `%ntid.x` is the block size.
- **Integer arithmetic.** It is 32-bit unless the register is a `%rd` (64-bit). `n/4` means integer division.
- **Rounding.** "Rounded" means rounded to the nearest float32, ties to even. Every float instruction in these files that rounds uses `.rn`.

## `kernels/vec_add_v4.ptx`

Lines 23-26 declare 6 predicates, 8 32-bit, 13 float32 and 11 64-bit registers. Thread j owns elements 4j to 4j+3. The comment block at the top of the file (lines 1-11) states the launch shape and the 16-byte alignment precondition.

| line | instruction | registers and memory |
|---|---|---|
| 28 | `ld.param.u64 %rd1, [vec_add_v4_param_a];` | `%rd1` = a. Reads 8 bytes of the parameter space. |
| 29 | `ld.param.u64 %rd2, [vec_add_v4_param_b];` | `%rd2` = b. |
| 30 | `ld.param.u64 %rd3, [vec_add_v4_param_c];` | `%rd3` = c. |
| 31 | `ld.param.u32 %r1, [vec_add_v4_param_n];` | `%r1` = n. Reads 4 bytes of the parameter space. |
| 32 | `cvta.to.global.u64 %rd4, %rd1;` | `%rd4` = a converted from a generic to a `.global` address. |
| 33 | `cvta.to.global.u64 %rd5, %rd2;` | `%rd5` = b as a `.global` address. |
| 34 | `cvta.to.global.u64 %rd6, %rd3;` | `%rd6` = c as a `.global` address. |
| 36 | `mov.u32 %r2, %ctaid.x;` | `%r2` = ctaid.x, the block index. |
| 37 | `mov.u32 %r3, %ntid.x;` | `%r3` = B. |
| 38 | `mov.u32 %r4, %tid.x;` | `%r4` = tid.x, the thread index in the block. |
| 39 | `mad.lo.u32 %r5, %r2, %r3, %r4;` | `%r5` = j = ctaid.x * B + tid.x, the low 32 bits of the product plus tid.x. |
| 40 | `mul.wide.u32 %rd7, %r5, 16;` | `%rd7` = 16 j as a 64-bit value. `mul.wide.u32` keeps the whole product, so it cannot wrap. |
| 41 | `add.s64 %rd8, %rd4, %rd7;` | `%rd8` = `%rd4` + 16 j = address of a[4j]. This only forms an address; nothing is read. |
| 42 | `add.s64 %rd9, %rd5, %rd7;` | `%rd9` = address of b[4j]. |
| 43 | `add.s64 %rd10, %rd6, %rd7;` | `%rd10` = address of c[4j]. |
| 44 | `shr.u32 %r6, %r1, 2;` | `%r6` = n >> 2 = n/4, the number of complete groups of four. |
| 45 | `setp.ge.u32 %p1, %r5, %r6;` | `%p1` = (j >= n/4), compared unsigned. |
| 46 | `@%p1 bra TAIL;` | If `%p1`, continue at TAIL (line 57). Threads with j < n/4 fall through. |
| 48 | `ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd8];` | Reads 16 bytes, a[4j] to a[4j+3], into `%f1` to `%f4`. The address is a multiple of 16 because a is and 16 j is. |
| 49 | `ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd9];` | Reads 16 bytes, b[4j] to b[4j+3], into `%f5` to `%f8`. |
| 50 | `add.rn.f32 %f9, %f1, %f5;` | `%f9` = a[4j] + b[4j], rounded. |
| 51 | `add.rn.f32 %f10, %f2, %f6;` | `%f10` = a[4j+1] + b[4j+1], rounded. |
| 52 | `add.rn.f32 %f11, %f3, %f7;` | `%f11` = a[4j+2] + b[4j+2], rounded. |
| 53 | `add.rn.f32 %f12, %f4, %f8;` | `%f12` = a[4j+3] + b[4j+3], rounded. |
| 54 | `st.global.v4.f32 [%rd10], {%f9, %f10, %f11, %f12};` | Writes 16 bytes, `%f9` to `%f12`, to c[4j] to c[4j+3]. |
| 55 | `bra.uni DONE;` | Continue at DONE (line 77). The branch has no guard, so every thread that executes it takes it, which is what `.uni` asserts. |
| 58 | `setp.ne.u32 %p2, %r5, %r6;` | (TAIL, reached when j >= n/4) `%p2` = (j != n/4). |
| 59 | `@%p2 bra DONE;` | If `%p2`, continue at DONE. Only the thread with j = n/4 goes on; for it, 4j = n - (n mod 4). |
| 60 | `and.b32 %r7, %r1, 3;` | `%r7` = n & 3 = n mod 4, the number of tail elements (0 to 3). |
| 61 | `setp.ge.u32 %p3, %r7, 1;` | `%p3` = (n mod 4 >= 1): element 4j exists. |
| 62 | `setp.ge.u32 %p4, %r7, 2;` | `%p4` = (n mod 4 >= 2): element 4j+1 exists. |
| 63 | `setp.ge.u32 %p5, %r7, 3;` | `%p5` = (n mod 4 >= 3): element 4j+2 exists. |
| 64 | `@%p3 ld.global.f32 %f1, [%rd8];` | If `%p3`: reads 4 bytes, a[4j], into `%f1`. Otherwise there is no access, and `%f1` stays unwritten. |
| 65 | `@%p3 ld.global.f32 %f5, [%rd9];` | If `%p3`: reads b[4j] into `%f5`. |
| 66 | `@%p3 add.rn.f32 %f9, %f1, %f5;` | If `%p3`: `%f9` = `%f1` + `%f5`, rounded. It is guarded by the same predicate as the loads, so it never reads an unwritten register. |
| 67 | `@%p3 st.global.f32 [%rd10], %f9;` | If `%p3`: writes `%f9` to c[4j]. |
| 68 | `@%p4 ld.global.f32 %f2, [%rd8+4];` | If `%p4`: reads a[4j+1] (address `%rd8` + 4) into `%f2`. |
| 69 | `@%p4 ld.global.f32 %f6, [%rd9+4];` | If `%p4`: reads b[4j+1] into `%f6`. |
| 70 | `@%p4 add.rn.f32 %f10, %f2, %f6;` | If `%p4`: `%f10` = `%f2` + `%f6`, rounded. |
| 71 | `@%p4 st.global.f32 [%rd10+4], %f10;` | If `%p4`: writes `%f10` to c[4j+1]. |
| 72 | `@%p5 ld.global.f32 %f3, [%rd8+8];` | If `%p5`: reads a[4j+2] (address `%rd8` + 8) into `%f3`. |
| 73 | `@%p5 ld.global.f32 %f7, [%rd9+8];` | If `%p5`: reads b[4j+2] into `%f7`. |
| 74 | `@%p5 add.rn.f32 %f11, %f3, %f7;` | If `%p5`: `%f11` = `%f3` + `%f7`, rounded. |
| 75 | `@%p5 st.global.f32 [%rd10+8], %f11;` | If `%p5`: writes `%f11` to c[4j+2]. |
| 78 | `ret;` | (DONE) The thread exits. |

Memory per thread:

- **Full vector (j < n/4).** Two 16-byte loads and one 16-byte store.
- **Tail thread (j = n/4).** n mod 4 elements, each with two 4-byte loads and one 4-byte store.
- **Every other thread.** No memory access.

Every element below n is therefore read once from each input and written once.

## `kernels/layernorm_rows.ptx`

Lines 30-33 declare 4 predicates, 13 32-bit, 20 float32 and 18 64-bit registers. Line 34 allocates `sdata`, 1024 float32 values of `.shared` memory per block. The block with index r normalises row r. Thread t visits columns t, t + B, t + 2B, and so on.

| line | instruction | registers and memory |
|---|---|---|
| 36 | `ld.param.u64 %rd1, [layernorm_rows_param_x];` | `%rd1` = x, the address of x[0][0]. Reads 8 bytes of the parameter space. |
| 37 | `ld.param.u64 %rd2, [layernorm_rows_param_y];` | `%rd2` = y. |
| 38 | `ld.param.u64 %rd3, [layernorm_rows_param_w];` | `%rd3` = w. |
| 39 | `ld.param.u64 %rd4, [layernorm_rows_param_b];` | `%rd4` = b. |
| 40 | `ld.param.u32 %r1, [layernorm_rows_param_rows];` | `%r1` = rows. |
| 41 | `ld.param.u32 %r2, [layernorm_rows_param_cols];` | `%r2` = cols. |
| 42 | `ld.param.f32 %f1, [layernorm_rows_param_eps];` | `%f1` = eps (4 bytes, float32). |
| 43 | `mov.u32 %r3, %ctaid.x;` | `%r3` = r = ctaid.x, the row this block normalises. |
| 44 | `mov.u32 %r4, %ntid.x;` | `%r4` = B. |
| 45 | `mov.u32 %r5, %tid.x;` | `%r5` = t = tid.x. |
| 46 | `setp.ge.u32 %p1, %r3, %r1;` | `%p1` = (r >= rows). The value is the same for every thread of the block. |
| 47 | `@%p1 bra DONE;` | If `%p1`, continue at DONE (line 158). The whole block leaves together, so no thread is left waiting at a barrier. |
| 49 | `cvta.to.global.u64 %rd5, %rd1;` | `%rd5` = x as a `.global` address. |
| 50 | `cvta.to.global.u64 %rd6, %rd2;` | `%rd6` = y as a `.global` address. |
| 51 | `cvta.to.global.u64 %rd7, %rd3;` | `%rd7` = w as a `.global` address. |
| 52 | `cvta.to.global.u64 %rd8, %rd4;` | `%rd8` = b as a `.global` address. |
| 53 | `mul.wide.u32 %rd9, %r3, %r2;` | `%rd9` = r * cols, the full 64-bit product. |
| 54 | `shl.b64 %rd10, %rd9, 2;` | `%rd10` = 4 r cols, the byte offset of row r. |
| 55 | `add.s64 %rd11, %rd5, %rd10;` | `%rd11` = address of x[r][0]. |
| 56 | `add.s64 %rd12, %rd6, %rd10;` | `%rd12` = address of y[r][0]. |
| 57 | `mov.u32 %r6, sdata;` | `%r6` = the `.shared` address of sdata[0]. |
| 58 | `shl.b32 %r7, %r5, 2;` | `%r7` = 4 t. |
| 59 | `add.s32 %r8, %r6, %r7;` | `%r8` = address of sdata[t]. |
| 60 | `cvt.rn.f32.u32 %f2, %r2;` | `%f2` = cols as float32, rounded. Exact because cols <= 2^24. |
| 63 | `mov.f32 %f3, 0f00000000;` | `%f3` = +0.0, this thread's partial sum. |
| 64 | `mov.u32 %r9, %r5;` | `%r9` = j = t. |
| 66 | `setp.ge.u32 %p2, %r9, %r2;` | (SUM_LOOP) `%p2` = (j >= cols). A thread with t >= cols leaves at once, so its partial sum stays +0.0. |
| 67 | `@%p2 bra SUM_DONE;` | If `%p2`, continue at SUM_DONE (line 74). |
| 68 | `mul.wide.u32 %rd13, %r9, 4;` | `%rd13` = 4 j, a 64-bit value. |
| 69 | `add.s64 %rd14, %rd11, %rd13;` | `%rd14` = address of x[r][j]. |
| 70 | `ld.global.f32 %f4, [%rd14];` | Reads 4 bytes, x[r][j], into `%f4`. This is the first of three reads of the element. |
| 71 | `add.rn.f32 %f3, %f3, %f4;` | `%f3` = `%f3` + x[r][j], rounded. |
| 72 | `add.u32 %r9, %r9, %r4;` | j = j + B. |
| 73 | `bra.uni SUM_LOOP;` | Continue at SUM_LOOP (line 65). The branch is unguarded, so `.uni` holds. |
| 75 | `st.shared.f32 [%r8], %f3;` | (SUM_DONE) Writes `%f3` to sdata[t] (4 bytes, shared). |
| 76 | `bar.sync 0;` | Barrier 0. Afterwards every thread of the block has written its sdata[t]. |
| 77 | `shr.u32 %r10, %r4, 1;` | `%r10` = s = B / 2. |
| 78 | `setp.eq.u32 %p2, %r10, 0;` | `%p2` = (s == 0), which is true only for B = 1. |
| 79 | `@%p2 bra SUM_TREE_DONE;` | If `%p2`, skip the tree and continue at SUM_TREE_DONE (line 94). |
| 81 | `setp.ge.u32 %p3, %r5, %r10;` | (SUM_TREE) `%p3` = (t >= s). |
| 82 | `@%p3 bra SUM_TREE_SYNC;` | If `%p3`, continue at SUM_TREE_SYNC (line 89). These threads add nothing in this round but still reach the barrier. |
| 83 | `shl.b32 %r11, %r10, 2;` | `%r11` = 4 s. |
| 84 | `add.s32 %r12, %r8, %r11;` | `%r12` = address of sdata[t + s]. |
| 85 | `ld.shared.f32 %f5, [%r8];` | Reads sdata[t] into `%f5`. |
| 86 | `ld.shared.f32 %f6, [%r12];` | Reads sdata[t + s] into `%f6`. |
| 87 | `add.rn.f32 %f5, %f5, %f6;` | `%f5` = sdata[t] + sdata[t + s], rounded. |
| 88 | `st.shared.f32 [%r8], %f5;` | Writes `%f5` to sdata[t]. |
| 90 | `bar.sync 0;` | (SUM_TREE_SYNC) Barrier 0. All B threads execute it in every round. |
| 91 | `shr.u32 %r10, %r10, 1;` | s = s / 2. |
| 92 | `setp.ne.u32 %p2, %r10, 0;` | `%p2` = (s != 0). |
| 93 | `@%p2 bra SUM_TREE;` | If `%p2`, start the next round at SUM_TREE (line 80). |
| 95 | `ld.shared.f32 %f7, [%r6];` | (SUM_TREE_DONE) Every thread reads sdata[0], the row sum, into `%f7`. |
| 96 | `div.rn.f32 %f8, %f7, %f2;` | `%f8` = mean = row sum / cols, correctly rounded. |
| 97 | `bar.sync 0;` | Barrier 0. Every read of sdata[0] at line 95 finishes before any thread writes sdata in pass 2 (line 113). |
| 100 | `mov.f32 %f9, 0f00000000;` | `%f9` = +0.0, this thread's partial sum of squared deviations. |
| 101 | `mov.u32 %r9, %r5;` | `%r9` = j = t. |
| 103 | `setp.ge.u32 %p2, %r9, %r2;` | (VAR_LOOP) `%p2` = (j >= cols). |
| 104 | `@%p2 bra VAR_DONE;` | If `%p2`, continue at VAR_DONE (line 112). |
| 105 | `mul.wide.u32 %rd13, %r9, 4;` | `%rd13` = 4 j. |
| 106 | `add.s64 %rd14, %rd11, %rd13;` | `%rd14` = address of x[r][j]. |
| 107 | `ld.global.f32 %f4, [%rd14];` | Reads x[r][j] into `%f4`, the second read of the element. |
| 108 | `sub.rn.f32 %f10, %f4, %f8;` | `%f10` = d = x[r][j] - mean, rounded. |
| 109 | `fma.rn.f32 %f9, %f10, %f10, %f9;` | `%f9` = d * d + `%f9`, with one rounding. |
| 110 | `add.u32 %r9, %r9, %r4;` | j = j + B. |
| 111 | `bra.uni VAR_LOOP;` | Continue at VAR_LOOP (line 102). |
| 113 | `st.shared.f32 [%r8], %f9;` | (VAR_DONE) Writes `%f9` to sdata[t]. |
| 114 | `bar.sync 0;` | Barrier 0. |
| 115 | `shr.u32 %r10, %r4, 1;` | s = B / 2. |
| 116 | `setp.eq.u32 %p2, %r10, 0;` | `%p2` = (s == 0). |
| 117 | `@%p2 bra VAR_TREE_DONE;` | If `%p2`, continue at VAR_TREE_DONE (line 132). |
| 119 | `setp.ge.u32 %p3, %r5, %r10;` | (VAR_TREE) `%p3` = (t >= s). |
| 120 | `@%p3 bra VAR_TREE_SYNC;` | If `%p3`, continue at VAR_TREE_SYNC (line 127). |
| 121 | `shl.b32 %r11, %r10, 2;` | `%r11` = 4 s. |
| 122 | `add.s32 %r12, %r8, %r11;` | `%r12` = address of sdata[t + s]. |
| 123 | `ld.shared.f32 %f5, [%r8];` | Reads sdata[t] into `%f5`. |
| 124 | `ld.shared.f32 %f6, [%r12];` | Reads sdata[t + s] into `%f6`. |
| 125 | `add.rn.f32 %f5, %f5, %f6;` | `%f5` = sdata[t] + sdata[t + s], rounded. |
| 126 | `st.shared.f32 [%r8], %f5;` | Writes `%f5` to sdata[t]. |
| 128 | `bar.sync 0;` | (VAR_TREE_SYNC) Barrier 0. All B threads execute it in every round. |
| 129 | `shr.u32 %r10, %r10, 1;` | s = s / 2. |
| 130 | `setp.ne.u32 %p2, %r10, 0;` | `%p2` = (s != 0). |
| 131 | `@%p2 bra VAR_TREE;` | If `%p2`, continue at VAR_TREE (line 118). |
| 133 | `ld.shared.f32 %f11, [%r6];` | (VAR_TREE_DONE) Reads sdata[0], the sum of squared deviations, into `%f11`. No shared write follows, so no barrier is needed after this read. |
| 134 | `div.rn.f32 %f12, %f11, %f2;` | `%f12` = var = `%f11` / cols, the biased variance, correctly rounded. |
| 135 | `add.rn.f32 %f13, %f12, %f1;` | `%f13` = var + eps, rounded. |
| 136 | `sqrt.rn.f32 %f14, %f13;` | `%f14` = sqrt(var + eps), correctly rounded. |
| 137 | `div.rn.f32 %f15, 0f3F800000, %f14;` | `%f15` = rstd = 1 / `%f14`, correctly rounded. The bits `0f3F800000` are 1.0. |
| 140 | `mov.u32 %r9, %r5;` | `%r9` = j = t. |
| 142 | `setp.ge.u32 %p2, %r9, %r2;` | (OUT_LOOP) `%p2` = (j >= cols). |
| 143 | `@%p2 bra DONE;` | If `%p2`, continue at DONE (line 158). No barrier follows, so threads may leave at different times. |
| 144 | `mul.wide.u32 %rd13, %r9, 4;` | `%rd13` = 4 j. |
| 145 | `add.s64 %rd14, %rd11, %rd13;` | `%rd14` = address of x[r][j]. |
| 146 | `add.s64 %rd15, %rd12, %rd13;` | `%rd15` = address of y[r][j]. |
| 147 | `add.s64 %rd16, %rd7, %rd13;` | `%rd16` = address of w[j]. |
| 148 | `add.s64 %rd17, %rd8, %rd13;` | `%rd17` = address of b[j]. |
| 149 | `ld.global.f32 %f4, [%rd14];` | Reads x[r][j] into `%f4`, the third read of the element. |
| 150 | `ld.global.f32 %f16, [%rd16];` | Reads w[j] into `%f16`. |
| 151 | `ld.global.f32 %f17, [%rd17];` | Reads b[j] into `%f17`. |
| 152 | `sub.rn.f32 %f10, %f4, %f8;` | `%f10` = x[r][j] - mean, rounded. It is the same value as at line 108. |
| 153 | `mul.rn.f32 %f18, %f10, %f15;` | `%f18` = xhat = `%f10` * rstd, rounded. |
| 154 | `fma.rn.f32 %f19, %f18, %f16, %f17;` | `%f19` = xhat * w[j] + b[j], with one rounding. |
| 155 | `st.global.f32 [%rd15], %f19;` | Writes `%f19` to y[r][j]. |
| 156 | `add.u32 %r9, %r9, %r4;` | j = j + B. |
| 157 | `bra.uni OUT_LOOP;` | Continue at OUT_LOOP (line 141). |
| 159 | `ret;` | (DONE) The thread exits. |

Memory per row:

- **Global reads.** Each x[r][j] is read three times (lines 70, 107 and 149), and w[j] and b[j] once each.
- **Global writes.** Each y[r][j] is written once.
- **Shared memory.** Each thread writes sdata[t] once per pass (lines 75 and 113) and then takes part in log2(B) tree rounds.
- **Barriers.** Each thread executes 2 log2(B) + 3 barriers in all: one before each tree (lines 76 and 114), log2(B) in each tree, and one between the passes (line 97).

The rounding steps are the ones `harness/specs.py` replays in `layernorm_reference`, so the interpreter's output can be compared with it bit for bit.
