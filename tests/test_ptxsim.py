"""Instruction semantics and error detection of the interpreter, on small PTX snippets.

Every snippet that the interpreter runs is first assembled with ptxas when one is
available (see ptxsim/ptxas.py), so the interpreter is only ever exercised on text
that NVIDIA's assembler accepts.
"""

import numpy as np
import pytest

import ptxsim
from ptxsim import fp
from ptxsim import machine
from ptxsim.ptxas import assemble_text, find_ptxas

PTXAS = find_ptxas()
HEADER = ".version 7.0\n.target sm_52\n.address_size 64\n"


def module(text, ptxas_must_accept=True):
    """Assemble with ptxas (if present) and load into the interpreter."""
    if PTXAS is not None and ptxas_must_accept:
        rc, out = assemble_text(PTXAS, text, "sm_75")
        assert rc == 0, out
    return ptxsim.load_text(text)


def kernel(params, body, name="k"):
    return HEADER + f".visible .entry {name}({params})\n{{\n{body}\n}}\n"


def u32(words):
    return np.asarray(words, dtype=np.float32).view(np.uint32).tolist()


def test_ptxas_is_available_for_syntax_checks():
    if PTXAS is None:
        pytest.skip("no ptxas found: snippets are interpreted without the ptxas syntax check")
    assert PTXAS.is_file()


# ------------------------------------------------------------ integers
INT_BODY = """
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u32 %r1, [a];
    ld.param.u32 %r2, [b];
    mad.lo.u32 %r3, %r1, %r2, %r1;
    mul.lo.u32 %r4, %r1, %r2;
    mov.u32 %r5, 40;
    shl.b32 %r6, %r1, %r5;
    shr.u32 %r7, %r1, 4;
    and.b32 %r8, %r1, 255;
    add.u32 %r9, %r1, %r2;
    sub.u32 %r10, %r2, %r1;
    setp.lt.s32 %p1, %r1, 0;
    setp.lt.u32 %p2, %r1, 0;
    selp.b32 %r11, 1, 0, %p1;
    selp.b32 %r12, 1, 0, %p2;
    mul.wide.u32 %rd3, %r1, %r2;
    mov.u64 %rd4, EXPECTED_WIDE;
    setp.eq.u64 %p3, %rd3, %rd4;
    selp.b32 %r13, 1, 0, %p3;
    cvt.u64.u32 %rd5, %r1;
    shl.b64 %rd6, %rd5, 8;
    mov.u64 %rd7, EXPECTED_SHL64;
    setp.eq.u64 %p4, %rd6, %rd7;
    selp.b32 %r14, 1, 0, %p4;
    st.global.f32 [%rd2], %r3;
    st.global.f32 [%rd2+4], %r4;
    st.global.f32 [%rd2+8], %r6;
    st.global.f32 [%rd2+12], %r7;
    st.global.f32 [%rd2+16], %r8;
    st.global.f32 [%rd2+20], %r9;
    st.global.f32 [%rd2+24], %r10;
    st.global.f32 [%rd2+28], %r11;
    st.global.f32 [%rd2+32], %r12;
    st.global.f32 [%rd2+36], %r13;
    st.global.f32 [%rd2+40], %r14;
    ret;
"""


def test_integer_instructions():
    a, b = 0xFFFFFFF0, 0x12345
    body = INT_BODY.replace("EXPECTED_WIDE", str(a * b)).replace("EXPECTED_SHL64", str(a << 8))
    mod = module(kernel(".param .u64 out, .param .u32 a, .param .u32 b", body))
    mem = ptxsim.GlobalMemory()
    out = mem.alloc(np.zeros(11, np.float32))
    mod.launch("k", (1,), (1,), [out, np.uint32(a), np.uint32(b)], mem)
    got = u32(mem.read(out))
    m = 0xFFFFFFFF
    assert got == [(a * b + a) & m, (a * b) & m, 0, a >> 4, a & 255, (a + b) & m, (b - a) & m, 1, 0, 1, 1]


def test_special_registers_and_launch_shape():
    body = """
    .reg .b32 %r<16>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;  mov.u32 %r2, %tid.y;
    mov.u32 %r3, %ntid.x; mov.u32 %r4, %ntid.y;
    mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y;
    mov.u32 %r7, %nctaid.x; mov.u32 %r8, %nctaid.y;
    mad.lo.u32 %r9, %r6, %r7, %r5;
    mad.lo.u32 %r10, %r9, %r4, %r2;
    mad.lo.u32 %r11, %r10, %r3, %r1;
    mad.lo.u32 %r12, %r6, 1000, %r5;
    mad.lo.u32 %r12, %r12, 100, %r2;
    mad.lo.u32 %r12, %r12, 10, %r1;
    mad.lo.u32 %r13, %r8, 10, %r7;
    mad.lo.u32 %r13, %r13, 10, %r4;
    mad.lo.u32 %r13, %r13, 10, %r3;
    mul.wide.u32 %rd3, %r11, 8;
    add.s64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %r12;
    st.global.f32 [%rd4+4], %r13;
    ret;
    """
    mod = module(kernel(".param .u64 out", body))
    mem = ptxsim.GlobalMemory()
    grid, block = (3, 2), (4, 2)
    out = mem.alloc(np.zeros(2 * 3 * 2 * 4 * 2, np.float32))
    mod.launch("k", grid, block, [out], mem)
    got = u32(mem.read(out))
    want = []
    for cy in range(2):
        for cx in range(3):
            for ty in range(2):
                for tx in range(4):
                    want += [((cy * 1000 + cx) * 100 + ty) * 10 + tx, ((2 * 10 + 3) * 10 + 2) * 10 + 4]
    assert got == want


def test_loop_with_conditional_branch():
    body = """
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, 0;
    mov.u32 %r2, 1;
LOOP:
    add.u32 %r1, %r1, %r2;
    add.u32 %r2, %r2, 1;
    setp.le.u32 %p1, %r2, 10;
    @%p1 bra LOOP;
    st.global.f32 [%rd2], %r1;
    ret;
    """
    mod = module(kernel(".param .u64 out", body))
    mem = ptxsim.GlobalMemory()
    out = mem.alloc(np.zeros(1, np.float32))
    mod.launch("k", 1, 1, [out], mem)
    assert u32(mem.read(out)) == [55]


def test_negated_guard_runs_when_the_predicate_is_false():
    body = """
    .reg .pred %p<2>;
    .reg .f32 %f<3>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f3F800000;
    mov.f32 %f2, 0f40000000;
    setp.gt.f32 %p1, %f1, %f2;
    @!%p1 st.global.f32 [%rd2], %f2;
    @%p1 st.global.f32 [%rd2+4], %f2;
    ret;
    """
    mod = module(kernel(".param .u64 out", body))
    mem = ptxsim.GlobalMemory()
    out = mem.alloc(np.zeros(2, np.float32))
    mod.launch("k", 1, 1, [out], mem)
    assert mem.read(out).tolist() == [2.0, 0.0]


# -------------------------------------------------------------- floats
FLOAT_BODY = """
    .reg .pred %p<3>;
    .reg .b32 %r<6>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];
    ld.param.u64 %rd4, [out];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    mul.wide.u32 %rd5, %r4, 4;
    add.s64 %rd6, %rd1, %rd5;
    add.s64 %rd7, %rd2, %rd5;
    add.s64 %rd8, %rd3, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    add.rn.f32 %f4, %f1, %f2;
    sub.rn.f32 %f5, %f1, %f2;
    mul.rn.f32 %f6, %f1, %f2;
    div.rn.f32 %f7, %f1, %f2;
    sqrt.rn.f32 %f8, %f1;
    fma.rn.f32 %f9, %f1, %f2, %f3;
    max.f32 %f10, %f1, %f2;
    setp.lt.f32 %p1, %f1, %f2;
    selp.f32 %f11, %f1, %f2, %p1;
    cvt.rn.f32.u32 %f12, %r4;
    mul.wide.u32 %rd9, %r4, 40;
    add.s64 %rd10, %rd4, %rd9;
    st.global.f32 [%rd10], %f4;
    st.global.f32 [%rd10+4], %f5;
    st.global.f32 [%rd10+8], %f6;
    st.global.f32 [%rd10+12], %f7;
    st.global.f32 [%rd10+16], %f8;
    st.global.f32 [%rd10+20], %f9;
    st.global.f32 [%rd10+24], %f10;
    st.global.f32 [%rd10+28], %f11;
    st.global.f32 [%rd10+32], %f12;
    st.global.f32 [%rd10+36], 0f3F800000;
    ret;
"""


def test_float_instructions_are_wired_to_the_exact_arithmetic():
    from harness.specs import special_values

    s = special_values()
    a, b = np.repeat(s, len(s)), np.tile(s, len(s))
    c = np.roll(a, 7)
    n = a.size
    mod = module(kernel(".param .u64 a, .param .u64 b, .param .u64 c, .param .u64 out", FLOAT_BODY))
    mem = ptxsim.GlobalMemory()
    bufs = [mem.alloc(v) for v in (a, b, c)]
    out = mem.alloc(np.zeros(10 * n, np.float32))
    assert n % 16 == 0  # the snippet has no bounds check: launch exactly n threads
    mod.launch("k", (n // 16,), (16,), bufs + [out], mem)
    got = np.asarray(u32(mem.read(out))).reshape(n, 10)
    for i, (x, y, z) in enumerate(zip(u32(a), u32(b), u32(c))):
        want = [fp.add(x, y), fp.sub(x, y), fp.mul(x, y), fp.div(x, y), fp.sqrt(x), fp.fma(x, y, z),
                fp.max_f32(x, y), x if fp.setp_f32("lt", x, y) else y, fp.cvt_rn_f32_from_int(i), 0x3F800000]
        assert got[i].tolist() == want, i


# ------------------------------------------------------- shared memory
SHARED_BODY = """
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .f32 %f<3>;
    .reg .b64 %rd<5>;
    .shared .align 4 .f32 buf[64];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    cvt.rn.f32.u32 %f1, %r1;
    mov.u32 %r2, buf;
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r2, %r3;
    st.shared.f32 [%r4], %f1;
    BARRIER
    xor.b32 %r5, %r1, 1;
    shl.b32 %r6, %r5, 2;
    add.s32 %r7, %r2, %r6;
    ld.shared.f32 %f2, [%r7];
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f2;
    setp.eq.u32 %p1, %r1, 0;
    ld.shared.f32 %f2, [buf+4];
    @%p1 st.global.f32 [%rd2+256], %f2;
    ret;
"""


def test_shared_memory_exchange_after_a_barrier():
    mod = module(kernel(".param .u64 out", SHARED_BODY.replace("BARRIER", "bar.sync 0;")))
    mem = ptxsim.GlobalMemory()
    out = mem.alloc(np.zeros(65, np.float32))
    mod.launch("k", 1, 64, [out], mem)
    got = mem.read(out)
    assert got[:64].tolist() == [float(t ^ 1) for t in range(64)]
    assert got[64] == 1.0  # [buf+4] is buf[1]


def test_missing_barrier_is_a_data_race():
    mod = module(kernel(".param .u64 out", SHARED_BODY.replace("BARRIER", "")))
    mem = ptxsim.GlobalMemory()
    out = mem.alloc(np.zeros(65, np.float32))
    with pytest.raises((ptxsim.DataRace, ptxsim.UninitializedRead)):
        mod.launch("k", 1, 64, [out], mem)


def test_race_is_reported_even_when_sequential_order_gives_the_right_value():
    # Thread t reads buf[t - 1]. The interpreter runs thread t - 1 before thread t, so
    # the value read would be "right"; on a GPU it is not guaranteed without bar.sync.
    body = """
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<3>;
    .shared .align 4 .f32 buf[64];
    mov.u32 %r1, %tid.x;
    cvt.rn.f32.u32 %f1, %r1;
    mov.u32 %r2, buf;
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r2, %r3;
    st.shared.f32 [%r4], %f1;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra END;
    ld.shared.f32 %f2, [%r4+-4];
END:
    ret;
    """
    mod = module(kernel("", body))
    with pytest.raises(ptxsim.DataRace, match="thread 1 reads it after thread 0 wrote it"):
        mod.launch("k", 1, 64, [], ptxsim.GlobalMemory())


def test_reading_unwritten_shared_memory_is_reported():
    body = """
    .reg .f32 %f<2>;
    .reg .b64 %rd<3>;
    .shared .align 4 .f32 buf[4];
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    ld.shared.f32 %f1, [buf+8];
    st.global.f32 [%rd2], %f1;
    ret;
    """
    mod = module(kernel(".param .u64 out", body))
    mem = ptxsim.GlobalMemory()
    with pytest.raises(ptxsim.UninitializedRead):
        mod.launch("k", 1, 1, [mem.alloc(np.zeros(1, np.float32))], mem)


def test_thread_exiting_while_others_wait_at_a_barrier():
    body = """
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra END;
    bar.sync 0;
END:
    ret;
    """
    mod = module(kernel(".param .u64 out", body))
    mem = ptxsim.GlobalMemory()
    with pytest.raises(ptxsim.BarrierError):
        mod.launch("k", 1, 32, [mem.alloc(np.zeros(1, np.float32))], mem)


def test_two_threads_writing_one_global_word_is_a_data_race():
    body = """
    .reg .f32 %f<2>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f32 %f1, 0f3F800000;
    st.global.f32 [%rd2], %f1;
    ret;
    """
    mod = module(kernel(".param .u64 out", body))
    mem = ptxsim.GlobalMemory()
    with pytest.raises(ptxsim.DataRace):
        mod.launch("k", 1, 2, [mem.alloc(np.zeros(1, np.float32))], mem)


# ------------------------------------------------------ fault detection
def test_store_past_the_end_is_a_memory_fault():
    mod = module(open(machine_kernels("vec_add.ptx")).read())
    mem = ptxsim.GlobalMemory()
    a, b = mem.alloc(np.ones(10, np.float32)), mem.alloc(np.ones(10, np.float32))
    c = mem.alloc(np.zeros(9, np.float32))  # one element short
    with pytest.raises(ptxsim.MemoryFault, match="past the end"):
        mod.launch("vec_add", 1, 32, [a, b, c, np.uint32(10)], mem)


def test_misaligned_vector_access_is_a_memory_fault():
    mod = module(open(machine_kernels("vec_add_v4.ptx")).read())
    mem = ptxsim.GlobalMemory()
    bufs = [mem.alloc(np.ones(12, np.float32)) for _ in range(3)]
    shifted = [ptxsim.Buffer(x.addr + 4, x.nbytes - 4, x.dtype, (11,)) for x in bufs]
    with pytest.raises(ptxsim.MemoryFault, match="not aligned to 16"):
        mod.launch("vec_add_v4", 1, 32, shifted + [np.uint32(8)], mem)


def test_uninitialized_register_read_is_reported():
    body = """
    .reg .f32 %f<3>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    add.rn.f32 %f2, %f1, %f1;
    st.global.f32 [%rd2], %f2;
    ret;
    """
    mod = module(kernel(".param .u64 out", body))
    mem = ptxsim.GlobalMemory()
    with pytest.raises(ptxsim.UninitializedRead, match="%f1"):
        mod.launch("k", 1, 1, [mem.alloc(np.zeros(1, np.float32))], mem)


def test_runaway_loop_is_stopped(monkeypatch):
    monkeypatch.setattr(machine, "MAX_STEPS", 1000)
    body = """
LOOP:
    bra.uni LOOP;
    """
    mod = module(kernel("", body))
    with pytest.raises(ptxsim.PtxSimError, match="ran 1000 steps"):
        mod.launch("k", 1, 1, [], ptxsim.GlobalMemory())


# ------------------------------------------------ refusing unknown input
@pytest.mark.parametrize("line", [
    "add.f32 %f2, %f1, %f1;",  # no rounding modifier: ptxas may contract it into an fma
    "rsqrt.approx.f32 %f2, %f1;",  # approximate: no exact model
    "mul.hi.u32 %r1, %r1, %r1;",  # valid PTX outside the modelled subset
    "max.f32 %f2, %f1, 0.1;",  # decimal literal that is not exactly a float32
])
def test_valid_but_unmodelled_instructions_are_refused_at_load(line):
    body = f"""
    .reg .f32 %f<3>;
    .reg .b32 %r<2>;
    mov.f32 %f1, 0f3F800000;
    mov.u32 %r1, 3;
    {line}
    ret;
    """
    text = kernel("", body)
    with pytest.raises(ptxsim.UnsupportedInstruction):
        module(text)  # ptxas accepts the text; the interpreter refuses it


def test_undefined_label_is_a_syntax_error():
    text = kernel("", "    bra.uni NOWHERE;\n    ret;")
    if PTXAS is not None:
        rc, _ = assemble_text(PTXAS, text, "sm_75")
        assert rc != 0  # ptxas rejects it too
    with pytest.raises(ptxsim.PtxSyntaxError):
        ptxsim.load_text(text)


@pytest.mark.parametrize("args,match", [
    ([5], "numpy.uint32"),  # a Python int would be passed as 8 bytes by CuPy
    ([np.int64(5)], "numpy.uint32"),
    ([], "declares 1 parameters"),
])
def test_launch_arguments_must_match_the_parameter_types(args, match):
    mod = module(kernel(".param .u32 n", "    ret;"))
    with pytest.raises(ptxsim.LaunchError, match=match):
        mod.launch("k", 1, 1, args, ptxsim.GlobalMemory())


def test_block_larger_than_1024_threads_is_refused():
    mod = module(kernel("", "    ret;"))
    with pytest.raises(ptxsim.LaunchError):
        mod.launch("k", 1, (1025,), [], ptxsim.GlobalMemory())


def machine_kernels(name):
    from harness.specs import KERNEL_DIR

    return KERNEL_DIR / name
