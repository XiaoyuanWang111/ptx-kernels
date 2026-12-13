"""Running parsed PTX kernels: memory, threads, barriers and instruction semantics.

Model, kept to what the kernels in this repository need:
- .reg: per-thread registers holding raw bit patterns; reading a register that
  has not been written raises UninitializedRead.
- .param: the launch arguments, type-checked against the declarations.
- .global: byte-addressed allocations made through GlobalMemory, separated by
  unmapped gaps; every access must lie inside one allocation and be naturally
  aligned (4 bytes for .f32, 16 bytes for .v4.f32), otherwise MemoryFault.
- .shared: one zero-initialised-as-"unwritten" array per block; reading bytes no
  thread has written raises UninitializedRead.
- Threads of a block run one after another as coroutines; each runs until it
  exits or reaches bar.sync, and a barrier is released when every live thread of
  the block waits at it. A thread that exits while others wait is a BarrierError:
  the kernels here never do that, and ptxsim reports it instead of modelling it.
- Data races: two different threads touching the same 4-byte word, at least one
  writing, between two barriers (.shared) or anywhere in the launch (.global,
  which these kernels never use for communication between threads), raise DataRace.
- Unsupported opcodes, modifiers or operand forms raise UnsupportedInstruction
  when the module is loaded; nothing is skipped.
"""

import struct

import numpy as np

from . import fp
from .errors import (BarrierError, DataRace, LaunchError, MemoryFault, PtxSimError,
                     PtxSyntaxError, UninitializedRead, UnsupportedInstruction)
from .parser import REG_WIDTH, parse, parse_file

GLOBAL_BASE = 0x7F00_0000_0000
GLOBAL_ALIGN = 256
GLOBAL_GAP = 1 << 16  # unmapped bytes after every allocation
SHARED_BASE = 0x400  # .shared variables start here, so address 0 is never valid
MAX_STEPS = 20_000_000  # per thread; guards against a loop that never ends
EXIT = -1
_BARRIER = -2  # a barrier with id k is returned as _BARRIER - k
_MULTI = -1  # "read by more than one thread"

_SREG = {f"%{name}.{c}" for name in ("tid", "ntid", "ctaid", "nctaid") for c in "xyz"}
_INT_TYPES = {".u32": (32, False), ".s32": (32, True), ".b32": (32, False),
              ".u64": (64, False), ".s64": (64, True), ".b64": (64, False)}
_MASK = {32: 0xFFFFFFFF, 64: 0xFFFFFFFFFFFFFFFF}
_F32_BINARY = {"add": fp.add, "sub": fp.sub, "mul": fp.mul, "div": fp.div}
_CMP = ("eq", "ne", "lt", "le", "gt", "ge")


def _signed(v, width):
    return v - (1 << width) if v >> (width - 1) else v


class Buffer:
    """A global-memory allocation: device address, size, and the host array's dtype/shape."""

    def __init__(self, addr, nbytes, dtype, shape):
        self.addr, self.nbytes, self.dtype, self.shape = addr, nbytes, dtype, shape

    def __repr__(self):
        return f"Buffer(0x{self.addr:x}, {self.nbytes} bytes)"


class GlobalMemory:
    def __init__(self):
        self._allocs = []  # (base, bytearray)
        self._next = GLOBAL_BASE

    def alloc(self, array):
        """Copy a host array into a new allocation; returns its Buffer."""
        a = np.ascontiguousarray(array)
        data = bytearray(a.tobytes())
        base = self._next
        self._next = base + -(-len(data) // GLOBAL_ALIGN) * GLOBAL_ALIGN + GLOBAL_GAP
        self._allocs.append((base, data))
        return Buffer(base, len(data), a.dtype, a.shape)

    def read(self, buf):
        """Copy an allocation back to a host array of its original dtype and shape."""
        for base, data in self._allocs:
            if base == buf.addr:
                return np.frombuffer(bytes(data), dtype=buf.dtype).reshape(buf.shape).copy()
        raise KeyError(buf)

    def locate(self, addr, size):
        if addr % size:
            raise MemoryFault(f"global address 0x{addr:x} is not aligned to {size} bytes")
        for base, data in self._allocs:
            if base <= addr and addr + size <= base + len(data):
                return data, addr - base
        near = ""
        for base, data in self._allocs:
            end = base + len(data)
            if base - GLOBAL_GAP <= addr < base:
                near = f" ({base - addr} bytes before the allocation at 0x{base:x})"
            elif end <= addr < end + GLOBAL_GAP:
                near = f" ({addr - end} bytes past the end of the allocation at 0x{base:x}, size {len(data)})"
        raise MemoryFault(f"global access of {size} bytes at 0x{addr:x} is outside every allocation{near}")


class _Launch:
    """State shared by all threads of one launch."""

    def __init__(self, memory, params, grid, block):
        self.mem, self.params, self.grid, self.block = memory, params, grid, block
        self.writer, self.reader = {}, {}  # global word address -> thread id

    def access(self, t, addr, nwords, write):
        for k in range(nwords):
            _track(self.writer, self.reader, addr + 4 * k, t.linear, write, "global")


class _Block:
    def __init__(self, size):
        self.data = bytearray(size)
        self.init = bytearray(size)  # 1 where some thread has written the byte
        self.writer, self.reader = {}, {}

    def locate(self, addr, size):
        off = addr - SHARED_BASE
        if addr % size:
            raise MemoryFault(f"shared address 0x{addr:x} is not aligned to {size} bytes")
        if off < 0 or off + size > len(self.data):
            raise MemoryFault(f"shared access of {size} bytes at 0x{addr:x} is outside the "
                              f".shared window [0x{SHARED_BASE:x}, 0x{SHARED_BASE + len(self.data):x})")
        return off


def _track(writer, reader, word, tid, write, space):
    w = writer.get(word, tid)
    if w != tid:
        raise DataRace(f"{space} word 0x{word:x}: thread {tid} {'writes' if write else 'reads'} "
                       f"it after thread {w} wrote it, with no barrier in between")
    if write:
        r = reader.get(word, tid)
        if r != tid:
            other = "several threads" if r == _MULTI else f"thread {r}"
            raise DataRace(f"{space} word 0x{word:x}: thread {tid} writes it after {other} read it, "
                           "with no barrier in between")
        writer[word] = tid
    else:
        r = reader.get(word)
        if r is None:
            reader[word] = tid
        elif r != tid:
            reader[word] = _MULTI


class _Thread:
    __slots__ = ("regs", "tid", "ctaid", "linear", "launch", "block", "sreg")

    def __init__(self, tid, ctaid, linear, launch, block):
        self.regs = {}
        self.tid, self.ctaid, self.linear, self.launch, self.block = tid, ctaid, linear, launch, block
        g, b = launch.grid, launch.block
        self.sreg = {}
        for k, c in enumerate("xyz"):
            self.sreg[f"%tid.{c}"] = tid[k]
            self.sreg[f"%ntid.{c}"] = b[k]
            self.sreg[f"%ctaid.{c}"] = ctaid[k]
            self.sreg[f"%nctaid.{c}"] = g[k]


class Kernel:
    """One compiled .entry. Created by Module; call Module.launch to run it."""

    def __init__(self, module, entry):
        self.module, self.entry = module, entry
        self.path = module.path
        self.shared_layout, self.shared_size = self._layout_shared()
        self.code = [self._compile(ins) for ins in entry.instrs]

    # ------------------------------------------------------------ helpers
    def _layout_shared(self):
        layout, off = {}, 0
        for name, (stype, align, count) in self.entry.shared.items():
            size = 4 if stype in (".f32", ".u32", ".s32", ".b32") else 8
            off = -(-off // align) * align
            layout[name] = SHARED_BASE + off
            off += size * count
        return layout, off

    def _unsupported(self, ins, why):
        e = UnsupportedInstruction(f"`{ins.text}`: {why}")
        e.where = f"{self.path}:{ins.line}"
        return e

    def _reg(self, ins, op, width=None, types=None):
        if op[0] != "reg" or op[1] in _SREG:
            raise self._unsupported(ins, f"expected a register operand, found {op[1]!r}")
        rtype = self.entry.regs.get(op[1])
        if rtype is None:
            e = PtxSyntaxError(f"`{ins.text}`: register {op[1]} is not declared")
            e.where = f"{self.path}:{ins.line}"
            raise e
        if width is not None and REG_WIDTH[rtype] != width:
            raise self._unsupported(ins, f"{op[1]} is a {rtype} register; this operand needs {width} bits")
        if types is not None and rtype not in types:
            raise self._unsupported(ins, f"{op[1]} is a {rtype} register; expected one of {sorted(types)}")
        return op[1]

    def _src(self, ins, op, width, is_float=False):
        """A source operand as a function of the thread returning raw bits."""
        kind = op[0]
        if kind == "reg":
            name = self._reg(ins, op, width)

            def read(t, name=name):
                try:
                    return t.regs[name]
                except KeyError:
                    raise UninitializedRead(f"register {name} is read before it is written") from None
            return read
        if kind == "int" and not is_float:
            v = op[1] & _MASK[width]
            return lambda t: v
        if kind == "f32" and is_float and width == 32:
            v = op[1]
            return lambda t: v
        if kind == "float" and is_float and width == 32:
            v = fp.exact_from_double(op[1])
            if v is None:
                raise self._unsupported(ins, f"decimal literal {op[1]!r} is not exactly a float32; "
                                             "write it as a 0f hex literal")
            return lambda t: v
        raise self._unsupported(ins, f"operand {op[1]!r} of this kind is not supported here")

    def _pred(self, ins, op):
        name = self._reg(ins, op, types={".pred"})

        def read(t, name=name):
            try:
                return t.regs[name]
            except KeyError:
                raise UninitializedRead(f"predicate {name} is read before it is written") from None
        return read

    def _addr(self, ins, op, space):
        """Address operand -> function of the thread returning the byte address."""
        if op[0] != "addr":
            raise self._unsupported(ins, "expected an address operand [reg+offset]")
        base, off = op[1], op[2]
        if base.startswith("%"):
            width = 32 if space == "shared" else 64
            rd = self._src(ins, ("reg", base), width)
            return lambda t: rd(t) + off
        if space == "shared" and base in self.shared_layout:
            a = self.shared_layout[base] + off
            return lambda t: a
        raise self._unsupported(ins, f"address base {base!r} is not a register or a .shared variable")

    # ------------------------------------------------------- compilation
    def _compile(self, ins):
        fn = self._compile_op(ins)
        if ins.guard is None:
            return fn, ins
        p = self._pred(ins, ("reg", ins.guard[0]))
        neg = ins.guard[1]

        def guarded(t):
            if p(t) != neg:
                return fn(t)
            return None
        return guarded, ins

    def _compile_op(self, ins):
        op, ops = ins.opcode, ins.operands
        parts = op.split(".")
        base, mods = parts[0], parts[1:]
        n = len(ops)

        def need(k):
            if n != k:
                raise self._unsupported(ins, f"expected {k} operands, found {n}")

        def dst(o, width=None, types=None):
            return self._reg(ins, o, width, types)

        # control flow ----------------------------------------------------
        if op in ("bra", "bra.uni"):
            need(1)
            if ops[0][0] != "sym":
                raise self._unsupported(ins, "branch target must be a label")
            target = self.entry.labels[ops[0][1]]
            return lambda t: target
        if op == "ret":
            need(0)
            return lambda t: EXIT
        if op == "bar.sync":
            need(1)
            if ops[0][0] != "int":
                raise self._unsupported(ins, "only an immediate barrier id is supported")
            code = _BARRIER - ops[0][1]
            return lambda t: code

        # memory ----------------------------------------------------------
        if base in ("ld", "st"):
            return self._compile_mem(ins, base, mods)

        # moves and conversions -------------------------------------------
        if base == "mov":
            need(2)
            if op in ("mov.u32", "mov.b32", "mov.s32"):
                d = dst(ops[0], 32)
                src = ops[1]
                if src[0] == "reg" and src[1] in _SREG:
                    s = src[1]

                    def f(t):
                        t.regs[d] = t.sreg[s]
                    return f
                if src[0] == "sym":
                    if src[1] not in self.shared_layout:
                        raise self._unsupported(ins, f"{src[1]} is not a .shared variable")
                    a = self.shared_layout[src[1]]

                    def f(t):
                        t.regs[d] = a
                    return f
                s = self._src(ins, src, 32)
            elif op == "mov.f32":
                d = dst(ops[0], 32)
                s = self._src(ins, ops[1], 32, is_float=True)
            elif op in ("mov.u64", "mov.b64", "mov.s64"):
                d = dst(ops[0], 64)
                s = self._src(ins, ops[1], 64)
            else:
                raise self._unsupported(ins, "unsupported mov type")

            def f(t):
                t.regs[d] = s(t)
            return f
        if op == "cvta.to.global.u64":
            need(2)
            d, s = dst(ops[0], 64), self._src(ins, ops[1], 64)

            def f(t):  # generic and global addresses coincide in this model
                t.regs[d] = s(t)
            return f
        if op == "cvt.u64.u32":
            need(2)
            d, s = dst(ops[0], 64), self._src(ins, ops[1], 32)

            def f(t):
                t.regs[d] = s(t)
            return f
        if op in ("cvt.rn.f32.u32", "cvt.rn.f32.s32"):
            need(2)
            d, s = dst(ops[0], 32), self._src(ins, ops[1], 32)
            signed = op.endswith("s32")

            def f(t):
                v = s(t)
                t.regs[d] = fp.cvt_rn_f32_from_int(_signed(v, 32) if signed else v)
            return f

        # float32 arithmetic ----------------------------------------------
        if mods and mods[-1] == "f32" and base in ("add", "sub", "mul", "div", "fma", "sqrt", "max"):
            return self._compile_f32(ins, base, mods)

        # integer arithmetic ----------------------------------------------
        if base in ("add", "sub") and len(mods) == 1 and "." + mods[0] in _INT_TYPES:
            need(3)
            width, _ = _INT_TYPES["." + mods[0]]
            d = dst(ops[0], width)
            a, b = self._src(ins, ops[1], width), self._src(ins, ops[2], width)
            m = _MASK[width]
            if base == "add":
                def f(t):
                    t.regs[d] = (a(t) + b(t)) & m
            else:
                def f(t):
                    t.regs[d] = (a(t) - b(t)) & m
            return f
        if op in ("mul.lo.u32", "mul.lo.s32"):
            need(3)
            d = dst(ops[0], 32)
            a, b = self._src(ins, ops[1], 32), self._src(ins, ops[2], 32)

            def f(t):
                t.regs[d] = (a(t) * b(t)) & 0xFFFFFFFF
            return f
        if op in ("mul.wide.u32", "mul.wide.s32"):
            need(3)
            d = dst(ops[0], 64)
            a, b = self._src(ins, ops[1], 32), self._src(ins, ops[2], 32)
            signed = op.endswith("s32")

            def f(t):
                x, y = a(t), b(t)
                if signed:
                    x, y = _signed(x, 32), _signed(y, 32)
                t.regs[d] = (x * y) & _MASK[64]
            return f
        if op in ("mad.lo.u32", "mad.lo.s32"):
            need(4)
            d = dst(ops[0], 32)
            a, b, c = (self._src(ins, o, 32) for o in ops[1:])

            def f(t):
                t.regs[d] = (a(t) * b(t) + c(t)) & 0xFFFFFFFF
            return f
        if op in ("shl.b32", "shl.b64", "shr.u32", "shr.u64", "shr.b32", "shr.b64"):
            need(3)
            width = 64 if op.endswith("64") else 32
            d = dst(ops[0], width)
            a, b = self._src(ins, ops[1], width), self._src(ins, ops[2], 32)
            m = _MASK[width]
            left = base == "shl"

            def f(t):
                k = min(b(t), width)  # the ISA clamps shift amounts to the register width
                t.regs[d] = ((a(t) << k) & m) if left else (a(t) >> k)
            return f
        if op in ("and.b32", "or.b32", "xor.b32", "and.b64", "or.b64", "xor.b64"):
            need(3)
            width = 64 if op.endswith("64") else 32
            d = dst(ops[0], width)
            a, b = self._src(ins, ops[1], width), self._src(ins, ops[2], width)
            fn = {"and": lambda x, y: x & y, "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y}[base]

            def f(t):
                t.regs[d] = fn(a(t), b(t))
            return f

        # comparisons and selection ---------------------------------------
        if base == "setp" and len(mods) == 2 and mods[0] in _CMP:
            need(3)
            cmp, typ = mods[0], "." + mods[1]
            d = dst(ops[0], types={".pred"})
            if typ == ".f32":
                a, b = self._src(ins, ops[1], 32, True), self._src(ins, ops[2], 32, True)

                def f(t):
                    t.regs[d] = fp.setp_f32(cmp, a(t), b(t))
                return f
            if typ not in _INT_TYPES or typ.startswith(".b"):
                raise self._unsupported(ins, f"setp type {typ} is not supported")
            width, signed = _INT_TYPES[typ]
            a, b = self._src(ins, ops[1], width), self._src(ins, ops[2], width)
            py = {"eq": lambda x, y: x == y, "ne": lambda x, y: x != y, "lt": lambda x, y: x < y,
                  "le": lambda x, y: x <= y, "gt": lambda x, y: x > y, "ge": lambda x, y: x >= y}[cmp]

            def f(t):
                x, y = a(t), b(t)
                if signed:
                    x, y = _signed(x, width), _signed(y, width)
                t.regs[d] = py(x, y)
            return f
        if op in ("selp.f32", "selp.b32", "selp.u32", "selp.s32"):
            need(4)
            is_f = op == "selp.f32"
            d = dst(ops[0], 32)
            a, b = self._src(ins, ops[1], 32, is_f), self._src(ins, ops[2], 32, is_f)
            p = self._pred(ins, ops[3])

            def f(t):  # a bit-for-bit move of the chosen operand
                t.regs[d] = a(t) if p(t) else b(t)
            return f

        raise self._unsupported(ins, f"opcode {op} is not modelled by this interpreter")

    def _compile_f32(self, ins, base, mods):
        op, ops = ins.opcode, ins.operands
        middle = mods[:-1]
        if base == "max":
            if middle:
                raise self._unsupported(ins, "max.f32 modifiers (.ftz, .NaN, ...) are not supported")
            fn, arity = fp.max_f32, 2
        else:
            if middle != ["rn"]:
                hint = (" Without .rn, ptxas may contract add/sub/mul into fma, so the result "
                        "is not defined by the text alone; write the .rn form." if not middle else "")
                raise self._unsupported(ins, f"{base}.f32 is supported only as {base}.rn.f32.{hint}")
            if base == "fma":
                fn, arity = fp.fma, 3
            elif base == "sqrt":
                fn, arity = fp.sqrt, 1
            else:
                fn, arity = _F32_BINARY[base], 2
        if len(ops) != arity + 1:
            raise self._unsupported(ins, f"expected {arity + 1} operands")
        d = self._reg(ins, ops[0], 32)
        srcs = [self._src(ins, o, 32, is_float=True) for o in ops[1:]]
        if arity == 1:
            (a,) = srcs

            def f(t):
                t.regs[d] = fn(a(t))
        elif arity == 2:
            a, b = srcs

            def f(t):
                t.regs[d] = fn(a(t), b(t))
        else:
            a, b, c = srcs

            def f(t):
                t.regs[d] = fn(a(t), b(t), c(t))
        return f

    def _compile_mem(self, ins, base, mods):
        ops = ins.operands
        space = mods[0] if mods else None
        if base == "ld" and space == "param":
            if len(mods) != 2 or len(ops) != 2 or ops[1][0] != "addr" or ops[1][2] != 0:
                raise self._unsupported(ins, "expected ld.param.TYPE reg, [param]")
            ptype = "." + mods[1]
            name = ops[1][1]
            decl = dict((n, ty) for ty, n in self.entry.params).get(name)
            if decl is None:
                raise self._unsupported(ins, f"{name} is not a parameter of {self.entry.name}")
            if decl != ptype:
                raise self._unsupported(ins, f"{name} is declared {decl}; read it with ld.param{decl}")
            d = self._reg(ins, ops[0], 64 if ptype == ".u64" else 32)

            def f(t):
                t.regs[d] = t.launch.params[name]
            return f
        if space not in ("global", "shared"):
            raise self._unsupported(ins, f"state space .{space} is not modelled")
        vec = mods[1:-1]
        if mods[-1] != "f32" or vec not in ([], ["v4"]):
            raise self._unsupported(ins, "only .f32 and .v4.f32 loads and stores are modelled")
        nwords = 4 if vec == ["v4"] else 1
        if nwords == 4 and space != "global":
            raise self._unsupported(ins, "vector access is modelled for .global only")
        if len(ops) != 2:
            raise self._unsupported(ins, "expected two operands")
        if base == "ld":
            data_op, addr = ops[0], self._addr(ins, ops[1], space)
        else:
            addr, data_op = self._addr(ins, ops[0], space), ops[1]
        if nwords == 4:
            if data_op[0] != "vec" or len(data_op[1]) != 4:
                raise self._unsupported(ins, "a .v4 access needs a {a, b, c, d} register list")
            regs = [("reg", r) for r in data_op[1]]
        else:
            regs = [data_op]
        size = 4 * nwords
        fmt = struct.Struct(f"<{nwords}I")

        if base == "ld":
            names = [self._reg(ins, r, 32) for r in regs]
            if space == "global":
                def f(t):
                    a = addr(t)
                    data, off = t.launch.mem.locate(a, size)
                    t.launch.access(t, a, nwords, False)
                    for name, v in zip(names, fmt.unpack_from(data, off)):
                        t.regs[name] = v
            else:
                def f(t):
                    a = addr(t)
                    blk = t.block
                    off = blk.locate(a, size)
                    if not all(blk.init[off:off + size]):
                        raise UninitializedRead(f".shared bytes at 0x{a:x} are read before any thread wrote them")
                    _track(blk.writer, blk.reader, a, t.linear, False, "shared")
                    t.regs[names[0]] = fmt.unpack_from(blk.data, off)[0]
            return f

        srcs = [self._src(ins, r, 32, is_float=True) for r in regs]
        if space == "global":
            def f(t):
                a = addr(t)
                vals = [s(t) for s in srcs]
                data, off = t.launch.mem.locate(a, size)
                t.launch.access(t, a, nwords, True)
                fmt.pack_into(data, off, *vals)
        else:
            def f(t):
                a = addr(t)
                v = srcs[0](t)
                blk = t.block
                off = blk.locate(a, size)
                _track(blk.writer, blk.reader, a, t.linear, True, "shared")
                fmt.pack_into(blk.data, off, v)
                blk.init[off:off + size] = b"\x01" * size
        return f

    # ----------------------------------------------------------- running
    def _bind(self, args):
        params = self.entry.params
        if len(args) != len(params):
            raise LaunchError(f"{self.entry.name} declares {len(params)} parameters, got {len(args)} arguments")
        out = {}
        for (ptype, name), a in zip(params, args):
            if ptype == ".u64":
                if not isinstance(a, Buffer):
                    raise LaunchError(f"parameter {name} is .u64 (a pointer); pass a Buffer, got {type(a).__name__}")
                out[name] = a.addr
            elif ptype == ".u32":
                if not isinstance(a, np.uint32):
                    raise LaunchError(f"parameter {name} is .u32; pass numpy.uint32, got {type(a).__name__}")
                out[name] = int(a)
            elif ptype == ".s32":
                if not isinstance(a, np.int32):
                    raise LaunchError(f"parameter {name} is .s32; pass numpy.int32, got {type(a).__name__}")
                out[name] = int(a) & 0xFFFFFFFF
            elif ptype == ".f32":
                if not isinstance(a, np.float32):
                    raise LaunchError(f"parameter {name} is .f32; pass numpy.float32, got {type(a).__name__}")
                out[name] = int(np.array(a, dtype=np.float32).view(np.uint32))
        return out

    def launch(self, grid, block, args, memory):
        grid, block = _dim3(grid, "grid"), _dim3(block, "block")
        if block[0] * block[1] * block[2] > 1024 or block[0] > 1024 or block[1] > 1024 or block[2] > 64:
            raise LaunchError(f"block {block} exceeds the CUDA limits (1024 threads, z <= 64)")
        state = _Launch(memory, self._bind(args), grid, block)
        nthreads = block[0] * block[1] * block[2]
        for cz in range(grid[2]):
            for cy in range(grid[1]):
                for cx in range(grid[0]):
                    linear_block = (cz * grid[1] + cy) * grid[0] + cx
                    self._run_block(state, (cx, cy, cz), linear_block * nthreads)

    def _run_block(self, state, ctaid, first_id):
        blk = _Block(self.shared_size)
        bx, by, bz = state.block
        gens = []
        for tz in range(bz):
            for ty in range(by):
                for tx in range(bx):
                    t = _Thread((tx, ty, tz), ctaid, first_id + len(gens), state, blk)
                    gens.append(self._run_thread(t))
        live = gens
        while live:
            waiting, barrier_ids, exited = [], set(), 0
            for g in live:
                try:
                    barrier_ids.add(next(g))
                    waiting.append(g)
                except StopIteration:
                    exited += 1
            if not waiting:
                return
            if exited:
                raise BarrierError(f"block {ctaid}: {exited} thread(s) exited while {len(waiting)} "
                                   f"wait at bar.sync {sorted(barrier_ids)}")
            if len(barrier_ids) > 1:
                raise BarrierError(f"block {ctaid}: threads wait at different barriers {sorted(barrier_ids)}")
            blk.writer.clear()  # the barrier orders everything before it
            blk.reader.clear()
            live = waiting

    def _run_thread(self, t):
        code, n, pc, steps = self.code, len(self.code), 0, 0
        while pc < n:
            fn, ins = code[pc]
            try:
                r = fn(t)
            except PtxSimError as e:
                if e.where is None:
                    e.where = f"{self.path}:{ins.line} `{ins.text}` (block {t.ctaid}, thread {t.tid})"
                raise
            steps += 1
            if steps > MAX_STEPS:
                raise PtxSimError(f"{self.path}: thread {t.tid} of block {t.ctaid} ran {MAX_STEPS} steps")
            if r is None:
                pc += 1
            elif r >= 0:
                pc = r
            elif r == EXIT:
                return
            else:
                yield _BARRIER - r
                pc += 1


def _dim3(v, what):
    v = tuple(int(x) for x in (v if isinstance(v, (tuple, list)) else (v,)))
    if not 1 <= len(v) <= 3:
        raise LaunchError(f"{what} must have 1 to 3 dimensions")
    v = v + (1,) * (3 - len(v))
    if min(v) < 1:
        raise LaunchError(f"every {what} dimension must be at least 1, got {v}")
    return v


class Module:
    """A parsed and compiled PTX module. Every kernel is compiled at load time, so an
    unsupported instruction is reported before anything runs."""

    def __init__(self, parsed):
        self.path = parsed.path
        self.parsed = parsed
        self.kernels = {name: Kernel(self, e) for name, e in parsed.entries.items()}

    def launch(self, entry, grid, block, args, memory):
        if entry not in self.kernels:
            raise LaunchError(f"{self.path} has no .entry named {entry!r}")
        self.kernels[entry].launch(grid, block, args, memory)


def load(path):
    """Parse and compile a .ptx file."""
    return Module(parse_file(path))


def load_text(text, name="<ptx>"):
    return Module(parse(text, name))
