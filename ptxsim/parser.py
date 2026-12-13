"""Parser for the PTX subset used by the kernels in this repository.

Accepted module structure: .version, .target, .address_size, and one or more
`[.visible] .entry name(.param .TYPE name, ...) { ... }` kernels. Inside a
kernel: `.reg` and `.shared` declarations, labels, and instructions with an
optional `@%p` / `@!%p` guard. Anything else raises PtxSyntaxError with the
file and line. Whether an instruction is supported is decided later, in
machine.py, when the kernel is compiled.
"""

import re
from dataclasses import dataclass, field

from .errors import PtxSyntaxError

_TOKEN = re.compile(
    r"""
    (?P<ws>[ \t\r]+)
  | (?P<nl>\n)
  | (?P<f32>0[fF][0-9a-fA-F]{8}(?![\w$]))
  | (?P<f64>0[dD][0-9a-fA-F]{16}(?![\w$]))
  | (?P<float>[0-9]+\.[0-9]*(?:[eE][+-]?[0-9]+)?)
  | (?P<int>0[xX][0-9a-fA-F]+U?|[0-9]+U?)
  | (?P<ident>[%$.A-Za-z_][\w$.]*)
  | (?P<punct>[(){}\[\],;:@!+\-<>])
    """,
    re.VERBOSE,
)

REG_WIDTH = {
    ".pred": 1,
    ".b32": 32, ".u32": 32, ".s32": 32, ".f32": 32,
    ".b64": 64, ".u64": 64, ".s64": 64, ".f64": 64,
}
SCALAR_SIZE = {".b32": 4, ".u32": 4, ".s32": 4, ".f32": 4, ".b64": 8, ".u64": 8, ".s64": 8, ".f64": 8}


@dataclass
class Tok:
    kind: str
    text: str
    line: int


@dataclass
class Instr:
    line: int
    guard: object  # None or (register name, negated)
    opcode: str
    operands: list  # parsed operands, see _operand()
    text: str  # the statement as written (normalised whitespace)


@dataclass
class Entry:
    name: str
    params: list  # [(type, name)]
    regs: dict = field(default_factory=dict)  # name -> type
    shared: dict = field(default_factory=dict)  # name -> (type, align, count)
    instrs: list = field(default_factory=list)
    labels: dict = field(default_factory=dict)  # label -> instruction index
    line: int = 0


@dataclass
class Module:
    path: str
    version: str = None
    target: list = None
    address_size: int = None
    entries: dict = field(default_factory=dict)


def strip_comments(text):
    """Remove // and /* */ comments, keeping every newline so line numbers hold."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def tokenize(text, path="<ptx>"):
    toks, line, pos = [], 1, 0
    text = strip_comments(text)
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise PtxSyntaxError(f"{path}:{line}: unexpected character {text[pos]!r}")
        kind = m.lastgroup
        if kind == "nl":
            line += 1
        elif kind != "ws":
            toks.append(Tok(kind, m.group(0), line))
        pos = m.end()
    return toks


class _Parser:
    def __init__(self, toks, path):
        self.toks, self.i, self.path = toks, 0, path

    def peek(self, k=0):
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else Tok("eof", "", self.toks[-1].line if self.toks else 0)

    def take(self, text=None, kind=None):
        t = self.peek()
        if (text is not None and t.text != text) or (kind is not None and t.kind != kind):
            want = text if text is not None else kind
            self.fail(t, f"expected {want!r}, found {t.text or 'end of file'!r}")
        self.i += 1
        return t

    def fail(self, tok, msg):
        raise PtxSyntaxError(f"{self.path}:{tok.line}: {msg}")

    # module level -------------------------------------------------------
    def module(self):
        mod = Module(self.path)
        while self.peek().kind != "eof":
            t = self.peek()
            if t.text == ".version":
                self.take()
                mod.version = self.take(kind="float").text
            elif t.text == ".target":
                self.take()
                mod.target = [self.take(kind="ident").text]
                while self.peek().text == ",":
                    self.take()
                    mod.target.append(self.take(kind="ident").text)
            elif t.text == ".address_size":
                self.take()
                mod.address_size = int(self.take(kind="int").text)
            elif t.text in (".visible", ".entry"):
                e = self.entry()
                mod.entries[e.name] = e
            else:
                self.fail(t, f"unsupported module-level statement {t.text!r}")
        if mod.version is None or mod.target is None:
            raise PtxSyntaxError(f"{self.path}: missing .version or .target")
        if mod.address_size != 64:
            raise PtxSyntaxError(f"{self.path}: only .address_size 64 is supported")
        return mod

    def entry(self):
        if self.peek().text == ".visible":
            self.take()
        start = self.take(".entry")
        name = self.take(kind="ident").text
        e = Entry(name, [], line=start.line)
        self.take("(")
        while self.peek().text != ")":
            self.take(".param")
            ptype = self.take(kind="ident").text
            if ptype not in (".u64", ".u32", ".s32", ".f32"):
                self.fail(self.peek(-1), f"unsupported parameter type {ptype}")
            e.params.append((ptype, self.take(kind="ident").text))
            if self.peek().text == ",":
                self.take()
        self.take(")")
        if self.peek().text != "{":
            self.fail(self.peek(), f"unsupported kernel directive {self.peek().text!r}")
        self.take("{")
        while self.peek().text != "}":
            self.statement(e)
        self.take("}")
        for ins in e.instrs:  # every branch target must exist
            if ins.opcode.startswith("bra") and ins.operands[0][1] not in e.labels:
                raise PtxSyntaxError(f"{self.path}:{ins.line}: undefined label {ins.operands[0][1]}")
        return e

    # statements ---------------------------------------------------------
    def statement(self, e):
        t = self.peek()
        if t.text == ".reg":
            self.take()
            rtype = self.take(kind="ident").text
            if rtype not in REG_WIDTH:
                self.fail(t, f"unsupported register type {rtype}")
            while True:
                name = self.take(kind="ident").text
                if self.peek().text == "<":  # %r<6> declares %r0 .. %r5
                    self.take("<")
                    count = int(self.take(kind="int").text)
                    self.take(">")
                    names = [f"{name}{k}" for k in range(count)]
                else:
                    names = [name]
                for n in names:
                    if n in e.regs:
                        self.fail(t, f"register {n} declared twice")
                    e.regs[n] = rtype
                if self.peek().text != ",":
                    break
                self.take(",")
            self.take(";")
            return
        if t.text == ".shared":
            self.take()
            align = None
            if self.peek().text == ".align":
                self.take()
                align = int(self.take(kind="int").text)
            stype = self.take(kind="ident").text
            if stype not in SCALAR_SIZE:
                self.fail(t, f"unsupported .shared element type {stype}")
            name = self.take(kind="ident").text
            count = 1
            if self.peek().text == "[":
                self.take("[")
                count = int(self.take(kind="int").text)
                self.take("]")
            self.take(";")
            e.shared[name] = (stype, align or SCALAR_SIZE[stype], count)
            return
        if t.kind == "ident" and self.peek(1).text == ":":  # label
            self.take()
            self.take(":")
            if t.text in e.labels:
                self.fail(t, f"label {t.text} defined twice")
            e.labels[t.text] = len(e.instrs)
            return
        guard = None
        if t.text == "@":
            self.take()
            neg = False
            if self.peek().text == "!":
                self.take()
                neg = True
            guard = (self.take(kind="ident").text, neg)
        op = self.take(kind="ident")
        if op.text.startswith("."):
            self.fail(op, f"unsupported directive inside a kernel: {op.text}")
        operands = []
        if self.peek().text != ";":
            operands.append(self.operand())
            while self.peek().text == ",":
                self.take(",")
                operands.append(self.operand())
        self.take(";")
        text = op.text + (" " + ", ".join(_fmt(o) for o in operands) if operands else "")
        if guard:
            text = f"@{'!' if guard[1] else ''}{guard[0]} {text}"
        e.instrs.append(Instr(op.line, guard, op.text, operands, text))

    def operand(self):
        t = self.peek()
        if t.text == "[":
            self.take("[")
            base = self.take(kind="ident").text
            off = 0
            if self.peek().text in ("+", "-"):  # [r+4], [r-4] and [r+-4] are all valid PTX
                sign = -1 if self.take().text == "-" else 1
                if self.peek().text == "-":
                    self.take()
                    sign = -sign
                off = sign * _int(self.take(kind="int").text)
            self.take("]")
            return ("addr", base, off)
        if t.text == "{":
            self.take("{")
            regs = [self.take(kind="ident").text]
            while self.peek().text == ",":
                self.take(",")
                regs.append(self.take(kind="ident").text)
            self.take("}")
            return ("vec", regs)
        if t.text == "-":
            self.take()
            nt = self.take()
            if nt.kind == "int":
                return ("int", -_int(nt.text))
            if nt.kind == "float":
                return ("float", -float(nt.text))
            self.fail(nt, "expected a number after '-'")
        self.take()
        if t.kind == "int":
            return ("int", _int(t.text))
        if t.kind == "f32":
            return ("f32", int(t.text[2:], 16))
        if t.kind == "float":
            return ("float", float(t.text))
        if t.kind == "f64":
            self.fail(t, "0d (double) literals are not supported")
        if t.kind == "ident":
            if t.text.startswith("%"):
                return ("reg", t.text)
            return ("sym", t.text)  # a label, a parameter or a .shared variable
        self.fail(t, f"unexpected operand {t.text!r}")


def _int(text):
    return int(text.rstrip("U"), 0)


def _fmt(o):
    kind = o[0]
    if kind == "addr":
        return f"[{o[1]}{'' if o[2] == 0 else ('+' if o[2] > 0 else '-') + str(abs(o[2]))}]"
    if kind == "vec":
        return "{" + ", ".join(o[1]) + "}"
    if kind == "f32":
        return f"0f{o[1]:08X}"
    return str(o[1])


def parse(text, path="<ptx>"):
    """Parse PTX source text into a Module."""
    return _Parser(tokenize(text, path), path).module()


def parse_file(path):
    with open(path, encoding="utf-8") as f:
        return parse(f.read(), str(path))
