"""Static instruction counts of each kernel entry, directly written and Triton's.

    python tools/ptx_stats.py        # prints the markdown table used in docs/COMPARISON.md

Counting rules. Comments, labels and directives (statements that start with '.', such
as .reg and .shared) are removed; every other ';'-terminated statement in the entry
body is one instruction, including Triton's inline-asm statements. The counts are
static (instructions in the text), not executed instructions: loop bodies count once.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (kernel, file, entry): the rows of the table, in order.
ROWS = [
    ("vec_add", "kernels/vec_add.ptx", "vec_add"),
    ("vec_add", "triton_ref/ptx/vec_add.sm75.ptx", "vec_add"),
    ("vec_add", "triton_ref/ptx/vec_add.n16.sm75.ptx", "vec_add"),
    ("vec_add_v4", "kernels/vec_add_v4.ptx", "vec_add_v4"),
    ("saxpy", "kernels/saxpy.ptx", "saxpy"),
    ("saxpy", "triton_ref/ptx/saxpy.sm75.ptx", "saxpy"),
    ("saxpy", "triton_ref/ptx/saxpy.nofusion.sm75.ptx", "saxpy"),
    ("relu_max", "kernels/relu.ptx", "relu_max"),
    ("relu_max", "triton_ref/ptx/relu_max.sm75.ptx", "relu_max"),
    ("relu_selp", "kernels/relu.ptx", "relu_selp"),
    ("relu_selp", "triton_ref/ptx/relu_where.sm75.ptx", "relu_where"),
    ("row_sum", "kernels/row_sum.ptx", "row_sum"),
    ("row_sum", "triton_ref/ptx/row_sum.sm75.ptx", "row_sum"),
    ("block_sum", "kernels/block_sum.ptx", "block_sum"),
    ("block_sum", "triton_ref/ptx/block_sum.sm75.ptx", "block_sum"),
    ("layernorm_rows", "kernels/layernorm_rows.ptx", "layernorm_rows"),
    ("layernorm_rows", "triton_ref/ptx/layernorm_rows.sm75.ptx", "layernorm_rows"),
]

GUARD = re.compile(r"^@!?%\w+\s+")
LABEL = re.compile(r"^[$\w]+:\s*")


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def entry_statements(text, entry):
    """The instruction statements of `.entry <entry>`, as (guarded, opcode, statement)."""
    text = strip_comments(text)
    m = re.search(r"\.entry\s+" + re.escape(entry) + r"\s*\(", text)
    if m is None:
        raise KeyError(f"no .entry {entry}")
    start = text.index("{", text.index(")", m.end()))
    depth, i = 0, start
    while True:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            break
        i += 1
    out = []
    for stmt in text[start + 1:i].split(";"):
        s = " ".join(stmt.split())
        while LABEL.match(s):
            s = LABEL.sub("", s, count=1)
        if not s or s.startswith("."):
            continue
        guarded = bool(GUARD.match(s))
        s = GUARD.sub("", s)
        out.append((guarded, s.split()[0], s))
    return out


def counts(statements):
    c = dict.fromkeys(["instr", "ldg", "ldg4", "stg", "stg4", "shared", "pred", "setp", "selp", "bra_g",
                       "bra_u", "bar", "shfl", "fma", "norn", "approx"], 0)
    for guarded, op, _ in statements:
        parts = op.split(".")
        c["instr"] += 1
        if op.startswith("ld.global"):
            c["ldg4" if "v4" in parts else "ldg"] += 1
        elif op.startswith("st.global"):
            c["stg4" if "v4" in parts else "stg"] += 1
        elif op.startswith(("ld.shared", "st.shared")):
            c["shared"] += 1
        if parts[0] == "bra":
            c["bra_g" if guarded else "bra_u"] += 1
        elif guarded:
            c["pred"] += 1
        c["setp"] += parts[0] == "setp"
        c["selp"] += parts[0] == "selp"
        c["bar"] += parts[0] in ("bar", "barrier")
        c["shfl"] += parts[0] == "shfl"
        c["fma"] += parts[0] == "fma"
        # f32 add/sub/mul with no rounding modifier: the form ptxas may contract into fma
        c["norn"] += parts[0] in ("add", "sub", "mul") and parts[1:] == ["f32"]
        c["approx"] += "approx" in parts or "full" in parts
    return c


def work_per_thread(path, entry, kernel):
    header = Path(path).read_text(encoding="utf-8").splitlines()[:4]
    m = re.search(r"num_warps=(\d+); BLOCK=(\d+);", " ".join(header))
    if m is None:  # directly written: one thread per element, row or block slot
        return {"vec_add_v4": "4 elements", "row_sum": "1 row (loop over cols)",
                "layernorm_rows": "ceil(cols / B) elements per pass"}.get(kernel, "1 element")
    per = int(m.group(2)) // (32 * int(m.group(1)))
    unit = {"row_sum": "row (loop over cols)", "layernorm_rows": "element (cols <= BLOCK)"}.get(kernel, "element")
    return f"{per} {unit}{'s' if per > 1 else ''} (BLOCK {m.group(2)} / {32 * int(m.group(1))} threads)"


def render():
    head = ("| kernel | file | work per thread | instr. | ld.global scalar / v4 | st.global scalar / v4 | "
            "ld/st.shared | predicated (not bra) | setp | selp | bra guarded / other | bar.sync | shfl | fma | "
            "f32 add/sub/mul without .rn | approx. or .full |")
    lines = [head, "|" + "---|" * head.count(" | ") + "---|"]
    for kernel, rel, entry in ROWS:
        path = ROOT / rel
        c = counts(entry_statements(path.read_text(encoding="utf-8"), entry))
        name = f"`{rel}`" if entry == Path(rel).name.split(".")[0] else f"`{rel}` ({entry})"
        lines.append(f"| {kernel} | {name} | {work_per_thread(path, entry, kernel)} | {c['instr']} | "
                     f"{c['ldg']} / {c['ldg4']} | {c['stg']} / {c['stg4']} | {c['shared']} | {c['pred']} | "
                     f"{c['setp']} | {c['selp']} | {c['bra_g']} / {c['bra_u']} | {c['bar']} | {c['shfl']} | "
                     f"{c['fma']} | {c['norn']} | {c['approx']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.write(render() + "\n")
