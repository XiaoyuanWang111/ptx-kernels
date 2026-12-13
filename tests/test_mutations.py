"""Deliberately broken kernels must fail their tests.

Each mutation changes one line of a kernel into PTX that ptxas still accepts (checked
when ptxas is available). The kernel's cases are then run in the interpreter, and the
test fixes how many fail and with which error. docs/INTERPRETER.md quotes these counts.
The cases that still pass are the ones in which the bug cannot show: a block of one
thread, or an empty input.
"""

import re
import shutil

import pytest

import ptxsim
from harness import specs
from harness.backends import SimBackend
from ptxsim.ptxas import assemble, find_ptxas

# (file, line, instruction on that line, replacement line, error, failing cases, all cases)
MUTATIONS = [
    ("vec_add.ptx", 34, "@%p1 bra DONE;", "    // bounds check removed", ptxsim.MemoryFault, 33, 35),
    ("row_sum.ptx", 50, "setp.lt.u64 %p3, %rd7, %rd9;", "    setp.le.u64 %p3, %rd7, %rd9;",
     ptxsim.MemoryFault, 18, 24),
    ("layernorm_rows.ptx", 97, "bar.sync 0;", "    // barrier removed", ptxsim.DataRace, 12, 15),
]


def _code(line):
    return " ".join(re.sub(r"//.*", "", line).split())


@pytest.mark.parametrize("file, line, before, after, error, failing, total", MUTATIONS,
                         ids=[m[0] for m in MUTATIONS])
def test_mutated_kernel_fails_its_tests(tmp_path, monkeypatch, file, line, before, after, error, failing, total):
    for p in specs.KERNEL_DIR.glob("*.ptx"):
        shutil.copy(p, tmp_path / p.name)
    lines = (tmp_path / file).read_text(encoding="utf-8").splitlines(keepends=True)
    assert _code(lines[line - 1]) == before, "the kernel changed; update the mutation"
    lines[line - 1] = after + "\n"
    (tmp_path / file).write_text("".join(lines), encoding="utf-8")
    ptxas = find_ptxas()
    if ptxas is not None:
        rc, out = assemble(ptxas, tmp_path / file, "sm_75")
        assert rc == 0, out
    monkeypatch.setattr(specs, "KERNEL_DIR", tmp_path)

    spec = next(s for s in specs.SPECS if s.file == file)
    errors, wrong = [], 0
    for case in spec.cases():
        try:
            wrong += not spec.run(SimBackend(), case).ok
        except ptxsim.PtxSimError as e:
            errors.append(e)
    assert len(spec.cases()) == total
    assert wrong == 0
    assert len(errors) == failing
    assert all(isinstance(e, error) for e in errors), errors
