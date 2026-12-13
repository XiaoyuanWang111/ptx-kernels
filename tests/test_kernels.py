"""Every kernel against its references: in the interpreter always, on a GPU when present.

The cases (harness/specs.py) cover sizes that are not multiples of the block size or
of 4, sizes 0 and 1, several block sizes, and IEEE special values (NaN, infinities,
signed zeros, subnormals). A case passes when the output equals the exact reference
bit for bit and nothing was written outside the output (plus, for layernorm_rows, a
float64 error bound).
"""

import pytest

from harness.backends import SimBackend
from harness.specs import KERNEL_DIR, SPEC_BY_NAME, all_cases
from ptxsim.ptxas import assemble, find_ptxas

CASES = all_cases()
ARCHS = ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"]
KERNEL_FILES = sorted(KERNEL_DIR.glob("*.ptx"))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_kernel_in_interpreter(case):
    outcome = SPEC_BY_NAME[case.kernel].run(SimBackend(), case)
    assert outcome.ok, outcome


@pytest.fixture(scope="module")
def gpu():
    from gpu.loader import GpuBackend, gpu_status

    ok, why = gpu_status()
    if not ok:
        pytest.skip(why)
    return GpuBackend()


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_kernel_on_gpu(case, gpu):
    outcome = SPEC_BY_NAME[case.kernel].run(gpu, case)
    assert outcome.ok, outcome


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("ptx", KERNEL_FILES, ids=lambda p: p.name)
def test_kernel_assembles_with_ptxas(ptx, arch):
    ptxas = find_ptxas()
    if ptxas is None:
        pytest.skip("no ptxas found")
    rc, out = assemble(ptxas, ptx, arch)
    if rc != 0 and "is not defined for option 'gpu-name'" in out:
        pytest.skip(f"this ptxas does not know {arch}")
    assert rc == 0, out
    assert out == "", out  # no warnings either


def test_every_kernel_file_has_test_cases():
    tested = {SPEC_BY_NAME[c.kernel].file for c in CASES}
    assert tested == {p.name for p in KERNEL_FILES}
