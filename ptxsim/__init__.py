"""A small PTX interpreter for the instruction subset of the kernels in ../kernels.

It is not a general GPU simulator: it runs one launch thread by thread, models
.reg/.param/.global/.shared, the special registers %tid/%ntid/%ctaid/%nctaid,
predicates, branches and bar.sync, and reports what a GPU run would not:
out-of-bounds or misaligned accesses, reads of unwritten registers or shared
memory, data races, and threads that miss a barrier. float32 arithmetic is
exact IEEE round-to-nearest-even (see fp.py). Anything outside the subset
raises UnsupportedInstruction when the module is loaded.

    mem = GlobalMemory()
    a = mem.alloc(np_array)
    mod = load("kernels/vec_add.ptx")
    mod.launch("vec_add", grid=(4,), block=(256,), args=[a, b, c, np.uint32(n)], memory=mem)
    result = mem.read(c)
"""

from .errors import (BarrierError, DataRace, LaunchError, MemoryFault, PtxSimError,
                     PtxSyntaxError, UninitializedRead, UnsupportedInstruction)
from .machine import Buffer, GlobalMemory, Module, load, load_text

__all__ = [
    "BarrierError", "Buffer", "DataRace", "GlobalMemory", "LaunchError", "MemoryFault",
    "Module", "PtxSimError", "PtxSyntaxError", "UninitializedRead", "UnsupportedInstruction",
    "load", "load_text",
]
