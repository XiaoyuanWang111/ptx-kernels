"""The interpreter backend for harness.specs (the GPU backend is gpu/loader.py)."""

import numpy as np

import ptxsim


class SimBackend:
    """Runs launches in ptxsim. Buffers are allocated with their exact size, so a write
    past the end is a MemoryFault rather than a changed guard cell."""

    name = "ptxsim"

    def __init__(self):
        self.memory = ptxsim.GlobalMemory()
        self._modules = {}

    def array(self, host, writable=False):
        return self.memory.alloc(np.ascontiguousarray(host, dtype=np.float32))

    def launch(self, ptx_path, entry, grid, block, args):
        key = str(ptx_path)
        if key not in self._modules:
            self._modules[key] = ptxsim.load(ptx_path)
        self._modules[key].launch(entry, grid, block, args, self.memory)

    def read(self, handle):
        return self.memory.read(handle)

    def guard_intact(self, handle):
        return True
