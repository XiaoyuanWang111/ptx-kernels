"""Errors raised by the interpreter. None of them is ever downgraded to a warning."""


class PtxSimError(Exception):
    """Base class. `where` is filled in with file, line, block and thread when known."""

    def __init__(self, msg):
        super().__init__(msg)
        self.msg = msg
        self.where = None

    def __str__(self):
        return f"{self.where}: {self.msg}" if self.where else self.msg


class PtxSyntaxError(PtxSimError):
    """The text is outside the grammar the parser accepts."""


class UnsupportedInstruction(PtxSimError):
    """An instruction (opcode, modifiers or operand form) the interpreter does not model."""


class LaunchError(PtxSimError):
    """Bad launch shape, or an argument whose type does not match the .param declaration."""


class MemoryFault(PtxSimError):
    """A load or store outside every allocation, or not naturally aligned."""


class UninitializedRead(PtxSimError):
    """A register, or a .shared location, read before anything was written to it."""


class DataRace(PtxSimError):
    """Two threads touched the same 4-byte word with no barrier in between, and one wrote it."""


class BarrierError(PtxSimError):
    """Threads of one block did not all reach the same bar.sync."""
