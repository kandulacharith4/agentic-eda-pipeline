"""Exception hierarchy for the sandboxed execution subsystem.

Every failure mode inside code generation / execution raises a subclass of
``SandboxError`` so callers (the LangGraph nodes) can catch a single base type.
"""


class SandboxError(Exception):
    """Base class for every sandbox-related failure."""


class CodegenError(SandboxError):
    """Static analysis caught something, or a plan could not be turned into code."""


class ExecutionTimeoutError(SandboxError):
    """The subprocess exceeded its wall-clock budget and was killed."""


class MemoryLimitError(SandboxError):
    """The subprocess exceeded its RSS budget and was killed by the monitor."""


class SafetyViolationError(CodegenError):
    """The AST safety visitor rejected the generated source."""


class ValidationError(SandboxError):
    """Post-execution schema / statistical validation failed."""
