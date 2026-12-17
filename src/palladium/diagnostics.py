"""Kernel diagnostics: launch geometry and MSL size for a traced kernel.

`FfiCallable.explain` returns a KernelDiagnostics; setting
PALLADIUM_EXPLAIN=1 prints one stderr line per newly compiled kernel.
"""

from __future__ import annotations

import dataclasses
import os
import sys

from palladium.device import device_limits
from palladium.emit import emit_msl_stats
from palladium.emit.core import EmitStats
from palladium.emit.tensorops import declared_threadgroup_width
from palladium.launch import check_threadgroup, launch_geometry
from palladium.trace import KernelSpec

__all__ = ["KernelDiagnostics", "explain_spec", "log_compile"]


@dataclasses.dataclass(frozen=True)
class KernelDiagnostics:
    """Launch geometry and declared storage of an emitted kernel.

    Attributes
    ----------
    name : str
        MSL function name.
    grid : tuple of int
        Metal thread grid as (x, y, z).
    threadgroup : tuple of int or None
        Threadgroup dimensions; None when the runtime chooses.
    msl_lines : int
        Lines of emitted source.
    thread_bytes : int, optional
        Thread-local bytes declared per program.
    threadgroup_bytes : int, optional
        Shared bytes declared per threadgroup.
    threadgroup_limit : int or None, optional
        The device's threadgroup memory limit; None when unknown.
    cooperative : bool, optional
        Whether a threadgroup runs each program.

    Notes
    -----
    Byte counts are declarations, not what the Metal compiler allocates.
    """

    name: str
    grid: tuple[int, ...]
    threadgroup: tuple[int, ...] | None
    msl_lines: int
    thread_bytes: int = 0
    threadgroup_bytes: int = 0
    threadgroup_limit: int | None = None
    cooperative: bool = False

    def __str__(self) -> str:
        """A one-line launch and storage report; unknown limits and automatic group
        dimensions are omitted."""
        parts = [f"palladium kernel {self.name}: grid={self.grid}"]
        if self.threadgroup is not None:
            parts.append(f"threadgroup={self.threadgroup}")
        parts.append(f"stack~{_human(self.thread_bytes)}/thread")
        if self.threadgroup_bytes:
            shared = f"shared={_human(self.threadgroup_bytes)}"
            if self.threadgroup_limit:
                shared += f"/{_human(self.threadgroup_limit)}"
            parts.append(shared)
        parts.append(f"msl_lines={self.msl_lines}")
        return " ".join(parts)


def _human(nbytes: int) -> str:
    """Format bytes as B or one-decimal KB; values below 1024 stay in bytes."""
    if nbytes < 1024:
        return f"{nbytes}B"
    return f"{nbytes / 1024:.1f}KB"


def explain_spec(
    spec: KernelSpec,
    threadgroup: tuple[int, ...] | None = None,
    *,
    dot_general: str = "auto",
    program: str = "thread",
    math_mode: str = "fast",
) -> KernelDiagnostics:
    """Emit a traced kernel and report its geometry and declared storage.

    Parameters
    ----------
    spec : KernelSpec
        Traced Pallas kernel, including operand layouts, scratch buffers, and grid.
    threadgroup : tuple of int or None, optional
        One to three positive dimensions, or None for runtime selection. Cooperative
        kernels require their fixed group size.
    dot_general, program, math_mode : str, optional
        The emission options of `CompilerParams`.

    Returns
    -------
    KernelDiagnostics
        Emission statistics and available device limits; no compilation or dispatch
        occurs.

    Raises
    ------
    EmitError
        The kernel uses unsupported shapes, addressing, effects, or primitive
        parameters.
    UnsupportedPrimitiveError
        A staged primitive has no registered lowering rule.
    ValueError
        The policy is unknown or an explicit cooperative threadgroup does not match.

    Notes
    -----
    An unavailable Metal device leaves the shared-memory limit unknown. Resource counts
    describe declarations rather than compiler-measured stack or register use.
    """
    msl, stats = emit_msl_stats(spec, dot_general=dot_general, program=program, math_mode=math_mode)
    return _diagnostics(spec, msl, stats, threadgroup)


def _diagnostics(
    spec: KernelSpec, msl: str, stats: EmitStats, threadgroup: tuple[int, ...] | None
) -> KernelDiagnostics:
    """Describe a kernel that has already been emitted as `msl`."""
    grid, group = launch_geometry(spec, msl, threadgroup)
    check_threadgroup(group)
    return KernelDiagnostics(
        name=spec.name,
        grid=grid,
        threadgroup=group,
        msl_lines=len(msl.splitlines()),
        thread_bytes=stats.thread_bytes,
        threadgroup_bytes=stats.threadgroup_bytes,
        threadgroup_limit=device_limits().get("max_threadgroup_memory_length"),
        cooperative=declared_threadgroup_width(msl) is not None,
    )


def log_compile(
    spec: KernelSpec, msl: str, stats: EmitStats, threadgroup: tuple[int, ...] | None = None
) -> None:
    """Print the diagnostics of a newly emitted kernel to stderr when ``PALLADIUM_EXPLAIN``
    is set to anything but the empty string or "0".

    The caller passes the source it is about to compile, on cache misses, so each
    specialization logs one line and is emitted once.
    """
    if os.environ.get("PALLADIUM_EXPLAIN", "") not in ("", "0"):
        print(_diagnostics(spec, msl, stats, threadgroup), file=sys.stderr)
