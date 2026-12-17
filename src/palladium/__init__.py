"""palladium: Pallas kernels on Apple GPUs.

trace (Pallas -> KernelSpec) and emit (KernelSpec -> MSL), dispatched two
ways: a plain `pl.pallas_call` under `jax.jit` on the `metal` PJRT plugin
(`JAX_PLATFORMS=metal,cpu`), or `metal_call` from the CPU platform through a
jax.ffi target. `debug_msl` returns the intermediate MSL.
"""

from __future__ import annotations

import importlib.metadata as _metadata
from collections.abc import Callable

from palladium.diagnostics import KernelDiagnostics
from palladium.emit import emit_msl
from palladium.errors import (
    DispatchError,
    EmitError,
    PalladiumError,
    TraceError,
    UnsupportedPrimitiveError,
)
from palladium.ffi import metal_call
from palladium.launch import CompilerParams, MathMode
from palladium.trace import BlockInfo, KernelSpec, ScratchInfo, trace
from palladium.vjp import with_vjp

__all__ = [
    "BlockInfo",
    "CompilerParams",
    "DispatchError",
    "EmitError",
    "KernelDiagnostics",
    "KernelSpec",
    "MathMode",
    "PalladiumError",
    "ScratchInfo",
    "TraceError",
    "UnsupportedPrimitiveError",
    "debug_msl",
    "emit_msl",
    "metal_call",
    "trace",
    "with_vjp",
]

try:
    __version__ = _metadata.version("palladium")
except _metadata.PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0+unknown"


def debug_msl(kernel: Callable, *example_args, **pallas_kwargs) -> str:
    """Return the Metal source of a Pallas kernel for example inputs.

    Traces and emits only: nothing is compiled or dispatched.

    Parameters
    ----------
    kernel : callable
        Pallas kernel over input and output Refs.
    *example_args : array-like or jax.ShapeDtypeStruct
        Inputs; only shapes and dtypes are read.
    **pallas_kwargs
        Keywords of ``pl.pallas_call``: ``out_shape`` (required), grid, BlockSpecs,
        scratch, aliases, ``compiler_params``.

    Returns
    -------
    str
        Complete MSL source.

    Raises
    ------
    TraceError
        The call has unsupported structure, effects or aliases, or colliding writes.
    EmitError
        The kernel uses unsupported shapes, addressing or primitive parameters.
    UnsupportedPrimitiveError
        A primitive has no lowering rule.

    See Also
    --------
    trace : Extract the kernel specification.
    emit_msl : Emit source from a specification.
    """
    import jax.experimental.pallas as pl

    params = pallas_kwargs.get("compiler_params") or CompilerParams()
    spec = trace(pl.pallas_call(kernel, **pallas_kwargs), *example_args)
    return emit_msl(
        spec, dot_general=params.dot_general, program=params.program, math_mode=params.math_mode
    )
