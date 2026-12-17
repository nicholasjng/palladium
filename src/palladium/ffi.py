"""`metal_call`: a Pallas kernel dispatched to Metal from the CPU platform.

The kernel is registered as a jax.ffi target backed by the runtime's C API
(`native/ffi/`, `native/runtime/`), so it composes with jax.jit and jax.vmap
and needs no PJRT plugin.
"""

from __future__ import annotations

import functools
import hashlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

import jax
import numpy as np

from palladium import _runtime
from palladium.diagnostics import KernelDiagnostics, explain_spec, log_compile
from palladium.emit import emit_msl, emit_msl_stats
from palladium.emit.core import CTYPES
from palladium.errors import DispatchError
from palladium.launch import (
    CompilerParams,
    adopt_params,
    check_threadgroup,
    launch_geometry,
    lowering_options,
)
from palladium.trace import KernelSpec, trace

__all__ = ["FfiCallable", "metal_call"]


_TARGET_NAME = "palladium_dispatch"
_REGISTER_LOCK = threading.Lock()
_registered = False


def _register() -> None:
    """Load the native handler and register it, once per process."""
    global _registered
    if _registered:
        return
    with _REGISTER_LOCK:
        if _registered:
            return
        capsule = jax.ffi.pycapsule(_runtime.library().palladium_dispatch)
        jax.ffi.register_ffi_target(_TARGET_NAME, capsule, platform="cpu")
        _registered = True


def check_dtypes(args: Sequence[Any]) -> None:
    """Raise DispatchError for an input whose dtype has no Metal type.

    `args` are arrays or shape-and-dtype examples. This checks inputs only;
    individual primitives may support fewer dtypes.
    """
    for i, a in enumerate(args):
        dtype = np.dtype(a.dtype)
        if dtype not in CTYPES:
            hint = (
                "; float64 usually means jax_enable_x64 is on, disable it or cast to float32"
                if dtype == np.float64
                else ""
            )
            supported = ", ".join(d.name for d in CTYPES)
            raise DispatchError(
                f"argument {i} has dtype {dtype.name}, which palladium cannot "
                f"lower (supported: {supported}){hint}"
            )


# Traced shapes kept per callable.
_CACHE_SIZE = 256


class FfiCallable:
    """A Pallas kernel dispatched to Metal through CPU FFI, specialized per input signature.

    Build one with ``metal_call`` or ``plmtl.kernel``.

    Parameters
    ----------
    staged : callable
        The ``pl.pallas_call`` or ``pl.kernel`` callable to trace.
    interpret : callable
        The same call with ``interpret=True``.
    params : CompilerParams or None
        Compiler options; None for the defaults.

    Attributes
    ----------
    interpret : callable
        The interpreter reference, which needs no Metal device.

    Raises
    ------
    TypeError
        `params` is not a ``CompilerParams``.

    Notes
    -----
    Specifications and MSL are cached for up to 256 input signatures; compiled
    pipelines are cached natively. Differentiation needs ``with_vjp``.
    """

    def __init__(self, staged: Callable, interpret: Callable, params: CompilerParams | None):
        self._params = adopt_params(params)
        self._staged = staged
        self.interpret = interpret
        self._specialize = functools.lru_cache(maxsize=_CACHE_SIZE)(self._trace_and_emit)
        # lru_cache alone lets concurrent first calls each trace and emit.
        self._lock = threading.Lock()

    def _spec_and_msl(self, args: Sequence[Any]) -> tuple[KernelSpec, str, dict[str, Any]]:
        """The spec, MSL and launch attributes for arguments of these shapes and
        dtypes, traced and emitted once per signature."""
        signature = tuple((tuple(a.shape), np.dtype(a.dtype)) for a in args)
        with self._lock:
            return self._specialize(signature)

    def _trace_and_emit(
        self, signature: tuple[tuple[tuple[int, ...], np.dtype], ...]
    ) -> tuple[KernelSpec, str, dict[str, Any]]:
        params = self._params
        shapes = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in signature]
        check_dtypes(shapes)
        spec = trace(self._staged, *shapes)
        check_threadgroup(params.threadgroup_dims)
        msl, stats = emit_msl_stats(
            spec,
            dot_general=params.dot_general,
            program=params.program,
            math_mode=params.math_mode,
        )
        log_compile(spec, msl, stats, params.threadgroup_dims)
        return spec, msl, launch_attributes(spec, msl, params)

    def explain(self, *args) -> KernelDiagnostics:
        """Report launch geometry and declared storage without compiling.

        Parameters
        ----------
        *args : array-like or jax.ShapeDtypeStruct
            Inputs; only shapes and dtypes are read.

        Returns
        -------
        KernelDiagnostics
            Geometry and storage for these inputs and the callable's options.

        Raises
        ------
        DispatchError
            An input dtype is unsupported.
        TraceError
            Tracing rejects the call.
        EmitError
            The kernel uses unsupported shapes, addressing or primitive parameters.
        UnsupportedPrimitiveError
            A primitive has no lowering rule.
        ValueError
            The requested threadgroup does not fit the cooperative lowering.

        Notes
        -----
        Traces and emits anew on each call. Storage counts are declarations, not
        measurements; limits are None without a Metal device.
        """
        check_dtypes(args)
        return explain_spec(
            trace(self._staged, *(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in args)),
            self._params.threadgroup_dims,
            dot_general=self._params.dot_general,
            program=self._params.program,
            math_mode=self._params.math_mode,
        )

    def __call__(self, *args):
        """Dispatch the specialized kernel and return its JAX outputs.

        Parameters
        ----------
        *args : array-like
            Input arrays with supported dtypes and shapes matching the Pallas layout.

        Returns
        -------
        jax.Array or tuple of jax.Array
            One array for a single output, otherwise a tuple in declared output order.

        Raises
        ------
        DispatchError
            An input dtype cannot be lowered.
        FileNotFoundError
            The native FFI library is missing and no valid override is configured.
        TraceError
            The call has unsupported structure or unsafe aliases or writes.
        EmitError
            The kernel uses unsupported shapes, addressing, effects, or primitive
            parameters.
        UnsupportedPrimitiveError
            A staged primitive has no registered lowering rule.

        Notes
        -----
        The first use registers the native handler and specializes the kernel. Under ``jax.jit``
        dispatch executes as part of the compiled CPU program; compilation and device failures
        surface through the runtime.
        """
        _register()
        spec, _, attributes = self._spec_and_msl(args)
        structs = [
            jax.ShapeDtypeStruct(tuple(info.array_shape), info.dtype) for info in spec.outputs
        ]
        outs = jax.ffi.ffi_call(
            _TARGET_NAME,
            result_shape_dtypes=structs[0] if len(structs) == 1 else structs,
            # Under jax.vmap, one dispatch per batch element.
            vmap_method="sequential",
            # XLA may donate the input buffer for aliased pairs.
            input_output_aliases=dict(spec.aliases) or None,
        )(
            *args,
            **attributes,
            batch_size=1,
            elem_strides=np.zeros(len(args) + len(structs), dtype=np.int64),
        )
        # ffi_call returns a list for several outputs; pallas_call a tuple.
        return tuple(outs) if len(structs) > 1 else outs


def launch_attributes(spec: KernelSpec, msl_source: str, params: CompilerParams) -> dict[str, Any]:
    """The `palladium_dispatch` attributes describing one launch of `msl_source`.

    The CPU FFI handler and the `metal` PJRT compiler read the same attributes,
    plus `batch_size` and `elem_strides`, which the caller adds.
    """
    grid, threadgroup = launch_geometry(spec, msl_source, params.threadgroup_dims)
    return {
        # Native caches key on the digest instead of the source itself.
        "source_id": hashlib.sha256(msl_source.encode()).hexdigest(),
        "msl_source": msl_source,
        "function_name": spec.name,
        **{f"grid_{axis}": size for axis, size in zip("xyz", grid)},
        # A (0, 0, 0) threadgroup lets the runtime choose.
        **{f"threadgroup_{axis}": size for axis, size in zip("xyz", threadgroup or (0, 0, 0))},
        "math_mode": _runtime.MATH_MODES[params.math_mode],
    }


def pallas_lowering(ctx, *in_nodes, interpret: Any = False, **params):
    """Lower one `pallas_call` for the `metal` PJRT platform.

    Emits the same `palladium_dispatch` custom call as `metal_call`; the
    plugin's compiler turns it into a launch inside the program's command
    buffers. With `interpret=True`, JAX's own rule lowers the interpreter.
    """
    if interpret:
        from jax._src.interpreters import mlir  # JAX's default rule has no public name
        from jax.experimental import pallas as pl

        default = mlir._lowerings[pl.pallas_call_p].rule
        return default(ctx, *in_nodes, interpret=interpret, **params)
    from palladium.trace import spec_from_params

    options = lowering_options(params)
    spec = spec_from_params(params)
    check_dtypes(ctx.avals_in)
    check_threadgroup(options.threadgroup_dims)
    msl_source = emit_msl(
        spec,
        dot_general=options.dot_general,
        program=options.program,
        math_mode=options.math_mode,
    )
    rule = jax.ffi.ffi_lowering(
        _TARGET_NAME,
        operand_output_aliases=dict(spec.aliases) or None,
    )
    return rule(
        ctx,
        *in_nodes,
        **launch_attributes(spec, msl_source, options),
        batch_size=1,
        elem_strides=np.zeros(len(ctx.avals_in) + len(ctx.avals_out), dtype=np.int64),
    )


def metal_call(kernel: Callable, **pallas_kwargs) -> FfiCallable:
    """Wrap a Pallas kernel to run on Metal from the JAX CPU backend.

    Parameters
    ----------
    kernel : callable
        Pallas kernel over Refs, writing its outputs in place.
    **pallas_kwargs
        Keywords of ``pl.pallas_call``: ``out_shape`` (required), grid, BlockSpecs,
        scratch, aliases, ``compiler_params=CompilerParams(...)``. Not
        ``interpret``; use the result's ``interpret`` attribute.

    Returns
    -------
    FfiCallable
        Takes NumPy or JAX arrays and returns a JAX array, or a tuple of them.
        Works under ``jax.jit`` and ``jax.vmap``.

    Raises
    ------
    TypeError
        ``compiler_params`` is not a ``CompilerParams``.

    See Also
    --------
    FfiCallable.explain : Launch geometry and storage, without dispatch.
    with_vjp : Attach a reverse-mode derivative.

    Notes
    -----
    Tracing and compilation happen on first use, per input signature. Needs the
    native FFI library and a Metal device, not the PJRT plugin. Under ``vmap``,
    batch elements are dispatched in sequence. There is no automatic
    derivative. Math is FAST by default; pass ``MathMode.SAFE`` for strict NaN,
    signed-zero and compensated arithmetic.
    """
    import jax.experimental.pallas as pl

    return FfiCallable(
        pl.pallas_call(kernel, **pallas_kwargs),
        pl.pallas_call(kernel, **pallas_kwargs, interpret=True),
        pallas_kwargs.get("compiler_params"),
    )
