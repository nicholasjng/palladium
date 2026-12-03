"""Shared TensorOps views, kernel assembly, and jaxpr utilities."""

from __future__ import annotations

import re

from jax._src.jaxpr_util import all_eqns
from jax.extend.core import Jaxpr, JaxprEqn, Literal, Var

from palladium.emit.core import Cursor
from palladium.errors import EmitError
from palladium.trace import BlockInfo, KernelSpec

SIMDGROUPS = 4
# Threads per SIMD group on every Apple GPU; the fragment layouts assume it.
SIMD_WIDTH = 32


def _kernel_source(
    name: str, parameters: tuple[str, ...], cursor: Cursor, width: int | None = None
) -> str:
    """Wrap emitted statements in the common Metal TensorOps kernel preamble.

    The body starts by declaring the group width for the launch: `width`
    threads, by default four SIMD groups.
    """
    parameter_text = ",\n    ".join(parameters)
    width = width or SIMDGROUPS * SIMD_WIDTH
    return "\n".join(
        (
            "#include <metal_stdlib>",
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>",
            "",
            "using namespace metal;",
            "using namespace mpp;",
            "",
            *cursor.helpers.values(),
            f"kernel void {name}(\n    {parameter_text})\n{{",
            f"    // palladium: threadgroup width {width}",
            *cursor.lines,
            "}",
            "",
        )
    )


def _shape(atom: Var | Literal) -> tuple[int, ...]:
    """Read static dimensions from an atom; an absent shape is treated as scalar."""
    return getattr(atom.aval, "shape", ())


def _tensor(
    cursor: Cursor,
    name: str,
    element: str,
    pointer: str,
    extents: tuple[str | int, ...],
    strides: tuple[str | int, ...],
) -> str:
    """Declare the MPP tensor `name` over `pointer` and return the name.

    `element` is the address space and type, such as "device float"; extents and
    strides are in elements, innermost dimension first.
    """
    rank = len(extents)
    cursor.emit(f"auto {name} = tensor<{element}, dextents<int, {rank}>, tensor_inline>(")
    cursor.indent += 1
    cursor.emit(f"{pointer}, dextents<int, {rank}>({', '.join(map(str, extents))}),")
    cursor.emit(f"array<int, {rank}>{{{', '.join(map(str, strides))}}});")
    cursor.indent -= 1
    return name


def _check_matrix_dot(eqn: JaxprEqn) -> None:
    """Raise EmitError unless `eqn` is an unbatched `(m, k) @ (k, n)` contraction of
    rank-2 operands."""
    (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = eqn.params["dimension_numbers"]
    if lhs_batch or rhs_batch or tuple(lhs_contract) != (1,) or tuple(rhs_contract) != (0,):
        raise EmitError("TensorOps dot requires an unbatched row-major matrix contraction")
    lhs_shape, rhs_shape, out_shape = (_shape(atom) for atom in (*eqn.invars, *eqn.outvars))
    if len(lhs_shape) != 2 or len(rhs_shape) != 2 or len(out_shape) != 2:
        raise EmitError("TensorOps dot requires rank-2 operands and result")
    if lhs_shape[1] != rhs_shape[0] or out_shape != (lhs_shape[0], rhs_shape[1]):
        raise EmitError("TensorOps dot dimensions do not match")


def _index_map_is(info: BlockInfo, axes: tuple[int | None, ...]) -> bool:
    """Whether the map returns the named grid axes or integer literals."""
    jaxpr = info.index_map_jaxpr
    if jaxpr.eqns or len(jaxpr.invars) < max((a for a in axes if a is not None), default=-1) + 1:
        return False
    if len(jaxpr.outvars) != len(axes):
        return False
    for outvar, axis in zip(jaxpr.outvars, axes, strict=True):
        if axis is None:
            if not isinstance(outvar, Literal) or int(outvar.val) != 0:
                return False
        elif outvar is not jaxpr.invars[axis]:
            return False
    return True


def _producers(jaxpr: Jaxpr) -> dict[Var, JaxprEqn]:
    """The equation defining each variable of `jaxpr`'s top level."""
    return {variable: eqn for eqn in jaxpr.eqns for variable in eqn.outvars}


def _contains(jaxpr: Jaxpr, primitive: str) -> bool:
    """Whether a jaxpr stages `primitive`, including in nested control flow."""
    return any(eqn.primitive.name == primitive for _, eqn in all_eqns(jaxpr))


_WIDTH_MARKER = re.compile(r"// palladium: threadgroup width (\d+)")


def declared_threadgroup_width(msl_source: str) -> int | None:
    """The thread count a cooperative kernel declares in its
    ``// palladium: threadgroup width N`` line, or None for a kernel that runs one
    thread per program."""
    match = _WIDTH_MARKER.search(msl_source)
    return int(match.group(1)) if match else None


def uses_tensorops(spec: KernelSpec, dot_general: str) -> bool:
    """Whether the dot policy should attempt cooperative recognition.

    True for a kernel containing a dot under "tensorops" or "simdgroup", or under
    "auto" on a 2D or 3D grid. Recognition may still reject the kernel.
    """
    if not _contains(spec.jaxpr, "dot_general"):
        return False
    return dot_general in ("tensorops", "simdgroup") or (
        dot_general == "auto" and len(spec.grid) in (2, 3)
    )
