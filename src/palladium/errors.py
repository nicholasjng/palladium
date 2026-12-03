"""Palladium-defined validation errors, grouped by trace, emit, and dispatch stage.

JAX, option validation, Metal compilation, and runtime execution may raise
additional exception types.
"""

from __future__ import annotations

__all__ = [
    "DispatchError",
    "EmitError",
    "PalladiumError",
    "TraceError",
    "UnsupportedPrimitiveError",
]


class PalladiumError(Exception):
    """Base class of Palladium's errors."""


class TraceError(PalladiumError, ValueError):
    """A Pallas call cannot become a kernel specification.

    Raised for unsupported call structure, effects or block dimensions, invalid
    aliases, and colliding writes.
    """


class EmitError(PalladiumError):
    """A kernel cannot be emitted as Metal source.

    Raised for an unsupported primitive parameter, shape or addressing mode, and
    for exceeded resource limits.
    """


class UnsupportedPrimitiveError(EmitError, NotImplementedError):
    """A JAX primitive has no MSL lowering rule.

    An unsupported parameter of an existing rule raises ``EmitError`` instead.

    Attributes
    ----------
    primitive : str or None
        Name of the missing primitive.
    """

    def __init__(self, *args: object, primitive: str | None = None) -> None:
        super().__init__(*args)
        self.primitive = primitive


class DispatchError(PalladiumError, TypeError):
    """An input dtype is unsupported by ``metal_call``.

    Metal compilation and dispatch failures are raised by the runtime instead.
    """
