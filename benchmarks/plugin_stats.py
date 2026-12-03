"""What the benchmark files share.

The metal plugin's counters per benchmarked call (nothing on other backends),
the normwise error of a checked result, and a cooperative Pallas kernel
compiled for direct dispatch with its launch geometry. An MLX environment
imports this without jax or palladium, so those imports are local.
"""

from __future__ import annotations

import os
from typing import Any

import mew
import numpy as np


def on_metal() -> bool:
    """Whether this process's default JAX device is the metal plugin."""
    if os.environ.get("BENCH_BACKEND") == "mlx":
        return False
    try:
        import jax
    except ImportError:
        return False
    return jax.devices()[0].platform == "metal"


def reset() -> None:
    """Zero the counters before the timed calls."""
    if on_metal():
        from palladium import _pjrt

        _pjrt.stats(reset=True)


def report(state: mew.State, calls: int, wall: float | None = None) -> None:
    """Set the counters of `calls` finished calls on `state`.

    Per call: ``gpu_us`` (GPU busy time), ``launches``, ``encode_us`` and
    ``throttle_us`` (host time in Execute, encoding and waiting for the
    in-flight bound) and ``pool_misses`` (new MTLBuffers). With `wall`, the
    seconds the calls took, also ``gpu_fraction``, GPU busy time over wall
    time. Wall time well above ``gpu_us`` is host or allocation cost.
    """
    if not calls or not on_metal():
        return
    from palladium import _pjrt

    s = _pjrt.stats(reset=True)
    state.set_counter("gpu_us", s["gpu_busy_seconds"] / calls * 1e6)
    state.set_counter("launches", s["launches"] / calls)
    state.set_counter("encode_us", s["encode_seconds"] / calls * 1e6)
    state.set_counter("throttle_us", s["throttle_seconds"] / calls * 1e6)
    state.set_counter("pool_misses", s["pool_misses"] / calls)
    if wall:
        state.set_counter("gpu_fraction", s["gpu_busy_seconds"] / wall)


def normwise_error(actual, expected) -> float:
    """``max|actual - expected| / max|expected|``, computed in float64."""
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    return float(np.abs(actual - expected).max() / np.abs(expected).max())


def cooperative_kernel(
    kernel, *shapes, **pallas_kwargs
) -> tuple[Any, tuple[int, int, int], tuple[int, int, int]]:
    """Compile a cooperative Pallas kernel for direct dispatch with `_runtime.run`.

    Parameters
    ----------
    kernel : callable
        Pallas kernel, with `pallas_kwargs` the keywords of ``pl.pallas_call``;
        or, without keywords, a call that is staged already, such as
        ``pl.kernel``'s.
    *shapes : jax.ShapeDtypeStruct
        Input shapes and dtypes.

    Returns
    -------
    kernel : palladium._runtime.Kernel
        The compiled entry point.
    grid, threadgroup : tuple of int
        Thread counts and group size of the launch, as `metal_call` computes
        them (`palladium.launch.launch_geometry`).
    """
    from jax.experimental import pallas as pl

    import palladium
    from palladium import _runtime
    from palladium.launch import adopt_params, launch_geometry

    params = adopt_params(pallas_kwargs.get("compiler_params"))
    staged = pl.pallas_call(kernel, **pallas_kwargs) if pallas_kwargs else kernel
    spec = palladium.trace(staged, *shapes)
    source = palladium.emit_msl(spec, dot_general=params.dot_general, program=params.program)
    grid, threadgroup = launch_geometry(spec, source, None)
    assert threadgroup is not None, "cooperative kernels declare their threadgroup width"
    return _runtime.Kernel(source, spec.name), grid, threadgroup
