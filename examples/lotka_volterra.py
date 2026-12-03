"""A fixed-step RK4 Lotka-Volterra kernel: one program integrates one system.

The test of the ensemble (`tests/workloads/test_rk4_ensemble.py`) and its
benchmark (`benchmarks/bench_rk4_ensemble.py`) share it.
"""

import jax

DT, STEPS = 0.01, 500


def rk4_step(x, y, a, b, c, d):
    """Advance one or many Lotka-Volterra systems by one time step.

    Parameters
    ----------
    x, y : scalar or array-like
        Prey and predator populations with broadcast-compatible shapes.
    a, b, c, d : scalar or array-like
        Growth, predation, predator-growth, and decay rates.

    Returns
    -------
    tuple
        Updated prey and predator values after one DT-sized classical RK4 step.
    """

    def rhs(x, y):
        return a * x - b * x * y, c * x * y - d * y

    k1x, k1y = rhs(x, y)
    k2x, k2y = rhs(x + 0.5 * DT * k1x, y + 0.5 * DT * k1y)
    k3x, k3y = rhs(x + 0.5 * DT * k2x, y + 0.5 * DT * k2y)
    k4x, k4y = rhs(x + DT * k3x, y + DT * k3y)
    return (
        x + DT / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        y + DT / 6.0 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
    )


def lv_kernel(x_ref, y_ref, a_ref, b_ref, c_ref, d_ref, xo_ref, yo_ref):
    """Integrate each program's Lotka-Volterra system over STEPS steps.

    Parameters
    ----------
    x_ref, y_ref : Ref
        Initial population blocks.
    a_ref, b_ref, c_ref, d_ref : Ref
        Per-system model parameter blocks.
    xo_ref, yo_ref : Ref
        Final population output blocks.

    Notes
    -----
    STEPS and DT are module constants; no intermediate trajectory is returned.
    """
    params = a_ref[...], b_ref[...], c_ref[...], d_ref[...]
    x, y = jax.lax.fori_loop(
        0, STEPS, lambda _, xy: rk4_step(xy[0], xy[1], *params), (x_ref[...], y_ref[...])
    )
    xo_ref[...] = x
    yo_ref[...] = y
