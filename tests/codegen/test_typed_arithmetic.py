"""Numerical boundaries for typed lowering, log2 and one_minus_square."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

import palladium


def call_for(op, *args, mode=palladium.MathMode.SAFE):
    def kernel(*refs):
        *inputs, out = refs
        out[...] = op(*(ref[...] for ref in inputs))

    shape = jax.eval_shape(op, *args)
    return palladium.metal_call(
        kernel, out_shape=shape, compiler_params=palladium.CompilerParams(math_mode=mode)
    )


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
@pytest.mark.parametrize("op", [jax.lax.min, jax.lax.max, jax.lax.div, jax.lax.rem])
def test_integer_binary_edges(metal_device, dtype, op):
    """Compare integer extrema, division, and remainder with the interpreter at zero divisors and
    dtype limits."""
    limits = np.iinfo(dtype)
    x = np.array([limits.min, limits.max, 2**24 + 1, 2**24 + 3, 0, 1, 7], dtype)
    y = np.array([limits.max, 0, 2**24, 2**24 + 2, 0, 0, 3], dtype)
    call = call_for(op, x, y)
    np.testing.assert_array_equal(call(x, y), call.interpret(x, y))


@pytest.mark.parametrize(
    ("dtype", "op"),
    [
        (np.uint32, lambda x: jax.lax.div(x + np.uint32(4294967295), np.uint32(3000000000))),
        (np.int32, lambda x: (x - np.int32(-2147483648) < 0).astype(np.int32)),
    ],
)
def test_wide_integer_literals_wrap_in_fused_expressions(metal_device, dtype, op):
    """A literal outside int's range must keep its 32-bit type: fused into its
    consumer, the sum is never stored, so nothing else would wrap it."""
    x = (np.arange(8) * 600000000 % 2**31).astype(dtype)
    call = call_for(op, x)
    np.testing.assert_array_equal(call(x), call.interpret(x))


@pytest.mark.parametrize("scalar", [False, True])
def test_signed_overflow_division_abs(metal_device, scalar):
    """Check int32 minimum-value absolute and division overflow for scalar and array storage."""
    x = np.array(-2147483648 if scalar else [-2147483648, -7, -1, 0, 1], np.int32)
    for op in (jnp.abs, lambda x: jax.lax.div(x, np.int32(-1))):
        call = call_for(op, x)
        np.testing.assert_array_equal(call(x), call.interpret(x))


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
@pytest.mark.parametrize(
    "op", [jax.lax.shift_right_logical, jax.lax.shift_right_arithmetic, jax.lax.shift_left]
)
def test_shift_boundaries_and_broadcast(metal_device, dtype, op):
    """Compare broadcast shifts with the interpreter at negative, word-size, and oversized shift
    counts."""
    x = np.array([0, 1, np.iinfo(dtype).max, np.iinfo(dtype).min], dtype)[:, None]
    counts = [0, 1, 30, 31, 32, 33, np.iinfo(dtype).max]
    if dtype == np.int32:
        counts.append(-1)
        x = np.concatenate((x, np.array([[-1], [-2]], dtype)))
    y = np.array(counts, dtype)[None, :]
    call = call_for(op, x, y)
    np.testing.assert_array_equal(call(x, y), call.interpret(x, y))


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.float16, jnp.bfloat16, np.float32])
@pytest.mark.parametrize("axis", [None, 1, ()])
@pytest.mark.parametrize("op", [jnp.min, jnp.max])
def test_typed_reduction(metal_device, dtype, axis, op):
    """Compare dtype-specific extrema reductions with the interpreter across axes, empty axes, and
    special values."""
    if np.dtype(dtype).kind in "iu":
        limits = np.iinfo(dtype)
        x = np.array([[limits.min, limits.max, 2**24 + 1], [2**24 + 3, 0, 7]], dtype)
    else:
        x = np.array([[-np.inf, -2.5, 0], [np.inf, 0.5, np.nan]], dtype)
    fn = lambda x: op(x, axis=axis)
    call = call_for(fn, x)
    np.testing.assert_array_equal(
        np.asarray(call(x), np.float64), np.asarray(call.interpret(x), np.float64)
    )


@pytest.mark.parametrize("op", [jnp.minimum, jnp.maximum])
def test_float_extrema_nan_and_zero(metal_device, op):
    """Check floating extrema for NaN propagation and signed-zero ties against the SAFE-math
    interpreter."""
    x = np.array([np.nan, 1, -0.0, 0.0, -np.inf, np.inf], np.float32)
    y = np.array([1, np.nan, 0.0, -0.0, np.inf, -np.inf], np.float32)
    call = call_for(op, x, y)
    got, want = call(x, y), np.asarray(call.interpret(x, y))
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.signbit(got[2:4]), np.signbit(want[2:4]))


@pytest.mark.parametrize("dtype", [np.float32, np.float16, jnp.bfloat16])
@pytest.mark.parametrize("mode", [palladium.MathMode.SAFE, palladium.MathMode.FAST])
@pytest.mark.parametrize("op", [jax.lax.one_minus_square, jnp.log2])
def test_log2_and_one_minus_square_near_their_boundaries(metal_device, dtype, mode, op):
    """Compare log2 and one_minus_square with the interpreter across floating dtypes and math
    modes."""
    eps = float(jnp.finfo(dtype).eps)
    values = [-1 - eps, -1, -1 + eps / 2, -eps / 4, 0, eps / 4, 1 - eps / 2, 1, 1 + eps, 2]
    if op is jnp.log2:
        values = [eps, 0.125, 0.5, 1, 1 + eps, 2, 8, 16]
    x = np.array(values, dtype)
    call = call_for(op, x, mode=mode)
    np.testing.assert_allclose(
        np.asarray(call(x), np.float32),
        np.asarray(call.interpret(x), np.float32),
        rtol=2 * eps,
        atol=eps**2,
    )


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
def test_integer_one_minus_square(metal_device, dtype):
    """Compare integer one_minus_square with the interpreter at overflow-prone and boundary values."""
    x = np.array([np.iinfo(dtype).min, np.iinfo(dtype).max, 0, 1, 2, 65537], dtype)
    call = call_for(jax.lax.one_minus_square, x)
    np.testing.assert_array_equal(call(x), call.interpret(x))


def test_tanh_ad_in_control_flow(metal_device):
    """Compare first/second tanh derivatives staged through a loop and conditional with the
    interpreter."""
    # Differentiate twice, then stage through both scan and cond.
    derivative = jax.grad(lambda x: jnp.tanh(x))
    second = jax.grad(derivative)

    def op(x):
        return jax.lax.fori_loop(0, 2, lambda i, y: jax.lax.cond(i == 0, derivative, second, y), x)

    x = np.array(0.3, np.float32)
    call = call_for(op, x)
    np.testing.assert_allclose(call(x), call.interpret(x), rtol=2e-6)


@pytest.mark.parametrize("op", [jax.lax.min, jax.lax.max])
def test_integer_scalar_literal(metal_device, op):
    """Check integer min/max with scalar literals above float32's exact-integer range."""
    x = np.array([2**24 + 1, 2**24 + 3], np.int32)
    call = call_for(lambda x: op(x, np.int32(2**24)), x)
    np.testing.assert_array_equal(call(x), call.interpret(x))


@pytest.mark.parametrize("op", [jax.lax.one_minus_square, jnp.log2])
def test_log2_and_one_minus_square_special_values(metal_device, op):
    """Compare log2 and one_minus_square at infinities, NaNs, signed zeros, and domain boundaries."""
    x = np.array([-np.inf, -2, -1, -0.0, 0.0, 1, 2, np.inf, np.nan], np.float32)
    call = call_for(op, x)
    np.testing.assert_array_equal(call(x), call.interpret(x))


_NARROW_OPS = {
    "exp": jax.lax.exp,
    "sqrt": jax.lax.sqrt,
    "abs": jax.lax.abs,
    "floor": lambda x: jax.lax.floor(x * 4.0),
    "logistic": jax.lax.logistic,
    "reciprocal_square": lambda x: jax.lax.integer_pow(x, -2),
    "round": lambda x: jax.lax.round(x * 10.0, jax.lax.RoundingMethod.TO_NEAREST_EVEN),
    "pow": lambda x: jax.lax.pow(x, x),
    # The float literal in the fused operand must not widen it past its type.
    "atan2": lambda x: jax.lax.atan2(x, x + 1.0),
}


@pytest.mark.parametrize("dtype", [np.float16, jnp.bfloat16])
@pytest.mark.parametrize("op", sorted(_NARROW_OPS))
def test_narrow_floats_through_float_valued_functions(metal_device, dtype, op):
    """Metal's math functions and float literals yield float, which bfloat does
    not accept implicitly and which makes mixed half calls ambiguous."""
    x = np.linspace(0.1, 0.9, 8).astype(dtype)
    call = call_for(_NARROW_OPS[op], x)
    got, want = np.asarray(call(x), np.float32), np.asarray(call.interpret(x), np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.float32])
def test_minmax_pair(metal_device, dtype):
    """Compare both outputs of jnp.minmax with the interpreter for integer and float input arrays."""

    def kernel(x, lo, hi):
        lo[...], hi[...] = jnp.minmax(x[...])

    x = np.array([1, 2**24 + 1, 7, 2**24 + 3], dtype)
    scalar = jax.ShapeDtypeStruct((), dtype)
    call = palladium.metal_call(
        kernel,
        out_shape=(scalar, scalar),
        compiler_params=palladium.CompilerParams(math_mode=palladium.MathMode.SAFE),
    )
    np.testing.assert_array_equal(call(x), call.interpret(x))


@pytest.mark.parametrize("op", [jax.lax.min, jax.lax.max])
def test_boolean_extrema(metal_device, op):
    """Compare boolean min/max with the interpreter for every pair of truth values."""
    x, y = np.array([False, False, True, True]), np.array([False, True, False, True])
    call = call_for(op, x, y)
    np.testing.assert_array_equal(call(x, y), call.interpret(x, y))


def test_log2_emits_the_precise_function_without_a_device():
    """Check that log2 of one_minus_square emits precise::log2 without requiring GPU dispatch."""

    def kernel(x, out):
        out[...] = jnp.log2(jax.lax.one_minus_square(x[...]))

    arg = jax.ShapeDtypeStruct((4,), np.float32)
    source = palladium.debug_msl(kernel, arg, out_shape=arg)
    assert "precise::log2" in source


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
def test_integer_extrema_do_not_lower_via_float(dtype):
    """Check that integer min/max source uses neither floating extrema nor infinity identities."""

    def kernel(x, out):
        out[...] = jnp.max(jnp.minimum(x[...], dtype(7)))

    source = palladium.debug_msl(
        kernel, jax.ShapeDtypeStruct((4,), dtype), out_shape=jax.ShapeDtypeStruct((), dtype)
    )
    assert "fmin(" not in source and "fmax(" not in source
    assert "INFINITY" not in source


def _exp_tanh_source(**pallas_kwargs) -> str:
    def kernel(x, out):
        out[...] = jnp.tanh(jnp.exp(x[...]))

    arg = jax.ShapeDtypeStruct((4,), np.float32)
    return palladium.debug_msl(kernel, arg, out_shape=arg, **pallas_kwargs)


@pytest.mark.parametrize("mode", [palladium.MathMode.FAST, palladium.MathMode.RELAXED])
def test_approximate_math_modes_take_the_plain_functions(mode):
    """A kernel that asks for approximate arithmetic gets Metal's plain exp and tanh,
    inside the helper that repairs tanh's range as well; FAST is the default."""
    source = _exp_tanh_source(compiler_params=palladium.CompilerParams(math_mode=mode))
    assert "precise::" not in source
    assert "pd_tanh(float(" in source and "exp(" in source
    if mode == palladium.MathMode.FAST:
        assert source == _exp_tanh_source()


def test_safe_math_keeps_the_precise_functions():
    """SAFE math is the request for accuracy: exp and tanh stay within 3 ulp."""
    params = palladium.CompilerParams(math_mode=palladium.MathMode.SAFE)
    source = _exp_tanh_source(compiler_params=params)
    assert "precise::exp(" in source and "precise::tanh(" in source


def test_the_emitter_rejects_an_unknown_math_mode():
    def kernel(x, out):
        out[...] = jnp.exp(x[...])

    arg = jax.ShapeDtypeStruct((4,), np.float32)
    spec = palladium.trace(pl.pallas_call(kernel, out_shape=arg), arg)
    with pytest.raises(ValueError, match="math_mode"):
        palladium.emit_msl(spec, math_mode="precise")
