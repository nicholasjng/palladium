"""Complex tensors, lowered to float tensors while the graph is imported.

A ``complex<f32>`` tensor of shape S is a float32 node of shape ``(*S, 2)``,
real part first: the layout of the buffer itself, so parameters and results
need no conversion and kernels never see a complex element. Structural ops and
sums apply to the two parts alike; products, quotients and the elementary
functions are written out in real arithmetic; ``stablehlo.fft`` becomes
``log2 n`` stored passes of a Stockham transform, through Bluestein's
convolution for lengths that are not powers of two.
"""

from __future__ import annotations

import math

import numpy as np
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo

from palladium.stablehlo.graph import (
    Constant,
    Node,
    Op,
    Parameter,
    ReductionResult,
    VariadicReduce,
    _attributes,
    _convolution,
    printed_elements,
)
from palladium.stablehlo.program import UnsupportedProgram

__all__ = ["is_complex", "lower", "partwise"]

F32 = np.dtype(np.float32)
BOOL = np.dtype(np.bool_)


def is_complex(value: ir.Value) -> bool:
    """Whether an IR value is a tensor of complex elements."""
    return "complex<" in str(value.type)


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------


def _op(name: str, operands: list[Node], shape: tuple[int, ...], dtype=F32, **attributes) -> Op:
    return Op(name, operands, dtype, tuple(shape), attributes)


def _each(name: str, *operands: Node) -> Op:
    """An elementwise float op of operands of one shape."""
    return _op(name, list(operands), operands[0].shape)


def _splat(value: float, shape: tuple[int, ...]) -> Constant:
    return Constant(F32, tuple(shape), float(value))


def _array(values: np.ndarray) -> Constant:
    values = np.ascontiguousarray(values, np.float32)
    return Constant(F32, values.shape, None, values)


def _reshape(x: Node, shape: tuple[int, ...]) -> Node:
    return x if x.shape == tuple(shape) else _op("reshape", [x], shape, x.dtype)


def _take(x: Node, axis: int, index: int) -> Node:
    """`x` at `index` along `axis`, without that axis."""
    rank = len(x.shape)
    start = [index if d == axis else 0 for d in range(rank)]
    kept = tuple(1 if d == axis else n for d, n in enumerate(x.shape))
    one = _op("slice", [x], kept, x.dtype, start=start, strides=[1] * rank)
    return _reshape(one, x.shape[:axis] + x.shape[axis + 1 :])


def _stack(parts: list[Node], axis: int) -> Node:
    """`parts` of one shape along a new `axis`."""
    shape = parts[0].shape
    lifted = [_reshape(p, (*shape[:axis], 1, *shape[axis:])) for p in parts]
    return _op(
        "concatenate",
        lifted,
        (*shape[:axis], len(parts), *shape[axis:]),
        parts[0].dtype,
        dim=axis,
    )


def _real(z: Node) -> Node:
    return _take(z, len(z.shape) - 1, 0)


def _imag(z: Node) -> Node:
    return _take(z, len(z.shape) - 1, 1)


def _pair(real: Node, imag: Node) -> Node:
    return _stack([real, imag], len(real.shape))


def _parts(z: Node) -> tuple[Node, Node]:
    return _real(z), _imag(z)


def _conj(z: Node) -> Node:
    real, imag = _parts(z)
    return _pair(real, _each("negate", imag))


def _scaled(z: Node, factor: float) -> Node:
    return _each("multiply", z, _splat(factor, z.shape))


def _product(a: Node, b: Node) -> Node:
    ar, ai = _parts(a)
    br, bi = _parts(b)
    return _pair(
        _each("subtract", _each("multiply", ar, br), _each("multiply", ai, bi)),
        _each("add", _each("multiply", ar, bi), _each("multiply", ai, br)),
    )


def _quotient(a: Node, b: Node) -> Node:
    ar, ai = _parts(a)
    br, bi = _parts(b)
    norm = _each("add", _each("multiply", br, br), _each("multiply", bi, bi))
    real = _each("add", _each("multiply", ar, br), _each("multiply", ai, bi))
    imag = _each("subtract", _each("multiply", ai, br), _each("multiply", ar, bi))
    return _pair(_each("divide", real, norm), _each("divide", imag, norm))


def _compare(direction: str, a: Node, b: Node) -> Op:
    return _op("compare", [a, b], a.shape, BOOL, direction=direction, total=False)


def _select(condition: Node, a: Node, b: Node) -> Op:
    return _op("select", [condition, a, b], a.shape)


def _modulus(z: Node) -> Node:
    """|z| without overflow of the squares: the larger part times
    sqrt(1 + ratio^2). Equal parts, zeros and infinities among them, have
    ratio one."""
    real, imag = (_each("abs", part) for part in _parts(z))
    large, small = _each("maximum", real, imag), _each("minimum", real, imag)
    one = _splat(1.0, large.shape)
    ratio = _select(_compare("eq", large, small), one, _each("divide", small, large))
    return _each(
        "multiply", large, _each("sqrt", _each("add", one, _each("multiply", ratio, ratio)))
    )


def _exp(z: Node) -> Node:
    real, imag = _parts(z)
    magnitude = _each("exponential", real)
    return _pair(
        _each("multiply", magnitude, _each("cosine", imag)),
        _each("multiply", magnitude, _each("sine", imag)),
    )


def _log(z: Node) -> Node:
    real, imag = _parts(z)
    return _pair(_each("log", _modulus(z)), _each("atan2", imag, real))


def _sqrt(z: Node) -> Node:
    """The principal root: with t = sqrt((|z| + |re|) / 2), it is
    (t, im / 2t) right of the imaginary axis and (|im| / 2t, ±t) left of it."""
    real, imag = _parts(z)
    shape = real.shape
    zero, half = _splat(0.0, shape), _splat(0.5, shape)
    t = _each("sqrt", _each("multiply", half, _each("add", _modulus(z), _each("abs", real))))
    other = _each("divide", _each("multiply", half, _each("abs", imag)), t)
    other = _select(_compare("eq", t, zero), zero, other)
    negative = _compare("lt", imag, zero)
    right = _compare("ge", real, zero)
    signed = lambda x: _select(negative, _each("negate", x), x)
    return _pair(_select(right, t, other), _select(right, signed(other), signed(t)))


def _hyperbolic(x: Node) -> tuple[Node, Node]:
    """cosh and sinh, the latter through expm1 to stay exact near zero."""
    half = _splat(0.5, x.shape)
    minus = _each("negate", x)
    cosh = _each(
        "multiply", half, _each("add", _each("exponential", x), _each("exponential", minus))
    )
    sinh = _each(
        "multiply",
        half,
        _each("subtract", _each("exponential_minus_one", x), _each("exponential_minus_one", minus)),
    )
    return cosh, sinh


def _sine(z: Node) -> Node:
    real, imag = _parts(z)
    cosh, sinh = _hyperbolic(imag)
    return _pair(
        _each("multiply", _each("sine", real), cosh),
        _each("multiply", _each("cosine", real), sinh),
    )


def _cosine(z: Node) -> Node:
    real, imag = _parts(z)
    cosh, sinh = _hyperbolic(imag)
    return _pair(
        _each("multiply", _each("cosine", real), cosh),
        _each("negate", _each("multiply", _each("sine", real), sinh)),
    )


def _one_more(z: Node) -> Node:
    real, imag = _parts(z)
    return _pair(_each("add", real, _splat(1.0, real.shape)), imag)


def _expm1(z: Node) -> Node:
    """exp(z) - 1 with the real part as expm1(re) cos(im) - 2 sin(im / 2)^2,
    which does not cancel near zero."""
    real, imag = _parts(z)
    half = _each("sine", _scaled(imag, 0.5))
    lost = _scaled(_each("multiply", half, half), 2.0)
    return _pair(
        _each(
            "subtract",
            _each("multiply", _each("exponential_minus_one", real), _each("cosine", imag)),
            lost,
        ),
        _each("multiply", _each("exponential", real), _each("sine", imag)),
    )


def _log1p(z: Node) -> Node:
    """log(1 + z): half log1p(re (2 + re) + im^2), the square of |1 + z| less one."""
    real, imag = _parts(z)
    one, two = _splat(1.0, real.shape), _splat(2.0, real.shape)
    excess = _each(
        "add", _each("multiply", real, _each("add", two, real)), _each("multiply", imag, imag)
    )
    return _pair(
        _scaled(_each("log_plus_one", excess), 0.5), _each("atan2", imag, _each("add", one, real))
    )


def _tanh(z: Node) -> Node:
    """(sinh 2re + i sin 2im) / (cosh 2re + cos 2im); past |re| = 20 the
    hyperbolic terms overflow and the value is ±1 to float32."""
    real, imag = (_scaled(part, 2.0) for part in _parts(z))
    cosh, sinh = _hyperbolic(real)
    shape = real.shape
    zero, one = _splat(0.0, shape), _splat(1.0, shape)
    denominator = _each("add", cosh, _each("cosine", imag))
    large = _compare("gt", _each("abs", real), _splat(40.0, shape))
    unit = _select(_compare("lt", real, zero), _each("negate", one), one)
    return _pair(
        _select(large, unit, _each("divide", sinh, denominator)),
        _select(large, zero, _each("divide", _each("sine", imag), denominator)),
    )


def _tan(z: Node) -> Node:
    """-i tanh(i z)."""
    real, imag = _parts(z)
    a, b = _parts(_tanh(_pair(_each("negate", imag), real)))
    return _pair(b, _each("negate", a))


def _sign(z: Node) -> Node:
    """z / |z|, and zero for zero."""
    modulus = _modulus(z)
    zero = _splat(0.0, modulus.shape)
    is_zero = _compare("eq", modulus, zero)
    return _pair(*(_select(is_zero, zero, _each("divide", part, modulus)) for part in _parts(z)))


def _reciprocal(z: Node) -> Node:
    return _quotient(_pair(_splat(1.0, z.shape[:-1]), _splat(0.0, z.shape[:-1])), z)


def _power(a: Node, b: Node) -> Node:
    """exp(b log a), and zero for a zero base."""
    result = _exp(_product(b, _log(a)))
    zero = _splat(0.0, a.shape[:-1])
    is_zero = _compare("eq", _modulus(a), zero)
    return _pair(*(_select(is_zero, zero, part) for part in _parts(result)))


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------


def _constant(op, shape: tuple[int, ...]) -> Node:
    """A complex constant from its printed form: the Python bindings do not
    read complex element attributes."""
    values = printed_elements(op, F32)
    count = math.prod(shape)
    if values.size == 2 and count != 2:
        scalar_shape = shape[:-1]
        return _pair(_splat(values[0], scalar_shape), _splat(values[1], scalar_shape))
    if values.size != count:
        raise UnsupportedProgram("metal: a complex constant could not be read")
    return _array(values.reshape(shape))


# --------------------------------------------------------------------------
# Fourier transforms
# --------------------------------------------------------------------------


def _stored(z: Node) -> Node:
    """`z` computed into a buffer: a pass of a transform reads two elements
    of the pass before, and fused they would double per pass."""
    return _op("materialize", [z], z.shape)


def _twiddles(angles: np.ndarray) -> Node:
    return _array(np.stack([np.cos(angles), np.sin(angles)], axis=-1))


def _broadcast(constant: Node, shape: tuple[int, ...]) -> Node:
    """A constant over the trailing axes of `shape`."""
    first = len(shape) - len(constant.shape)
    return _op("broadcast_in_dim", [constant], shape, dims=list(range(first, len(shape))))


def _power_of_two(z: Node) -> Node:
    """The transform along the last tensor axis, a power of two long.

    Stockham's form: every pass maps (2, l, m) to (l, 2, m), sum and
    twiddled difference of the two halves, so the result comes out in order
    with no bit reversal."""
    *batch, n, _ = z.shape
    rank = len(batch)
    half, width = n // 2, 1
    while half >= 1:
        x = _reshape(z, (*batch, 2, half, width, 2))
        low, high = _take(x, rank, 0), _take(x, rank, 1)
        total, difference = _each("add", low, high), _each("subtract", low, high)
        if half > 1:
            angles = -math.pi * np.arange(half, dtype=np.float64) / half
            twiddle = _twiddles(angles[:, None])  # (half, 1, 2)
            difference = _product(difference, _broadcast(twiddle, difference.shape))
        z = _stored(_reshape(_stack([total, difference], rank + 1), (*batch, n, 2)))
        half, width = half // 2, width * 2
    return z


def _bluestein(z: Node) -> Node:
    """The transform along the last tensor axis of any length n, as a
    convolution with a chirp, itself two transforms of a power of two."""
    *batch, n, _ = z.shape
    size = 1 << (2 * n - 2).bit_length()
    index = np.arange(n, dtype=np.int64)
    angles = -math.pi * ((index * index) % (2 * n)) / n
    chirp = _broadcast(_twiddles(angles), z.shape)
    rank = len(z.shape)
    padded = _op(
        "pad",
        [_product(z, chirp), Constant(F32, (), 0.0)],
        (*batch, size, 2),
        low=[0] * rank,
        interior=[0] * rank,
    )
    kernel = np.zeros(size, np.complex128)
    kernel[:n] = np.exp(-1j * angles)
    kernel[size - n + 1 :] = kernel[1:n][::-1]
    spectrum = np.fft.fft(kernel)
    filter_ = _array(np.stack([spectrum.real, spectrum.imag], axis=-1))
    product = _product(_power_of_two(padded), _broadcast(filter_, padded.shape))
    convolved = _scaled(_conj(_power_of_two(_conj(product))), 1.0 / size)
    head = _op("slice", [convolved], z.shape, start=[0] * rank, strides=[1] * rank)
    return _product(head, chirp)


def _transform(z: Node, axis: int, inverse: bool) -> Node:
    """The discrete Fourier transform of `z` along tensor axis `axis`."""
    n = z.shape[axis]
    if n <= 1:
        return z
    rank = len(z.shape) - 1
    last = axis == rank - 1
    if not last:
        perm = [d for d in range(rank) if d != axis] + [axis, rank]
        z = _op("transpose", [z], tuple(z.shape[d] for d in perm), perm=perm)
    if inverse:
        z = _conj(z)
    z = _power_of_two(z) if n & (n - 1) == 0 else _bluestein(z)
    if inverse:
        z = _scaled(_conj(z), 1.0 / n)
    if not last:
        back = [perm.index(d) for d in range(rank + 1)]
        z = _op("transpose", [z], tuple(z.shape[d] for d in back), perm=back)
    return z


def _fft(op, x: Node, shape: tuple[int, ...]) -> Node:
    kind = stablehlo.FftTypeAttr(op.attributes["fft_type"]).value
    lengths = list(ir.DenseI64ArrayAttr(op.attributes["fft_length"]))
    if kind == "RFFT":
        x = _pair(x, _splat(0.0, x.shape))
    rank = len(x.shape) - 1
    axes = list(range(rank - len(lengths), rank))
    if kind in ("FFT", "IFFT"):
        for axis in axes:
            x = _transform(x, axis, kind == "IFFT")
        return x
    if kind == "RFFT":
        # The last axis first: the others then transform half of it.
        x = _transform(x, axes[-1], False)
        view = len(x.shape)
        kept = (*x.shape[:-2], lengths[-1] // 2 + 1, 2)
        x = _op("slice", [x], kept, start=[0] * view, strides=[1] * view)
        for axis in axes[:-1]:
            x = _transform(x, axis, False)
        return x
    if kind == "IRFFT":
        for axis in axes[:-1]:
            x = _transform(x, axis, True)
        # The spectrum of a real signal: the missing half is the conjugate
        # of the given one, reversed.
        n, view = lengths[-1], len(x.shape)
        mirrored = n - n // 2 - 1
        if mirrored > 0:
            start = [1 if d == view - 2 else 0 for d in range(view)]
            tail_shape = (*x.shape[:-2], mirrored, 2)
            tail = _op("slice", [x], tail_shape, start=start, strides=[1] * view)
            tail = _conj(_op("reverse", [tail], tail_shape, dims=[view - 2]))
            head_shape = (*x.shape[:-2], n // 2 + 1, 2)
            head = _op("slice", [x], head_shape, start=[0] * view, strides=[1] * view)
            x = _op("concatenate", [head, tail], (*x.shape[:-2], n, 2), dim=view - 2)
        return _real(_transform(x, axes[-1], True))
    raise UnsupportedProgram(f"metal: stablehlo.fft of type {kind} is not supported")


# --------------------------------------------------------------------------
# Ops
# --------------------------------------------------------------------------

# Ops that treat the two parts alike: each part goes through the op itself.
_PARTWISE = {
    "add",
    "subtract",
    "negate",
    "reshape",
    "transpose",
    "broadcast_in_dim",
    "concatenate",
    "slice",
    "reverse",
    "pad",
    "select",
    "gather",
    "dynamic_slice",
    "dynamic_update_slice",
    "reduce",
}

_FUNCTIONS = {
    "exponential": _exp,
    "log": _log,
    "sqrt": _sqrt,
    "sine": _sine,
    "cosine": _cosine,
    "exp2": lambda z: _exp(_scaled(z, math.log(2.0))),
    "exponential_minus_one": _expm1,
    "log_plus_one": _log1p,
    "tanh": _tanh,
    "tan": _tan,
    "sign": _sign,
    "rsqrt": lambda z: _reciprocal(_sqrt(z)),
    "logistic": lambda z: _reciprocal(_one_more(_exp(_each("negate", z)))),
}


def _reduced_product(x: Node, initial: Node, dims: list[int], shape: tuple[int, ...]) -> Node:
    """A product over `dims`: a fold of two accumulators, the body the
    product of the accumulated number and the element."""
    parameters: list[Parameter] = [Parameter(F32, ()) for _ in range(4)]
    accumulated, element = _pair(*parameters[:2]), _pair(*parameters[2:])
    body = list(_parts(_product(accumulated, element)))
    reduction = VariadicReduce(
        list(_parts(x)), list(_parts(initial)), parameters, body, tuple(dims)
    )
    return _pair(*(ReductionResult(reduction, k, F32, shape[:-1]) for k in range(2)))


def partwise(op, operands: list[Node], shape: tuple[int, ...], build) -> Node:
    """The complex result of an op that treats real and imaginary parts
    alike: `build(operands, shape)` of each part, paired."""
    flags = [is_complex(v) for v in op.operands]
    parts = [
        build(
            [_take(x, len(x.shape) - 1, k) if flag else x for x, flag in zip(operands, flags)],
            shape[:-1],
        )
        for k in range(2)
    ]
    return _pair(*parts)


def lower(op, operands: list[Node], dtype: np.dtype, shape: tuple[int, ...]) -> Node:
    """The node of a single-result op with complex operands or a complex result.

    `operands` are the nodes of the op's operands, complex ones as float
    pairs; `dtype` and `shape` are those of the result's node."""
    name = op.operation.name
    short = name.removeprefix("stablehlo.")
    flags = [is_complex(v) for v in op.operands]
    if short == "constant":
        return _constant(op, shape)
    if short == "fft":
        return _fft(op, operands[0], shape)
    if short == "real":
        return _real(operands[0])
    if short == "imag":
        return _imag(operands[0])
    if short == "complex":
        return _pair(*operands)
    if short == "iota":
        real = _op("iota", [], shape[:-1], **_attributes(op))
        return _pair(real, _splat(0.0, shape[:-1]))
    if short == "abs":
        return _modulus(operands[0])
    if short == "multiply":
        return _product(*operands)
    if short == "divide":
        return _quotient(*operands)
    if short == "power":
        return _power(*operands)
    if short in _FUNCTIONS:
        return _FUNCTIONS[short](operands[0])
    if short == "is_finite":
        real, imag = (_op("is_finite", [part], part.shape, BOOL) for part in _parts(operands[0]))
        return _op("and", [real, imag], real.shape, BOOL)
    if short == "convert":
        [x] = operands
        if flags[0] and is_complex(op.result):
            return x
        if flags[0]:
            return _op("convert", [_real(x)], shape, dtype)
        real = x if x.dtype == F32 else _op("convert", [x], x.shape)
        return _pair(real, _splat(0.0, x.shape))
    if short == "compare":
        direction = _attributes(op)["direction"]
        if direction not in ("eq", "ne"):
            raise UnsupportedProgram("metal: complex numbers have no order to compare by")
        (ar, ai), (br, bi) = _parts(operands[0]), _parts(operands[1])
        join = "and" if direction == "eq" else "or"
        return _op(join, [_compare(direction, ar, br), _compare(direction, ai, bi)], shape, BOOL)
    if short == "convolution":
        (ar, ai), (br, bi) = _parts(operands[0]), _parts(operands[1])
        conv = lambda a, b: _convolution(op, a, b)
        return _pair(
            _each("subtract", conv(ar, br), conv(ai, bi)), _each("add", conv(ar, bi), conv(ai, br))
        )
    if short == "dot_general":
        attributes = _attributes(op)
        (ar, ai), (br, bi) = _parts(operands[0]), _parts(operands[1])
        dot = lambda a, b: _op("dot_general", [a, b], shape[:-1], **attributes)
        return _pair(
            _each("subtract", dot(ar, br), dot(ai, bi)), _each("add", dot(ar, bi), dot(ai, br))
        )
    if short in _PARTWISE:
        attributes = _attributes(op)
        if short == "reduce" and attributes["reducer"] == "multiply":
            return _reduced_product(operands[0], operands[1], attributes["dims"], shape)
        if short == "reduce" and attributes["reducer"] != "add":
            raise UnsupportedProgram("metal: stablehlo.reduce of complex numbers by an order")
        return partwise(op, operands, shape, lambda xs, s: _op(short, xs, s, **attributes))
    raise UnsupportedProgram(f"metal: {name} on complex numbers is not supported yet")
