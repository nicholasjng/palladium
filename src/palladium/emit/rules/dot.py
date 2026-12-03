"""dot_general and reductions."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable

from jax.extend.core import JaxprEqn

from palladium.emit.addressing import element_strides, flat_index
from palladium.emit.core import (
    REGISTER_BYTES,
    Cursor,
    CVal,
    Environment,
    declare,
    emit_jaxpr,
    rule,
)
from palladium.emit.numeric import extremum, extremum_identity
from palladium.emit.rules.control import copy_back_carries, store_or_declare
from palladium.errors import EmitError


@rule("dot_general")
def _rule_dot_general(env: Environment, cursor: Cursor, eqn: JaxprEqn) -> None:
    """`a @ b` for non-batched operands up to rank 2.

    Scalar triple-nested loop for the plain matmul contraction (lhs dim
    1 with rhs dim 0). Rank-1 operands canonicalize to
    `(1, k)` lhs / `(k, 1)` rhs over the same flat storage, covering
    matvec, vecmat, and vecvec. Batch dims, higher rank, and other
    contraction axes are unimplemented.

    `preferred_element_type` is honored through the output aval:
    accumulation runs in the output ctype, and mixed-precision products
    are cast to it before the multiply. `k` stays innermost; an `i, k, j`
    order is slower.
    """
    (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = eqn.params["dimension_numbers"]
    if lhs_batch or rhs_batch:
        raise EmitError("dot_general: batch dims are unimplemented")

    lhs = env.val(eqn.invars[0])
    rhs = env.val(eqn.invars[1])
    if len(lhs.shape) == 1 and tuple(lhs_contract) == (0,):
        lhs = dataclasses.replace(lhs, shape=(1, lhs.shape[0]))
        lhs_contract = (1,)
    if len(rhs.shape) == 1 and tuple(rhs_contract) == (0,):
        rhs = dataclasses.replace(rhs, shape=(rhs.shape[0], 1))
    if tuple(lhs_contract) != (1,) or tuple(rhs_contract) != (0,):
        raise EmitError(
            "dot_general: only the standard matmul contraction (lhs dim 1 "
            "with rhs dim 0) is implemented"
        )
    if len(lhs.shape) != 2 or len(rhs.shape) != 2:
        raise EmitError("dot_general: only rank-1/rank-2 operands are implemented")
    m, k = lhs.shape
    k2, n = rhs.shape
    if k != k2:
        raise EmitError(f"dot_general: inner dims disagree ({k} vs {k2})")

    dst = declare(env, cursor, eqn.outvars[0])
    acc = cursor.fresh("_acc")
    with cursor.loop(m, "_mi") as i, cursor.loop(n, "_ni") as j:
        cursor.emit(f"{dst.ctype} {acc} = 0;")
        with cursor.loop(k, "_ki") as kk:
            lhs_idx = f"{i} * {k} + {kk}"
            rhs_idx = f"{kk} * {n} + {j}"
            a_elem = lhs.at(lhs_idx)
            if lhs.ctype != dst.ctype:
                # Promote before the multiply so the product accumulates
                # in the output ctype.
                a_elem = f"(({dst.ctype}){a_elem})"
            cursor.emit(f"{acc} += {a_elem} * {rhs.at(rhs_idx)};")
        cursor.emit(f"{dst.at(f'{i} * {n} + {j}')} = {acc};")


def _emit_reduce(
    env: Environment,
    cursor: Cursor,
    eqn: JaxprEqn,
    axes: Iterable[int],
    operands: list[CVal],
    inits: list[str],
    update: Callable[[list[CVal], list[CVal]], None],
) -> None:
    """Nested loops, one per kept dim, each folding the reduced dims into one
    scalar accumulator per operand, started from `inits`. `update` emits one
    step from the accumulators and the current elements. `axes` may be any
    subset of dims."""
    axes = set(axes)
    shape = operands[0].shape
    rank = len(shape)
    kept_dims = [d for d in range(rank) if d not in axes]
    reduced_dims = [d for d in range(rank) if d in axes]

    dsts = [
        store_or_declare(env, cursor, outvar, min_bytes=REGISTER_BYTES) for outvar in eqn.outvars
    ]
    src_strides = element_strides(shape)
    dst_strides = element_strides(dsts[0].shape)

    with cursor.loop_nest(tuple(shape[d] for d in kept_dims), "_d") as kept:
        accs = []
        for dst, init in zip(dsts, inits, strict=True):
            acc = cursor.fresh("_acc")
            cursor.emit(f"{dst.ctype} {acc} = {init};")
            accs.append(CVal(acc, (), dst.ctype))
        with cursor.loop_nest(tuple(shape[d] for d in reduced_dims), "_d") as reduced:
            index = dict(zip(kept_dims, kept)) | dict(zip(reduced_dims, reduced))
            src_idx = flat_index([(index[d], src_strides[d]) for d in range(rank)])
            elements = []
            for src in operands:
                value = src.at(src_idx)
                if src.lazy is not None:
                    # A fused input is an expression: evaluate it once.
                    value = cursor.fresh("_x")
                    cursor.emit(f"{src.ctype} {value} = {src.at(src_idx)};")
                elements.append(CVal(value, (), src.ctype))
            update(accs, elements)
        dst_idx = flat_index(list(zip(kept, dst_strides)))
        for dst, acc in zip(dsts, accs, strict=True):
            cursor.emit(f"{dst.at(dst_idx)} = {acc.expr};")


@rule("reduce_sum", "reduce_max", "reduce_min")
def _rule_reduce_named(env: Environment, cursor: Cursor, eqn: JaxprEqn) -> None:
    """`jnp.sum`, `jnp.max` and `jnp.min` over `axis`; `jnp.mean` stages as
    reduce_sum plus a `div`. Extrema use dtype-specific comparisons and
    accumulator identities."""
    src = env.val(eqn.invars[0])
    op = eqn.primitive.name.removeprefix("reduce_")

    def update(accs: list[CVal], elements: list[CVal]) -> None:
        acc, x = accs[0].expr, elements[0].expr
        combined = f"{acc} + {x}" if op == "sum" else extremum(op, src.ctype, acc, x)
        cursor.emit(f"{acc} = {combined};")

    init = "0" if op == "sum" else extremum_identity(op, src.ctype)
    _emit_reduce(env, cursor, eqn, eqn.params["axes"], [src], [init], update)


@rule("reduce")
def _rule_reduce(env: Environment, cursor: Cursor, eqn: JaxprEqn) -> None:
    """`lax.reduce` with any combiner, such as `jnp.minmax` or an argmax pair.

    The combiner jaxpr takes the accumulators then the current elements and
    is inlined once per element; its results update every accumulator at
    once, as loop carries do.
    """
    combiner = eqn.params["jaxpr"]
    if combiner.constvars:
        raise EmitError("reduce with a combiner that captures arrays is unsupported")
    count = len(eqn.outvars)

    def update(accs: list[CVal], elements: list[CVal]) -> None:
        copy_back_carries(cursor, emit_jaxpr(env, cursor, combiner, accs + elements), accs)

    _emit_reduce(
        env,
        cursor,
        eqn,
        eqn.params["dimensions"],
        [env.val(v) for v in eqn.invars[:count]],
        [env.val(v).at("0") for v in eqn.invars[count:]],
        update,
    )
