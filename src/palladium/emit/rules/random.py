"""Threefry-2x32-20 random bits and fold_in."""

from __future__ import annotations

from jax.extend.core import JaxprEqn

from palladium.emit.core import Cursor, CVal, Environment, declare, rule
from palladium.emit.numeric import THREEFRY
from palladium.errors import EmitError


def _emit_threefry2x32(cursor: Cursor, key: CVal, counter: str) -> str:
    """Emit uint2 bits = threefry2x32(key, (0, counter)); return the name of `bits`."""
    function = cursor.require(*THREEFRY)
    bits = cursor.fresh("_bits")
    words = f"uint2({key.at('0')}, {key.at('1')})"
    cursor.emit(f"uint2 {bits} = {function}({words}, uint2(0u, {counter}));")
    return bits


@rule("random_bits")
def _rule_random_bits(env: Environment, cursor: Cursor, eqn: JaxprEqn) -> None:
    """`jax.random.bits`: one Threefry-2x32-20 hash per output element.

    The counter is (0, flat row-major index), matching jax's construction
    for any shape under 2**32 elements.
    """
    if eqn.params["bit_width"] != 32:
        raise EmitError("random_bits: only bit_width=32 is implemented")

    key = env.val(eqn.invars[0])
    dst = declare(env, cursor, eqn.outvars[0])

    with cursor.loop(dst.size) as idx:
        bits = _emit_threefry2x32(cursor, key, idx)
        cursor.emit(f"{dst.at(idx)} = {bits}.x ^ {bits}.y;")


@rule("random_fold_in")
def _rule_random_fold_in(env: Environment, cursor: Cursor, eqn: JaxprEqn) -> None:
    """`jax.random.fold_in`: a fresh key from `(key, data)`, the same
    Threefry-2x32-20 hash seeded with (0, data) in place of a counter.
    Matches `jax.random.fold_in`'s `key_data` output.
    """
    key = env.val(eqn.invars[0])
    data = env.val(eqn.invars[1])
    bits = _emit_threefry2x32(cursor, key, data.expr)

    # The result is typed as a key, whose data is two words.
    key = env.bind(eqn.outvars[0], cursor.allocate("uint", (2,)))
    cursor.emit(f"{key.at('0')} = {bits}.x;")
    cursor.emit(f"{key.at('1')} = {bits}.y;")
