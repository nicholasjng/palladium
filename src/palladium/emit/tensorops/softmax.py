"""One step of the online softmax, for the cooperative attention lowering.

The attention recognizer accepts only kernels whose scan body is exactly this
update of each query row's running maximum, sum and weighted values over one
key tile, so the emitters write it directly:

    block_max = max(scores)                  scores scaled, future keys at -inf
    new_max   = max(old_max, block_max)
    old_scale = old_sum > 0 ? exp(old_max - new_max) : 0
    p         = exp(scores - new_max)
    new_sum   = old_scale * old_sum + sum(p)
    values    = old_scale * values           the caller then adds p @ V

Metal's `max` drops a NaN operand, but a NaN score also reaches `p` and the
sum, so the row is NaN either way.
"""

from __future__ import annotations

from palladium.emit.core import Cursor

from ._shared import UNROLL


def _old_scale(old_max: str, new_max: str, old_sum: str) -> str:
    return f"(0.0f < {old_sum}) ? exp({old_max} - {new_max}) : 0.0f"


def emit_online_softmax_fragments(
    cursor: Cursor,
    scale: str,
    *,
    columns: int,
    width: int,
    fragment_rows: int,
    causal: tuple[str, str, str] | None = None,
) -> None:
    """Emit one update on scores held in 8x8 register fragments.

    Parameters
    ----------
    scale : str
        MSL score-scale expression.
    columns, width : int
        Columns of the score tile and of the weighted-value accumulator.
    fragment_rows : int
        Fragment rows this SIMD group owns.
    causal : tuple of str or None, optional
        For a causal mask: a SIMD-group-uniform condition under which the block
        needs masking, then the key position of element `c` of fragment `j` and
        the query position of fragment row `i`, as MSL over `i`, `j` and `c`.

    Notes
    -----
    Expects `_s[i][j]` (scores, overwritten with probabilities) and `_o[i][d]`
    (weighted values, rescaled) as `vec<float, 2>` fragments, and per-lane row
    state `_m[i]`, `_l[i]`. A lane holds two adjacent elements of one row of each
    fragment, and the four lanes sharing that row differ in lane bits 0 and 3,
    so row reductions finish with two shuffles. No threadgroup memory is involved.
    """
    elements = (
        f"{UNROLL} for (short j = 0; j < {columns // 8}; ++j) "
        f"{UNROLL} for (short c = 0; c < 2; ++c)"
    )
    with cursor.block(f"{UNROLL} for (short i = 0; i < {fragment_rows}; ++i)"):
        with cursor.block(elements):
            cursor.emit(f"_s[i][j][c] = (_s[i][j][c] * {scale});")
        if causal is not None:
            needed, key, query = causal
            with cursor.block(f"if ({needed})"), cursor.block(elements):
                cursor.emit(f"_s[i][j][c] = ({key}) <= ({query}) ? _s[i][j][c] : -INFINITY;")
        cursor.emit("float block_max = -INFINITY;")
        with cursor.block(elements):
            cursor.emit("block_max = max(block_max, _s[i][j][c]);")
        for mask in (1, 8):
            cursor.emit(f"block_max = max(block_max, simd_shuffle_xor(block_max, {mask}));")
        cursor.emit("const float new_max = max(_m[i], block_max);")
        cursor.emit(f"const float old_scale = {_old_scale('_m[i]', 'new_max', '_l[i]')};")
        cursor.emit("float block_sum = 0.0f;")
        with cursor.block(elements):
            cursor.emit("_s[i][j][c] = exp((_s[i][j][c] - new_max));")
            cursor.emit("block_sum = (block_sum + _s[i][j][c]);")
        for mask in (1, 8):
            cursor.emit(f"block_sum = (block_sum + simd_shuffle_xor(block_sum, {mask}));")
        cursor.emit("_l[i] = ((old_scale * _l[i]) + block_sum);")
        cursor.emit("_m[i] = new_max;")
        with cursor.block(
            f"{UNROLL} for (short d = 0; d < {width // 8}; ++d) "
            f"{UNROLL} for (short c = 0; c < 2; ++c)"
        ):
            cursor.emit("_o[i][d][c] = (old_scale * _o[i][d][c]);")
