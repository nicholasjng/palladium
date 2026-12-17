"""Codegen contract for the supported Pallas online-softmax pattern."""

import dataclasses
import re

import jax
import jax.numpy as jnp
import pytest
from flash_attention import _attention, attention_call, attention_specs
from jax.experimental import pallas as pl
from jax.extend.core import Jaxpr

import palladium
from palladium.diagnostics import explain_spec
from palladium.errors import EmitError


def _spec(*, causal: bool = False, tile_q: int = 32, tile_k: int = 16, head_dim: int = 64):
    shape = (1, 32, 2, head_dim)
    call = attention_call(shape, tile_q=tile_q, tile_k=tile_k, causal=causal)
    args = (jax.ShapeDtypeStruct(shape, jnp.float32),) * 3
    return palladium.trace(call, *args)


def _cross_attention_spec(
    query_length: int = 32,
    key_length: int = 64,
    *,
    heads: int = 2,
    head_dim: int = 64,
    tile_q: int = 32,
    tile_k: int = 16,
):
    q_shape = (1, query_length, heads, head_dim)
    kv_shape = (1, key_length, heads, head_dim)
    call = attention_call(q_shape, tile_q=tile_q, tile_k=tile_k, key_length=key_length)
    args = (jax.ShapeDtypeStruct(q_shape, jnp.float32),) + (
        jax.ShapeDtypeStruct(kv_shape, jnp.float32),
    ) * 2
    return palladium.trace(call, *args)


def _replace_scan_body(spec, transform, transform_outer=None):
    eqns = list(spec.jaxpr.eqns)
    scan_index = next(i for i, eqn in enumerate(eqns) if eqn.primitive.name == "scan")
    scan = eqns[scan_index]
    body = scan.params["jaxpr"]
    body = Jaxpr(
        body.constvars,
        body.invars,
        body.outvars,
        transform(list(body.eqns)),
        body.effects,
        body.debug_info,
        body.is_high,
        body.consts,
    )
    eqns[scan_index] = scan.replace(params={**scan.params, "jaxpr": body})
    if transform_outer is not None:
        eqns = transform_outer(eqns)
    outer = Jaxpr(
        spec.jaxpr.constvars,
        spec.jaxpr.invars,
        spec.jaxpr.outvars,
        eqns,
        spec.jaxpr.effects,
        spec.jaxpr.debug_info,
        spec.jaxpr.is_high,
        spec.jaxpr.consts,
    )
    return dataclasses.replace(spec, jaxpr=outer)


@pytest.mark.parametrize(
    ("query_length", "key_length", "heads", "head_dim", "tile_k"),
    [(32, 64, 2, 64, 16), (32, 4096, 8, 16, 64)],
)
def test_tensorops_attention_supports_distinct_query_and_key_lengths(
    query_length, key_length, heads, head_dim, tile_k
):
    """Check that noncausal cooperative attention addresses and loops over keys by their own
    length."""
    spec = _cross_attention_spec(
        query_length, key_length, heads=heads, head_dim=head_dim, tile_q=32, tile_k=tile_k
    )
    source = palladium.emit_msl(spec, dot_general="tensorops")

    assert f"q_base = (group.x * {query_length} * {heads} + group.y) * {head_dim};" in source
    assert f"kv_base = (group.x * {key_length} * {heads} + group.y) * {head_dim};" in source
    assert f"k_start < {key_length}" in source


def test_tensorops_attention_matches_dataflow_after_independent_equations_reorder():
    """Check that attention recognition follows data dependencies when independent equations are
    reordered."""
    spec = _spec()
    source = palladium.emit_msl(spec, dot_general="tensorops")

    def reorder_reads(eqns):
        eqns[2], eqns[3] = eqns[3], eqns[2]
        return eqns

    def reorder_initial_states(eqns):
        eqns[1], eqns[3] = eqns[3], eqns[1]
        return eqns

    reordered = _replace_scan_body(spec, reorder_reads, reorder_initial_states)
    assert palladium.emit_msl(reordered, dot_general="tensorops") == source


def test_tensorops_attention_rejects_same_primitives_with_wrong_probability_wiring():
    """Verify that rewiring probability operands is rejected even when primitive names are
    unchanged."""
    spec = _spec()

    def swap_probability_operands(eqns):
        producers = {var: eqn for eqn in eqns for var in eqn.outvars}
        probability_exp = next(
            eqn
            for eqn in eqns
            if eqn.primitive.name == "exp" and len(eqn.outvars[0].aval.shape) == 2
        )
        center = producers[probability_exp.invars[0]]
        eqns[eqns.index(center)] = center.replace(invars=center.invars[::-1])
        return eqns

    malformed = _replace_scan_body(spec, swap_probability_operands)
    with pytest.raises(EmitError, match="softmax probabilities"):
        palladium.emit_msl(malformed, dot_general="tensorops")


def test_tensorops_attention_explain_scales_batch_axis_for_cooperative_groups():
    """Check that attention diagnostics report the cooperative group and scaled batch grid axis."""
    diagnostics = explain_spec(_spec(), dot_general="tensorops")

    assert diagnostics.grid == (128, 2, 1)
    assert diagnostics.threadgroup == (128, 1, 1)
    assert diagnostics.threadgroup_bytes == 2 * 16 * (64 + 4) * 4
    assert diagnostics.cooperative


def test_tensorops_attention_emits_large_query_tile_with_bounded_shared_memory():
    """Check that a 64-row query tile keeps shared storage to the staged K and V tiles."""
    shape = (1, 64, 1, 64)
    call = attention_call(shape, tile_q=64, tile_k=32)
    args = (jax.ShapeDtypeStruct(shape, jnp.float32),) * 3
    _, stats = palladium.emit.emit_msl_stats(palladium.trace(call, *args), dot_general="tensorops")

    assert stats.threadgroup_bytes == 2 * 32 * (64 + 4) * 4


@pytest.mark.parametrize("head_dim", [16, 48, 56])
def test_tensorops_attention_scales_scores_by_the_head_dimension(head_dim):
    """Check that the softmax scale follows the head dimension."""
    source = palladium.emit_msl(_spec(head_dim=head_dim), dot_general="tensorops")

    literals = [float(x) for x in re.findall(r"\b(\d*\.\d+(?:e-?\d+)?)f\b", source)]
    assert any(x == pytest.approx(head_dim**-0.5, rel=1e-6) for x in literals)


@pytest.mark.parametrize(
    ("tile_q", "tile_k", "head_dim", "message"),
    [
        (16, 16, 64, "multiple of 32 rows"),
        (32, 16, 20, "multiples of 8"),
        (32, 32, 128, "threadgroup memory"),  # K and V tiles too large to stage
    ],
)
def test_attention_rejects_tiles_the_schedule_cannot_hold(tile_q, tile_k, head_dim, message):
    """Verify that query tiles off multiples of 32, head dimensions off multiples of 8 and
    K and V tiles beyond threadgroup memory are rejected."""
    spec = _spec(tile_q=tile_q, tile_k=tile_k, head_dim=head_dim)
    with pytest.raises(EmitError, match=message):
        palladium.emit_msl(spec, dot_general="tensorops")


@pytest.mark.parametrize("dot_general", ["tensorops", "simdgroup"])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_keeps_the_softmax_in_registers(causal, dot_general):
    """Both products use `simdgroup_matrix`, scores never touch threadgroup memory, and a
    key step has only the two barriers around staging K and V."""
    spec = _spec(causal=causal, tile_q=32, tile_k=16)
    msl, stats = palladium.emit.emit_msl_stats(spec, dot_general=dot_general)
    assert "simdgroup_mma" in msl
    assert "matmul2d" not in msl and "scores" not in msl
    assert msl.count("threadgroup_barrier") == 2
    assert stats.thread_bytes == 0
    assert stats.threadgroup_bytes == 2 * 16 * (64 + 4) * 4
    assert ("> q_start" in msl) == causal  # masking only blocks crossing the diagonal


def _logsumexp_spec(kernel=None):
    """Attention storing its logsumexp, or `kernel` under the same specs."""
    shape = (1, 64, 2, 64)
    call = attention_call(shape, tile_q=32, tile_k=16, logsumexp=True)
    if kernel is not None:
        grid, in_specs, out_specs = attention_specs(1, 64, 2, 32, 64)
        call = pl.pallas_call(
            kernel,
            grid=grid,
            in_specs=in_specs,
            out_specs=(out_specs, pl.BlockSpec((1, 1, 32), lambda b, h, qb: (b, h, qb))),
            out_shape=(
                jax.ShapeDtypeStruct(shape, jnp.float32),
                jax.ShapeDtypeStruct((1, 2, 64), jnp.float32),
            ),
        )
    return palladium.trace(call, *(jax.ShapeDtypeStruct(shape, jnp.float32),) * 3)


def test_simdgroup_attention_stores_the_logsumexp():
    """A second output of max + log(sum) per row is stored by one lane per row."""
    msl = palladium.emit_msl(_logsumexp_spec(), dot_general="simdgroup")
    assert "device float* logsumexp [[buffer(4)]]" in msl
    assert "_m[i] + metal::precise::log(_l[i])" in msl


def test_attention_rejects_other_second_outputs():
    """A second output that is not running_max + log(running_sum) is not the logsumexp."""

    class Shifted:
        def __init__(self, ref):
            self.ref = ref

        def __setitem__(self, index, value):
            self.ref[index] = value - 1.0

    def kernel(q_ref, k_ref, v_ref, o_ref, lse_ref):
        _attention(
            q_ref,
            k_ref,
            v_ref,
            o_ref,
            Shifted(lse_ref),
            tile_q=32,
            tile_k=16,
            head_dim=64,
            causal=False,
        )

    with pytest.raises(EmitError, match="must store running_max"):
        palladium.emit_msl(_logsumexp_spec(kernel), dot_general="simdgroup")
