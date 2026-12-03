# Pallas-to-MSL TensorOps

## Design decisions

- Keep the Pallas grid and its `BlockSpec` mappings as logical program
  semantics. Select execution scope separately: one MSL thread per program for
  scalar kernels, or one threadgroup per program for cooperative work.
- Keep Metal-specific operations in target lowering: TensorOps calls,
  cooperative ownership, barriers, threadgroup limits, and MSL emission.
  Share low-level MSL TensorOps primitives across cooperative lowerings.
- Every cooperative kernel declares its group width with a
  `// palladium: threadgroup width N` line (`_kernel_source`); the launch
  reads it and nothing else.

## Current lowering

`compile_kernel(spec)` (`src/palladium/emit/tensorops`) picks
`lower_attention` when the kernel contains a scan and `lower_matmul`
otherwise, both matching directly on the jaxpr. A plan/import/layout pass
pipeline and standalone cooperative reduction and pointwise lowerings existed
until 2026-09-30; they were unreachable because only kernels with a dot reach
TensorOps. Row programs (`notes/threadgroup-programs.md`) now cover that
ground without a dot.

`metal_call`, `metal_call_jit`, `debug_msl`, and `emit_msl` route tiled
matmuls and supported attention here automatically;
`dot_general="default"` forces the primitive path, and untiled dots keep it
because they carry no tiled cooperative schedule. The matmul lowering
supports FP32, FP16, or BF16 rank-2 matmuls with lazy transposes, rank-3
batched FP32 matmuls, full-K or K-tail accumulation, and partial M/N edge
tiles, with elementwise epilogues, residuals and column bias.
`dot_general="simdgroup"` swaps the `matmul2d` main loop for
`simdgroup_matrix` on supported float32 shapes
(`notes/apple-gpu-kernel-recipe.md`).

Scalar epilogues run on each thread's MPP destination cooperative tensor,
then store the tile. Epilogues that read another tile use threadgroup staging
and a barrier. Reading an MPP threadgroup result as a flat array gives the
wrong element layout; the cooperative tensor path is the fix.

## JAX API review

`jax.extend.core` provides the Jaxpr types and traversal helpers this
frontend uses, including `subjaxprs`, `jaxprs_in_params`, and `jaxpr_as_fun`.
The custom nested-region walker remains useful because it also handles
`ClosedJaxpr` values and nested containers. Pallas `BlockMapping` exposes
canonical block shapes, transforms, and an interpret-only start-index
evaluator; it does not produce symbolic MSL offset expressions, so our
block-map checks and offset emission remain target-specific. Mosaic TPU and
Mosaic GPU have useful per-primitive lowering registries and cooperative
scope models, but their rules emit MLIR for TPU or NVIDIA. They are
architectural references, not drop-in MSL lowerings.

## Attention schedules

Attention lowers through `simdgroup_matrix` (`_emit_simdgroup`; query tiles
are multiples of 32 rows): SIMD group `sg` owns `tile_q / 4` consecutive
query rows as 8x8 fragment rows, with Q in registers for the whole program.
Per key step all threads stage K and V tiles (rows padded by 4 floats, which
keeps the fragment reads free of bank conflicts); each SIMD group then forms
its scores, runs the softmax update on them in registers (the four lanes
sharing a fragment row combine with `simd_shuffle_xor` 1 and 8), and
accumulates P V into its output fragments. The score fragments are already in
the A-operand layout of the second product. Two barriers per key step, and
the causal mask only on blocks crossing the diagonal. 2.10 TFLOPS float32 at
`[1, 4096, 32, 64]` with 64x16 tiles on an M2.

The `matmul2d` schedule (both MPP matmuls, scores in threadgroup memory, 1.48
TFLOPS at the same shape on the M2) was removed: it was the slower one on the
M2 and by a small margin on the M4 Pro. With it went 16-row query tiles and
K and V tiles too large to stage (`2 * BK * (D + 4)` floats must fit
threadgroup memory).
