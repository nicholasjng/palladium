# SAM2 in plain JAX

A port of the MLX SAM2 training forward pass in qgis-segment
(`src/streuobst/inference/backends/sam2_mlx/`) to plain JAX: Hiera trunk, FPN neck, prompt
encoder (box prompts as two corner points), mask decoder with high-res features, single-mask
output, plus LoRA on the trunk's qkv projections and an AdamW training step.

| File | Runs in | Purpose |
| --- | --- | --- |
| `model.py` | palladium | `forward(params, config, images, boxes, lora=None)`, `load_params`, `init_params`, `init_lora` |
| `train.py` | palladium | `dice_ce_loss`, `adamw_init` / `adamw_update`, `make_train_step` |
| `streuobst.py` | palladium | the production fine-tuning step of qgis-segment: `make_production_step`, `production_loss`, `sample_click` |
| `convert.py` | qgis-segment | checkpoint `.pt` to flat `.npz` |
| `mlx_reference.py` | qgis-segment | fixed inputs and MLX reference outputs to `.npz` |
| `parity.py` | palladium | compares the JAX port against the reference `.npz` |

`images` are `(B, S, S, 3)` preprocessed float32, `boxes` are `(B, 4)` XYXY in input pixels, and
the result is mask logits `(B, 1, S/4, S/4)`. `S` is `Sam2Config.image_size`, any multiple of 32
(1024 is what the checkpoints were trained at).

## Convert the weights

In the qgis-segment checkout (needs its torch environment; `--no-sync` leaves it untouched):

```sh
cd /path/to/qgis-segment
uv run --frozen --no-sync python /path/to/palladium/examples/sam2/convert.py \
    checkpoints/sam2.1_hiera_tiny.pt --out $OUT/sam2.1_hiera_tiny.npz
```

## Parity check against MLX

Write the reference, also in qgis-segment (`--with` adds mlx without changing the environment):

```sh
uv run --frozen --no-sync --with 'mlx[cpu]==0.32.4' python \
    /path/to/palladium/examples/sam2/mlx_reference.py checkpoints/sam2.1_hiera_tiny.pt \
    --image-size 256 --batch 2 --device cpu --out $OUT/reference_256_cpu.npz
```

`--device gpu` works for the forward passes only: with mlx 0.32.4 the gradient of
`mx.fast.scaled_dot_product_attention` raises on the GPU, so pass `--steps 0` there.

Then compare, in palladium:

```sh
JAX_PLATFORMS=cpu uv run python examples/sam2/parity.py \
    --weights $OUT/sam2.1_hiera_tiny.npz --reference $OUT/reference_256_cpu.npz
```

It prints, per tensor (trunk stages, neck levels, prompt embeddings, logits), the largest absolute
difference and `max|jax - mlx| / max|mlx|`, without and with non-zero LoRA adapters, and then the
losses of three AdamW steps on both sides.

## Run a training step

```sh
JAX_PLATFORMS=cpu uv run python examples/sam2/train.py \
    --weights $OUT/sam2.1_hiera_tiny.npz --image-size 256 --steps 2
```

or from Python (with `examples/` on the path):

```python
weights = np.load("sam2.1_hiera_tiny.npz")
config = config_from_weights(weights, image_size=1024)
params = load_params(weights, config)
lora = init_lora(config, rank=4)
opt_state = adamw_init(lora)
step = jax.jit(make_train_step(params, config, label_hw=(1024, 1024)))
lora, opt_state, loss = step(lora, opt_state, images, boxes, gt_masks)
```

Only `lora` is trained; `params` is closed over by the step and stays frozen.

## On the `metal` plugin

Every script here runs on the Apple GPU with `JAX_PLATFORMS=metal,cpu` in place of
`JAX_PLATFORMS=cpu`. The parity check then compares the plugin with the MLX reference, and
`tests/runtime/test_pjrt.py::test_sam2_lora_step_matches_cpu` compares it with XLA:CPU on random
weights. `notes/metal-compute-stack.md` records the measurements.

`Sam2Config(fused_attention=True)`, or `dataclasses.replace(config, fused_attention=True)`,
runs the global attention blocks on the flash-attention kernels of `examples/flash_attention.py`
instead of writing the score matrix out. It needs the `metal` platform and `examples/` on the
path, and is off by default so the port stays plain JAX elsewhere.

## The production step

`streuobst.py` is the fine-tuning recipe of qgis-segment's
`config/sam2_training/streuobst_sam2_bplus.yaml`, which Meta's trainer runs there: the image
encoder trains through two decoder passes (the full-tile box, then a correction click sampled on
the device from the first prediction's error, with the first logits as the mask prompt), masks
gated on the object score, cross-entropy, dice and object-score terms with the recipe's weights,
and AdamW with layer-wise learning-rate decay, a cosine schedule and gradient clipping. Mixed
precision and augmentation are left out.

```sh
PYTHONPATH=examples JAX_PLATFORMS=metal,cpu uv run python examples/sam2/streuobst.py \
    --model bplus --fused --steps 5
```

`--weights` takes a converted checkpoint instead of random weights of the named size, and
`--tiles` an `.npz` of `images` and `masks` instead of synthetic ones.

One step at 1024 px and batch 1 on an M2 with 16 GB, float32, on 2026-12-02 (random base+
weights, the hiera-tiny checkpoint; peak is the process's memory footprint):

| | hiera-tiny, 27.2M trained | base+, 69.1M trained |
| --- | --- | --- |
| `metal`, `--fused` | 0.98 to 1.09 s, 3.4 GB | 2.25 to 2.30 s, 6.7 GB |
| `metal` | 1.13 to 1.17 s, 3.8 GB | 2.8 to 3.0 s, 9.7 GB |
| jax-mps 0.11.1 (jax 0.11.2) | 0.85 to 0.96 s, 10.1 GB | 3.2 to 4.6 s, 13.1 GB, swapping |
| torch 2.15 on MPS, `SAM2Train` | 1.63 to 1.70 s, 7.1 GB | 2.7 to 2.9 s, 11.5 GB |
| the same with float16 autocast | 1.61 to 1.66 s, 6.1 GB | 2.4 to 2.65 s, 10.0 GB |

The torch rows run the same config and loss on Meta's `SAM2Train` with a plain AdamW; it also
encodes the frame into the memory bank, which a single tile never reads. Batch 2 of base+ takes
5.15 s on `metal` with `--fused` (10.1 GB of intermediates); the recipe's batch of 4 does not
fit 16 GB in float32 on any of the three.
