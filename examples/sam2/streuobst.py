"""The Streuobst production fine-tuning step for the JAX SAM2 port.

Mirrors qgis-segment's ``config/sam2_training/streuobst_sam2_bplus.yaml``, the
recipe Meta's ``training.trainer.Trainer`` runs on ``SAM2Train`` for 1-frame
videos with one object:

* only the image encoder (Hiera trunk and FPN neck) trains;
* the prompt is the full-tile box; the decoder runs twice, the second time
  with one correction click sampled from the first prediction's error region
  and the first logits as the mask prompt;
* masks are gated on the object score and supervised at image resolution:
  cross-entropy and dice on tiles with a target (both passes), cross-entropy
  on empty tiles (box pass only), and the object score held at "present";
* AdamW with layer-wise learning-rate decay over the trunk, no weight decay on
  biases and LayerNorm, a cosine schedule and global-norm gradient clipping.

Left out: mixed precision (everything is float32) and data augmentation.

Run as a script for timed steps on random data::

    JAX_PLATFORMS=metal,cpu uv run python examples/sam2/streuobst.py --model bplus --fused
"""

import argparse
import dataclasses
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

try:
    from sam2.model import (
        HIERA_CONFIGS,
        Sam2Config,
        config_from_weights,
        dense_pe,
        embed_mask_prompt,
        encode_image,
        encode_points,
        init_params,
        load_params,
        mask_decoder,
        resize_2d,
    )
except ImportError:  # run as a script from this directory
    from model import (
        HIERA_CONFIGS,
        Sam2Config,
        config_from_weights,
        dense_pe,
        embed_mask_prompt,
        encode_image,
        encode_points,
        init_params,
        load_params,
        mask_decoder,
        resize_2d,
    )

__all__ = [
    "Recipe",
    "make_production_step",
    "optimizer_init",
    "production_loss",
    "sample_click",
    "split_params",
    "synthetic_batch",
]

# Logit SAM2 writes into the mask of an object it scores as absent.
NO_OBJECT_SCORE = -1024.0


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Hyperparameters of ``streuobst_sam2_bplus.yaml``."""

    total_steps: int = 13992 * 4 // 4  # four passes over the pool at batch 4
    learning_rate: float = 5.510514680186831e-05
    final_learning_rate_ratio: float = 0.1
    layer_decay: float = 0.8699674046143107
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    max_grad_norm: float = 0.1
    loss_mask: float = 29.754498961160515
    loss_dice: float = 1.0
    loss_class: float = 1.0
    empty_mask_weight: float = 0.3
    click_from_ground_truth: float = 0.1  # share of steps whose click ignores the prediction


def split_params(params):
    """``(trainable, frozen)``: the image encoder, and everything else."""
    trainable = {"trunk": params["trunk"], "neck": params["neck"]}
    frozen = {k: v for k, v in params.items() if k not in trainable}
    return trainable, frozen


def _per_parameter(trainable, recipe: Recipe):
    """Learning-rate scale and weight decay of every trainable array, as two
    trees of Python floats shaped like ``trainable``.

    Layer decay follows ``training.optimizer.layer_decay_param_modifier`` with
    ``Hiera.get_layer_id``: block ``i`` of ``n`` is scaled by
    ``decay ** (n - i)``, the patch embedding by ``decay ** (n + 1)``, and the
    position embeddings and the neck not at all."""
    trunk = trainable["trunk"]
    n = len(trunk["blocks"])
    decay, wd = recipe.layer_decay, recipe.weight_decay

    def affine(p, scale, norm=False):
        return (
            {"weight": scale, "bias": scale},
            {"weight": 0.0 if norm else wd, "bias": 0.0},
        )

    def block(p, scale):
        scales, decays = {}, {}
        for name, value in p.items():
            if name == "attn":
                parts = {k: affine(v, scale) for k, v in value.items()}
                scales[name] = {k: s for k, (s, _) in parts.items()}
                decays[name] = {k: d for k, (_, d) in parts.items()}
            elif name == "mlp":
                parts = [affine(v, scale) for v in value]
                scales[name] = [s for s, _ in parts]
                decays[name] = [d for _, d in parts]
            else:
                scales[name], decays[name] = affine(value, scale, norm=name.startswith("norm"))
        return scales, decays

    blocks = [block(p, decay ** (n - i)) for i, p in enumerate(trunk["blocks"])]
    patch = affine(trunk["patch_embed"], decay ** (n + 1))
    neck = [affine(p, 1.0) for p in trainable["neck"]]
    scales = {
        "trunk": {
            "pos_embed": 1.0,
            "pos_embed_window": 1.0,
            "patch_embed": patch[0],
            "blocks": [s for s, _ in blocks],
        },
        "neck": [s for s, _ in neck],
    }
    decays = {
        "trunk": {
            "pos_embed": wd,
            "pos_embed_window": wd,
            "patch_embed": patch[1],
            "blocks": [d for _, d in blocks],
        },
        "neck": [d for _, d in neck],
    }
    return scales, decays


def optimizer_init(trainable):
    """Zero moments and step count for :func:`make_production_step`."""
    return {
        "m": jax.tree.map(jnp.zeros_like, trainable),
        "v": jax.tree.map(jnp.zeros_like, trainable),
        "step": jnp.zeros((), jnp.int32),
    }


def sample_click(key, targets, predictions):
    """One correction click per sample, as SAM2's
    ``sample_random_points_from_errors``: a uniformly random pixel of the
    false-positive region (label 0) or of the false-negative region (label 1),
    whichever the larger random draw falls in; where the prediction is exact, a
    negative click on the background.

    Args:
        key: PRNG key.
        targets: (B, H, W) bool ground truth.
        predictions: (B, H, W) bool predicted masks.

    Returns:
        ``(points (B, 1, 2) float32 XY, labels (B, 1) int32)``.
    """
    b, h, w = targets.shape
    false_positive = ~targets & predictions
    false_negative = targets & ~predictions
    exact = jnp.all(targets == predictions, axis=(1, 2), keepdims=True)
    negative = false_positive | (exact & ~targets)
    noise = jax.random.uniform(key, (b, h, w, 2), jnp.float32)
    noise = noise * jnp.stack([negative, false_negative], axis=-1)
    index = jnp.argmax(noise.reshape(b, h * w * 2), axis=1).astype(jnp.int32)
    labels = index % 2
    index = index // 2
    points = jnp.stack([index % w, index // w], axis=-1).astype(jnp.float32)
    return points[:, None], labels[:, None]


def _tile_losses(logits, targets):
    """Per-tile mean cross-entropy and dice loss of (B, H, W) logits."""
    softplus = jnp.maximum(logits, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(logits)))
    cross_entropy = jnp.mean(softplus - logits * targets, axis=(1, 2))
    probs = 0.5 * (jnp.tanh(0.5 * logits) + 1.0)
    numerator = 2.0 * jnp.sum(probs * targets, axis=(1, 2))
    denominator = jnp.sum(probs, axis=(1, 2)) + jnp.sum(targets, axis=(1, 2))
    return cross_entropy, 1.0 - (numerator + 1.0) / (denominator + 1.0)


def production_loss(trainable, frozen, config: Sam2Config, recipe: Recipe, key, images, masks):
    """The training loss of one batch: both decoder passes, summed.

    Args:
        trainable, frozen: The two trees of :func:`split_params`.
        key: PRNG key for the correction click.
        images: (B, S, S, 3) float32, preprocessed.
        masks: (B, S, S) ground truth, non-zero where the object is.
    """
    params = {**frozen, **trainable}
    prompt, decoder = params["prompt_encoder"], params["mask_decoder"]
    size = config.image_size
    b = images.shape[0]
    present = masks > 0
    targets = present.astype(jnp.float32)

    embed, high_res = encode_image(params, config, images)
    image_pe = dense_pe(prompt, config)
    box = jnp.broadcast_to(jnp.asarray([[0.0, 0.0], [size, size]], jnp.float32), (b, 2, 2))
    box_labels = jnp.broadcast_to(jnp.asarray([2, 3], jnp.int32), (b, 2))

    def decode(points, labels, dense):
        sparse = encode_points(prompt, config, points, labels)
        low, score = mask_decoder(
            decoder, config, embed, image_pe, sparse, dense, high_res, object_score=True
        )
        low = jnp.where(score[:, :, None, None] > 0, low, NO_OBJECT_SCORE)[:, 0]
        return low, resize_2d(low, (size, size), "linear"), score

    low, high, score = decode(box, box_labels, prompt["no_mask_embed"])

    click_key, source_key = jax.random.split(key)
    from_ground_truth = jax.random.uniform(source_key, ()) < recipe.click_from_ground_truth
    predicted = lax.stop_gradient(high > 0) & ~from_ground_truth
    click, click_label = sample_click(click_key, present, predicted)
    points = jnp.concatenate([box, click], axis=1)
    labels = jnp.concatenate([box_labels, click_label], axis=1)
    _, high_click, score_click = decode(points, labels, embed_mask_prompt(prompt, low))

    has_object = jnp.any(present, axis=(1, 2)).astype(jnp.float32)
    loss_mask = loss_dice = loss_class = 0.0
    for step, (logits, object_score) in enumerate(((high, score), (high_click, score_click))):
        cross_entropy, dice = _tile_losses(logits, targets)
        loss_mask += jnp.mean(cross_entropy * has_object)
        loss_dice += jnp.mean(dice * has_object)
        # Cross-entropy against "present": softplus(-x).
        x = object_score[:, 0]
        loss_class += jnp.mean(jnp.maximum(-x, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(x))))
        if step == 0:
            empty = recipe.empty_mask_weight * jnp.mean(cross_entropy * (1.0 - has_object))
            loss_mask += empty
    return (
        recipe.loss_mask * loss_mask + recipe.loss_dice * loss_dice + recipe.loss_class * loss_class
    )


def make_production_step(frozen, config: Sam2Config, recipe: Recipe, trainable):
    """Build the production training step.

    Returns ``step(trainable, opt_state, key, images, masks) -> (trainable,
    opt_state, loss)``, a pure function to wrap in ``jax.jit``. ``key`` is one
    PRNG key for the whole run; the step folds its count in. ``trainable`` is
    read for its structure only."""
    scales, decays = _per_parameter(trainable, recipe)
    b1, b2 = recipe.betas
    end = recipe.learning_rate * recipe.final_learning_rate_ratio

    def step(trainable, opt_state, key, images, masks):
        count = opt_state["step"]
        key = jax.random.fold_in(key, count)
        loss, grads = jax.value_and_grad(production_loss)(
            trainable, frozen, config, recipe, key, images, masks
        )

        squares = sum(jnp.sum(g * g) for g in jax.tree.leaves(grads))
        clip = jnp.minimum(1.0, recipe.max_grad_norm / (jnp.sqrt(squares) + 1e-6))

        progress = jnp.minimum(count.astype(jnp.float32) / recipe.total_steps, 1.0)
        rate = end + 0.5 * (recipe.learning_rate - end) * (1.0 + jnp.cos(math.pi * progress))
        t = (count + 1).astype(jnp.float32)
        correction1 = 1.0 - jnp.exp(t * math.log(b1))
        correction2 = 1.0 - jnp.exp(t * math.log(b2))

        def moments(g, m, v):
            g = g * clip
            return b1 * m + (1.0 - b1) * g, b2 * v + (1.0 - b2) * g * g

        def apply(p, m, v, scale, decay):
            lr = rate * scale
            update = (m / correction1) / (jnp.sqrt(v / correction2) + recipe.eps)
            return p * (1.0 - lr * decay) - lr * update

        m = jax.tree.map(lambda g, m, v: moments(g, m, v)[0], grads, opt_state["m"], opt_state["v"])
        v = jax.tree.map(lambda g, m, v: moments(g, m, v)[1], grads, opt_state["m"], opt_state["v"])
        trainable = jax.tree.map(apply, trainable, m, v, scales, decays)
        return trainable, {"m": m, "v": v, "step": count + 1}, loss

    return step


def synthetic_batch(batch: int, size: int, seed: int = 0):
    """Random images, and masks of which every second one is empty (the
    production pool is drawn at a 50% empty share)."""
    rng = np.random.default_rng(seed)
    images = rng.normal(size=(batch, size, size, 3)).astype(np.float32)
    masks = np.zeros((batch, size, size), np.uint8)
    masks[::2, size // 4 : 3 * size // 4, size // 8 : size // 2] = 1
    return images, masks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights", help=".npz written by convert.py")
    source.add_argument(
        "--model", choices=("tiny", "small", "bplus"), default="tiny", help="random weights"
    )
    parser.add_argument("--tiles", help=".npz with images (B, S, S, 3) and masks (B, S, S)")
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--fused", action="store_true", help="flash-attention kernels (metal)")
    args = parser.parse_args()

    if args.weights:
        weights = np.load(args.weights)
        config = config_from_weights(weights, args.image_size)
    else:
        depth = {"tiny": 12, "small": 16, "bplus": 24}[args.model]
        embed = 112 if args.model == "bplus" else 96
        config = Sam2Config(image_size=args.image_size, embed_dim=embed, **HIERA_CONFIGS[depth])
    if args.fused:
        config = dataclasses.replace(config, fused_attention=True)
    params = load_params(weights, config) if args.weights else init_params(config)

    if args.tiles:
        tiles = np.load(args.tiles)
        images, masks = tiles["images"][: args.batch], tiles["masks"][: args.batch]
    else:
        images, masks = synthetic_batch(args.batch, args.image_size)

    trainable, frozen = split_params(params)
    count = sum(x.size for x in jax.tree.leaves(trainable))
    print(f"training {count / 1e6:.1f}M parameters, batch {len(images)}, {args.image_size} px")
    step = jax.jit(make_production_step(frozen, config, Recipe(), trainable))
    opt_state = optimizer_init(trainable)
    key = jax.random.key_data(jax.random.key(0))
    images, masks = jnp.asarray(images), jnp.asarray(masks)
    for i in range(args.steps):
        start = time.perf_counter()
        trainable, opt_state, loss = step(trainable, opt_state, key, images, masks)
        print(f"step {i}: loss {float(loss):.6f} ({time.perf_counter() - start:.2f} s)")


if __name__ == "__main__":
    main()
