"""Inference-only optimizations for a fixed MFLUX 0.24.0 QwenImage21 model.

The default keeps the original math and all eight steps. The other presets
are opt-in approximations.
Call once after loading the final weights. Reload before changing adapters or weights.

QWEN_DECODE=bf16 (default) | float32. QWEN_UP_FROM selects the first lowered block.
The speedup and image quality must be confirmed by an A/B run on the target Mac.
"""

import os

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map


class CastInput(nn.Module):
    """Lower the activations entering the first post-mid up block."""

    def __init__(self, block, dtype):
        super().__init__()
        self.block = block
        self._dtype = dtype

    def __call__(self, x):
        return self.block(x.astype(self._dtype))


class FinalConv(nn.Module):
    """Run conv_out in low precision and restore the decoder's FP32 output."""

    def __init__(self, conv, dtype):
        super().__init__()
        self.conv = conv
        self._dtype = dtype

    def __call__(self, x):
        return self.conv(x.astype(self._dtype)).astype(mx.float32)


class StillShortcut(nn.Module):
    """Compute just the surviving frame of Qwen21DupUp for still images."""

    def __init__(self, op):
        super().__init__()
        self.channels = op.out_channels
        self.temporal = op.factor_t

    def __call__(self, x):
        b, c, h, w = x.shape
        # The original repeats channels then discards all but the last frame.
        # When channels halve, a pair encodes two frames or two spatial rows.
        if c == self.channels:
            rows = x[:, :, :, None, :, None]
        elif self.temporal == 2:
            rows = x[:, 1::2, :, None, :, None]
        else:
            rows = x.reshape(b, self.channels, 2, h, w).transpose(0, 1, 3, 2, 4)[..., None]
        return mx.broadcast_to(rows, (b, self.channels, h, 2, w, 2)).reshape(
            b, self.channels, h * 2, w * 2
        )


def optimize(model, *, mode="exact"):
    if mode == "exact":
        from exact import exact_decoder, exact_transformer

        model.vae.decode = exact_decoder(model.vae)
        if hasattr(model, "transformer"):
            model.transformer = exact_transformer(model.transformer)
        return model

    if mode not in ("optimized", "fast", "preview"):
        raise ValueError(f"Unknown optimization mode: {mode}")
    if mode != "optimized":
        from sampling import ShortSchedule

        model.callbacks.register(ShortSchedule(mode))
    optimize_decoder(model.vae.decoder)
    model.vae.decode = mx.compile(model.vae.decode)
    return model


def optimize_decoder(decoder):
    # QWEN_DECODE: bf16 (default) or float32. QWEN_FAST_NORM: 1 (default) or 0.
    # QWEN_UP_FROM: first up_blocks index run in BF16 (default 0). For N blocks,
    # N-1 lowers only the last block and N-2 the last two, plus norm_out and conv_out.
    mode = os.environ.get("QWEN_DECODE", "bf16").strip().lower()
    dtypes = {"bf16": mx.bfloat16, "float32": mx.float32}
    if mode not in dtypes:
        raise ValueError(f"QWEN_DECODE must be bf16 or float32 (float16 overflows), got {mode!r}")
    fast = os.environ.get("QWEN_FAST_NORM", "1")
    if fast not in ("0", "1"):
        raise ValueError(f"QWEN_FAST_NORM must be 0 or 1, got {fast!r}")

    dtype = dtypes[mode]
    count = len(decoder.up_blocks)
    start = 0
    if dtype != mx.float32:
        start = int(os.environ.get("QWEN_UP_FROM", "0"))
        if not 0 <= start < count:
            raise ValueError(f"QWEN_UP_FROM must be from 0 to {count - 1}, got {start}")

    def cast_to(target):
        return lambda x: x.astype(target) if mx.issubdtype(x.dtype, mx.floating) else x

    # Make the whole decoder FP32 first, so the prefix is FP32 whatever was loaded.
    decoder.update(tree_map(cast_to(mx.float32), decoder.parameters()))
    if dtype != mx.float32:
        for module in [*decoder.up_blocks[start:], decoder.norm_out, decoder.conv_out]:
            module.update(tree_map(cast_to(dtype), module.parameters()))

    # Fuse after all parameter casts and before any up_block is wrapped.
    if fast == "1":
        from fast_norm import install_fast_norm

        install_fast_norm(decoder)

    for block in decoder.up_blocks:
        op = block.avg_shortcut
        if (
            op is not None
            and op.factor_s == 2
            and op.factor_t in (1, 2)
            and op.in_channels in (op.out_channels, 2 * op.out_channels)
        ):
            block.avg_shortcut = StillShortcut(op)

    if dtype != mx.float32:
        decoder.up_blocks[start] = CastInput(decoder.up_blocks[start], dtype)
        decoder.conv_out = FinalConv(decoder.conv_out, dtype)
