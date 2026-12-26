"""Pixel-preserving optimizations for the pinned 1024 px Qwen pipeline.

This path preserves the eight-step schedule. Its decoder reduction
matches MLX 0.32.5's large NCHW column reduction. Smaller feature maps take
a different reduction path in MLX, so those blocks keep their stock norms.
"""

from copy import copy
from types import MethodType

import mlx.core as mx
import mlx.nn as nn

from speedup import StillShortcut


def _image_forward(block, hidden_states, key_text, value_text, mod1, mod2, rope_cos, rope_sin):
    # Only the cached image path calls this method. All image positions share
    # the same modulation row in MFLUX 0.24.0. Text has its own, separate path.
    scale1, gate1 = mx.split(mod1[0, 0], 2)
    scale2, gate2 = mx.split(mod2[0, 0], 2)
    # MLX 0.32.5 rounds the normalized value to the stream dtype before
    # applying its weight. Keep that rounding point and save the extra pass
    # over 4096 x 4096 values for each of the two scales.
    attn_input = mx.fast.layer_norm(hidden_states, 1 + scale1, None, block.img_norm1.eps)
    attention = block.attn.image_attention(attn_input, key_text, value_text, rope_cos, rope_sin)
    hidden_states = hidden_states + mx.tanh(gate1) * attention
    mlp_input = mx.fast.layer_norm(hidden_states, 1 + scale2, None, block.img_norm2.eps)
    return hidden_states + mx.tanh(gate2) * block.img_mlp(mlp_input)


def exact_transformer(transformer):
    """Use the original quantized projection modules and a separate image trace."""
    clone = copy(transformer)
    clone._image_step_fn = None
    clone._text_caches = {}
    clone.transformer_blocks = [copy(block) for block in transformer.transformer_blocks]
    for block in clone.transformer_blocks:
        block.image_forward = MethodType(_image_forward, block)
    return clone


# Each SIMD group handles one pixel. Each lane adds the channels 32 apart in
# ascending order before the subgroup sum. Keep the multiply and add separate,
# since stock MLX rounds the squared values before the reduction. Write NHWC
# directly for the following convolution, including its expected SiLU rounding.
_SOURCE = """
#pragma STDC FP_CONTRACT OFF
constexpr uint count = (C + 31) / 32;
uint pixel = thread_position_in_grid.x / 32;
uint lane = thread_index_in_simdgroup;
uint base = (pixel % W) * x_strides[3] + (pixel / W) * x_strides[2];
float values[count];
float sum = 0.f;
#pragma clang loop unroll(full)
for (uint i = 0; i < count; i++) {
    uint c = i * 32 + lane;
    values[i] = c < C ? x[base + c * x_strides[1]] : 0.f;
    sum += values[i] * values[i];
}
float norm = max(precise::sqrt(simd_sum(sum)), 1e-12f);
#pragma clang loop unroll(full)
for (uint i = 0; i < count; i++) {
    uint c = i * 32 + lane;
    if (c >= C) continue;
    float z = values[i] / norm * scale[0] * float(gamma[c]);
    if (SILU) {
        float s = 1.f / (1.f + precise::exp(abs(z)));
        z *= z < 0.f ? s : 1.f - s;
    }
    out[pixel * C + c] = z;
}
"""
_channel_norm = mx.fast.metal_kernel(
    name="qwen_full_channel_norm",
    input_names=["x", "gamma", "scale"],
    output_names=["out"],
    source=_SOURCE,
    ensure_row_contiguous=False,
    compile_options={"math_mode": "safe"},
)


def channels_last(x, norm, *, silu):
    batch, channels, height, width = x.shape
    if (
        batch != 1
        or x.dtype != mx.float32
        or height * width < 32768
        or norm.gamma.shape != (channels,)
        or channels not in (144, 288, 576, 1152)
    ):
        raise ValueError("Expected a full-resolution FP32 decoder feature map")
    return _channel_norm(
        inputs=[x, norm.gamma, mx.array([norm.scale], dtype=mx.float32)],
        template=[("C", channels), ("W", width), ("SILU", silu)],
        grid=(height * width * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, height, width, channels)],
        output_dtypes=[mx.float32],
    )[0]


class Residual(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def __call__(self, x):
        block = self.block
        y = block.conv1(channels_last(x, block.norm1, silu=True))
        y = block.conv2(channels_last(y.transpose(0, 3, 1, 2), block.norm2, silu=True))
        shortcut = block.conv_shortcut(x.transpose(0, 2, 3, 1))
        return (y + shortcut).transpose(0, 3, 1, 2)


class OutputNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def __call__(self, x):
        return channels_last(x, self.norm, silu=False).transpose(0, 3, 1, 2)


def exact_decoder(vae):
    """Share frozen weights with a new decoder and leave the reference untouched."""
    if mx.__version__ != "0.32.5" or mx.default_device() != mx.gpu:
        raise RuntimeError("Exact mode requires MLX 0.32.5 on Metal")
    clone = copy(vae)
    decoder = clone.decoder = copy(vae.decoder)
    decoder.up_blocks = [copy(block) for block in vae.decoder.up_blocks]
    for i, block in enumerate(decoder.up_blocks):
        if block.avg_shortcut is not None:
            block.avg_shortcut = StillShortcut(block.avg_shortcut)
        if i >= 2:
            block.resnets = [Residual(r) for r in block.resnets]
    decoder.norm_out = OutputNorm(decoder.norm_out)
    compiled = mx.compile(clone.decode)
    original = vae.decode

    def decode(x):
        if x.shape not in ((1, 64, 1, 64, 64), (1, 64, 64, 64)):
            return original(x)
        return compiled(x)

    return decode
