"""Optional fast ChannelNorm for QwenImage21 (mflux==0.24.0, mlx==0.32.5)."""

import math

import mlx.core as mx
import mlx.nn as nn


class FastChannelNorm(nn.Module):
    def __init__(self, gamma, scale):
        super().__init__()
        assert gamma.ndim == 1
        C = gamma.shape[0]
        assert math.isclose(float(scale), math.sqrt(C), rel_tol=1e-6)
        self.gamma = gamma  # same array object, same parameter path
        # ChannelNorm: x * sqrt(C) / max(||x||, 1e-12) == x / max(rms, 1e-12 / sqrt(C)).
        # rms_norm uses sqrt(mean(x*x) + eps), so eps is that floor squared: 1e-24 / C.
        # Additive rather than max: differs only for rms near the floor; zeros stay zero.
        self.eps = 1e-24 / C

    def __call__(self, x):
        assert x.ndim == 4 and x.shape[1] == self.gamma.shape[0] and x.dtype == self.gamma.dtype
        # No mx.contiguous: rms_norm itself copies when the last axis is not contiguous.
        y = mx.fast.rms_norm(x.transpose(0, 2, 3, 1), self.gamma, self.eps)
        y = y.transpose(0, 3, 1, 2).astype(x.dtype)
        assert y.shape == x.shape
        return y


def install_fast_norm(decoder):
    """Call after the up_blocks gain cast and BEFORE wrapping up_blocks[0] (needs .resnets)."""
    slots = [
        (r, name) for up in decoder.up_blocks for r in up.resnets for name in ("norm1", "norm2")
    ]
    slots.append((decoder, "norm_out"))
    made = {}  # keeps shared instances shared
    pending = []
    for owner, name in slots:  # validate everything before changing anything
        old = getattr(owner, name)
        if isinstance(old, FastChannelNorm):
            continue
        assert type(old).__name__ == "ChannelNorm", f"{name}: {type(old).__name__}"
        if id(old) not in made:
            made[id(old)] = FastChannelNorm(old.gamma, old.scale)
        pending.append((owner, name, made[id(old)]))
    for owner, name, new in pending:
        setattr(owner, name, new)
    return decoder


if __name__ == "__main__":
    from types import SimpleNamespace as NS

    class ChannelNorm(nn.Module):  # pure MLX reference
        def __init__(self, C):
            super().__init__()
            self.scale = math.sqrt(C)
            self.gamma = mx.random.uniform(0.5, 1.5, (C,)).astype(mx.bfloat16)

        def __call__(self, x):
            v = x.astype(mx.float32)
            n = mx.maximum(mx.sqrt(mx.sum(v * v, axis=1, keepdims=True)), 1e-12)
            return (v / n * self.scale * self.gamma[None, :, None, None]).astype(x.dtype)

    mx.random.seed(42)
    for C in (3, 32, 144, 288, 576, 864):
        refs = [ChannelNorm(C) for _ in range(3)]
        dec = NS(up_blocks=[NS(resnets=[NS(norm1=refs[0], norm2=refs[1])])], norm_out=refs[2])
        install_fast_norm(dec)
        res = dec.up_blocks[0].resnets[0]
        fasts = [res.norm1, res.norm2, dec.norm_out]
        install_fast_norm(dec)  # idempotent
        if [res.norm1, res.norm2, dec.norm_out] != fasts or res.norm1 is not fasts[0]:
            raise AssertionError("reinstall replaced modules")
        nchw = mx.random.normal((2, C, 5, 7)).astype(mx.bfloat16)
        strided = mx.random.normal((2, 5, 7, C)).astype(mx.bfloat16)
        mx.eval(nchw, strided)  # materialize, then make a lazy NHWC-backed view
        for x in (nchw, strided.transpose(0, 3, 1, 2), mx.zeros_like(nchw)):
            for ref, fast in zip(refs, fasts):
                got, want = fast(x), ref(x)
                if fast.gamma is not ref.gamma or got.shape != x.shape or got.dtype != x.dtype:
                    raise AssertionError("identity, shape or dtype mismatch")
                a, b = got.astype(mx.float32), want.astype(mx.float32)
                # About two bf16 ulps relative, plus a tiny absolute allowance.
                ok = mx.isfinite(a) & (mx.abs(a - b) <= 1e-6 + 2**-6 * mx.abs(b))
                if not mx.all(ok).item():
                    raise AssertionError(f"C={C}: max error {mx.max(mx.abs(a - b)).item()}")
    print("ok")
