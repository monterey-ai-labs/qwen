# Data source: real VAE weights in .local/qwen/weights; latents are seeded random noise.
# Scope: isolated VAE decode check only; timings are not image generation times.
import time
import types
from pathlib import Path

import mlx.core as mx
from mflux.models.qwen21.model.qwen21_vae.qwen21_vae import Qwen21VAE
from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer
from mflux.models.qwen21.weights.qwen21_weight_definition import Qwen21WeightDefinition
from speedup import optimize


class VAEOnly(Qwen21WeightDefinition):
    @staticmethod
    def get_components():
        return [c for c in Qwen21WeightDefinition.get_components() if c.name == "vae"]


def decode():
    mx.synchronize()
    start = time.perf_counter()
    x = model.vae.decode(latents)
    mx.eval(x)
    mx.synchronize()
    elapsed = time.perf_counter() - start
    assert mx.all(mx.isfinite(x)).item(), "non-finite decode output"
    return x, elapsed


def run(label):
    x, first = decode()
    warm = [decode()[1] for _ in range(2)]
    print(f"{label}_first_s={first:.4f} {label}_warm_s={warm[0]:.4f},{warm[1]:.4f}")
    return x


mx.set_cache_limit(512 << 20)
mx.random.seed(0)
model = types.SimpleNamespace(vae=Qwen21VAE())
Qwen21Initializer.load_components(
    model, Path(".local/qwen/weights").resolve(), VAEOnly, quantize=None, validate=True
)
latents = (mx.random.normal((1, 64, 1, 64, 64)) * 0.6).astype(mx.bfloat16)
mx.eval(latents, model.vae.parameters())

base = run("base")
optimize(model)
fast = run("exact")
assert mx.array_equal(fast.view(mx.uint32), base.view(mx.uint32)).item(), "decoder bits changed"

assert fast.shape == base.shape, (base.shape, fast.shape)
assert base.ndim in (4, 5) and base.shape[:2] == (1, 3), base.shape
assert base.shape[-1] == base.shape[-2] > 32, base.shape
diff = fast.astype(mx.float32) - base.astype(mx.float32)
rmse = mx.sqrt(mx.mean(mx.square(diff))).item()
print(f"shape={tuple(base.shape)} rmse={rmse:.6f}")
