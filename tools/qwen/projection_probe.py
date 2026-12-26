"""Isolate all 1,792 image projection calls at the original 1024 px, eight-step shape.

The inputs are random BF16 tensors, the weights are the real q4 checkpoint. This is
a throughput measurement, not image generation or a bound on other implementations.
"""

import hashlib
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx

from bench import DIGEST, ensure_space

NAMES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "img_mlp.gate_layer",
    "img_mlp.proj",
    "img_mlp.out",
)
ROWS = 4096
STEPS = 8
LAYERS = 32


def main():
    ensure_space()
    root = Path(__file__).resolve().parents[2] / ".local/qwen"
    path = root / "weights/transformer/model.safetensors"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected transformer weights")
    mx.set_cache_limit(512 << 20)
    mx.set_memory_limit(12 << 30)
    mx.random.seed(42)
    weights = mx.load(str(path))
    activations = {
        cols: mx.random.normal((1, ROWS, cols), dtype=mx.bfloat16) for cols in (4096, 12288)
    }
    layers = []
    work = 0
    for i in range(LAYERS):
        layer = []
        for name in NAMES:
            key = f"transformer_blocks.{i}.{name}"
            w, scales, biases = (weights[f"{key}.{k}"] for k in ("weight", "scales", "biases"))
            n, k = w.shape[0], w.shape[1] * 8
            if w.dtype != mx.uint32 or scales.shape != (n, k // 64) or biases.shape != scales.shape:
                raise ValueError(f"Unexpected weight layout for {key}")
            layer.append((activations[k], w, scales, biases))
            work += 2 * ROWS * n * k
        layers.append(layer)
    mx.eval(layers)
    mx.synchronize()

    def dispatch(layer):
        # Evaluate every output without timing Python between individual GEMMs.
        mx.eval([mx.quantized_matmul(x, w, s, b, bits=4, group_size=64) for x, w, s, b in layer])

    for layer in layers[:4]:
        dispatch(layer)
    mx.synchronize()
    print("Timing the seven image projections per block", flush=True)
    repeats = []
    for _ in range(3):
        ensure_space()
        start = time.perf_counter()
        for _ in range(STEPS):
            for layer in layers:
                dispatch(layer)
        mx.synchronize()
        repeats.append(time.perf_counter() - start)
        print(f"Projections only {repeats[-1]:.3f} s", flush=True)
    result = {
        "device": mx.device_info()["device_name"],
        "mlx": mx.__version__,
        "transformer_sha256": DIGEST,
        "rows": ROWS,
        "steps": STEPS,
        "layers": LAYERS,
        "names": NAMES,
        "calls": STEPS * LAYERS * len(NAMES),
        "seconds": repeats,
        "median_seconds": statistics.median(repeats),
        "dense_equivalent_tflops": STEPS * work / statistics.median(repeats) / 1e12,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
