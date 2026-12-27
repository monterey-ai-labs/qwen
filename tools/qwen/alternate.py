"""Alternate the original eight steps with the four-step Fast mode.

A Mac slows down as it heats up, so timing one mode after the other favours whichever
went first. This switches between them on every prompt and swaps who goes first.
The still life warms both up and checks their pixels. It isn't counted.
"""

import hashlib
import os
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from bench import CONFIG, DIGEST, ensure_space, save_json
from paired import CASES
from sampling import INDICES, TRAINED, nodes

ROOT = Path(__file__).resolve().parents[2] / ".local/qwen"
MODES = ("baseline", "fast")
PIXELS = {
    "baseline": "82b10f5dd9e42b9d3c482a6fef680bf5f68e1c44e8c0df67f08c5987b3d2b258",
    "fast": "46e771f1389a7bf66c33726223d39663d6db80d8cd87517d8a70567eb7a54911",
}


def main():
    os.chdir(ROOT.parents[1])
    os.environ["HF_HOME"] = str(ROOT / "hfcache")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "mpl")
    import mlx.core as mx
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    from generate import VerifySchedule
    from speedup import optimize

    if (version("mflux"), version("mlx")) != ("0.24.0", "0.32.5"):
        raise RuntimeError("Expected MFLUX 0.24.0 and MLX 0.32.5")
    with (ROOT / "weights/transformer/model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise RuntimeError("Transformer SHA256 mismatch")
    mx.set_cache_limit(512 << 20)
    # Both models stay loaded, so switching costs nothing.
    mx.set_memory_limit(36 << 30)
    models = {}
    for mode in MODES:
        model = models[mode] = QwenImage21(
            model_path=str(ROOT / "weights"), model_config=ModelConfig.qwen_image_21_turbo()
        )
        if model.bits != 4:
            raise ValueError("Expected a 4-bit transformer")
        if mode == "fast":
            optimize(model, mode=mode)
        model.callbacks.register(VerifySchedule(mode))

    output = ROOT / "alternate" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    result = {
        "device": mx.device_info()["device_name"],
        "mlx": mx.__version__,
        "mflux": version("mflux"),
        "transformer_sha256": DIGEST,
        "sigmas": {mode: nodes(mode, TRAINED) for mode in MODES},
        "status": "running",
        "pairs": [],
    }
    for index, (label, seed, prompt) in enumerate(CASES[:4]):
        order = MODES if index % 2 else MODES[::-1]
        pair = {"label": label, "prompt": prompt, "seed": seed, "order": order}
        for mode in order:
            ensure_space()
            model = models[mode]
            config = dict(CONFIG, seed=seed, num_inference_steps=len(INDICES[mode]))
            model.prompt_cache.clear()
            mx.synchronize()
            start = time.perf_counter()
            image = model.generate_image(prompt=prompt, **config).image
            mx.synchronize()
            seconds = time.perf_counter() - start
            pixels = hashlib.sha256(image.tobytes()).hexdigest()
            if index == 0 and pixels != PIXELS[mode]:
                raise ValueError(f"{mode} no longer makes the published still life")
            image.save(output / f"{label}-{mode}.png")
            pair[mode] = {"seconds": seconds, "pixel_sha256": pixels}
            print(label, mode, round(seconds, 2), "" if index else "(warm-up)", flush=True)
        result["pairs"].append(pair)
        save_json(output / "results.json", result)
    counted = result["pairs"][1:]
    means = {m: statistics.mean(p[m]["seconds"] for p in counted) for m in MODES}
    result.update(status="complete", mean_seconds=means, speedup=means["baseline"] / means["fast"])
    save_json(output / "results.json", result)
    print(means, round(result["speedup"], 3))
    print(output / "results.json")


if __name__ == "__main__":
    main()
