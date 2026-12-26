"""Alternate the original and exact pipelines on fresh, complete eight-step runs.

Timing includes prompt encoding through PIL conversion. Validation and file writes
take place after GPU synchronization. No image, embedding or latent is reused.
"""

import argparse
import hashlib
import os
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from bench import CONFIG, DIGEST, PROMPT, ensure_space, save_json
from sampling import TRAINED, check_schedule, nodes

ROOT = Path(__file__).resolve().parents[2] / ".local/qwen"
CASES = (
    ("still-life", 42, PROMPT),
    (
        "bird",
        731,
        "A close-up wildlife photograph of a kingfisher perched on a thin branch above a river, blue and orange feathers, sunlight on the water, long lens.",
    ),
    (
        "poster",
        731,
        "A screen printed travel poster of a black steam train crossing a tall stone bridge at sunrise in the Alps. The large title reads ALPS. Cream paper with dark green and orange ink.",
    ),
    (
        "rain",
        731,
        "A quiet city street on a rainy night in Tokyo seen from a cafe window, a cyclist in a yellow raincoat crossing the street, realistic reflections and soft clouds.",
    ),
    (
        "studio",
        9103,
        "Studio photograph of clear glass prisms on glossy black acrylic, fine caustics, narrow white rim lighting and a rainbow reflected on the table.",
    ),
    (
        "landscape",
        1108,
        "Ink and watercolor landscape, terraced rice fields and small houses on a distant hill, low clouds. Fine black linework with a pale blue sky.",
    ),
)


class Trace:
    def call_before_loop(self, config, **_):
        self.sigmas = config.scheduler.sigmas.tolist()
        check_schedule(self.sigmas, nodes("baseline", TRAINED))
        self.steps = []
        self.decoded = None

    def call_in_loop(self, t, latents, **_):
        # MFLUX evaluates latents at the end of every step. Hold references
        # to their small results, then hash them only after stopping the timer.
        self.steps.append((int(t), latents))

    def call_after_loop(self, **_):
        self.decode_start = time.perf_counter()

    def capture(self, decoder):
        def decode(x):
            self.decoded = decoder(x)
            return self.decoded

        return decode


def run_case(mx, model, trace, decoder, prompt, seed, path):
    ensure_space()
    model.vae.decode = trace.capture(decoder)
    model.prompt_cache.clear()
    mx.synchronize()
    mx.reset_peak_memory()
    start = time.perf_counter()
    image = model.generate_image(prompt=prompt, **dict(CONFIG, seed=seed)).image
    mx.synchronize()
    end = time.perf_counter()
    peak = mx.get_peak_memory()

    if [i for i, _ in trace.steps] != list(range(8)):
        raise ValueError("Missing generation steps")
    if image.mode != "RGB" or image.size != (1024, 1024):
        raise ValueError("Unexpected output shape")
    if trace.decoded.dtype != mx.float32 or not mx.all(mx.isfinite(trace.decoded)).item():
        raise ValueError("Expected a finite FP32 decode")

    def digest(x):
        return hashlib.sha256(memoryview(mx.contiguous(x).view(mx.uint8))).hexdigest()

    image.save(path)
    return {
        "seconds": end - start,
        "decode_and_convert_seconds": end - trace.decode_start,
        "peak_memory_bytes": peak,
        "sigmas": trace.sigmas,
        "step_hashes": [digest(x) for _, x in trace.steps],
        "decoder_hash": digest(trace.decoded),
        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }


def check_pair(first, second):
    for key in ("sigmas", "step_hashes", "decoder_hash", "pixel_sha256"):
        if first[key] != second[key]:
            raise ValueError(f"Exact mode mismatch in {key}. Rejecting the timing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exact-first", action="store_true", help="Reverse the order of every pair"
    )
    args = parser.parse_args()
    os.chdir(ROOT.parents[1])
    ensure_space()
    os.environ["HF_HOME"] = str(ROOT / "hfcache")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "mpl")
    import mlx.core as mx
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    from exact import exact_decoder, exact_transformer

    if version("mflux") != "0.24.0":
        raise RuntimeError("Expected MFLUX 0.24.0")
    with (ROOT / "weights/transformer/model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise RuntimeError("Transformer SHA256 mismatch")
    mx.set_cache_limit(512 << 20)
    mx.set_memory_limit(22 << 30)
    model = QwenImage21(
        model_path=str(ROOT / "weights"), model_config=ModelConfig.qwen_image_21_turbo()
    )
    if model.bits != 4:
        raise ValueError("Expected a 4-bit transformer")
    trace = Trace()
    model.callbacks.register(trace)
    variants = {
        "baseline": (model.transformer, model.vae.decode),
        "exact": (exact_transformer(model.transformer), exact_decoder(model.vae)),
    }
    output = ROOT / "paired" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    result = {
        "device": mx.device_info()["device_name"],
        "mlx": mx.__version__,
        "mflux": version("mflux"),
        "transformer_sha256": DIGEST,
        "exact_sha256": hashlib.sha256(
            Path(__file__).with_name("exact.py").read_bytes()
        ).hexdigest(),
        "prompt_cache": False,
        "status": "running",
        "pairs": [],
    }
    print(output, flush=True)
    for index, (label, seed, prompt) in enumerate(CASES):
        pair = {"label": label, "prompt": prompt, "config": dict(CONFIG, seed=seed)}
        result["pairs"].append(pair)
        order = list(variants)
        if bool(index % 2) != args.exact_first:
            order.reverse()
        pair["order"] = order
        for mode in order:
            path = output / f"{label}-{mode}.png"
            model.transformer, decode = variants[mode]
            row = run_case(mx, model, trace, decode, prompt, seed, path)
            pair[mode] = row
            save_json(output / "results.json", result)
            print(label, mode, round(row["seconds"], 3), flush=True)
        check_pair(pair["baseline"], pair["exact"])
        print(label, "identical", flush=True)

    means = {
        mode: statistics.mean(p[mode]["seconds"] for p in result["pairs"]) for mode in variants
    }
    result.update(
        status="complete",
        mean_seconds=means,
        speedup=means["baseline"] / means["exact"],
    )
    save_json(output / "results.json", result)
    print(means, result["speedup"])


if __name__ == "__main__":
    main()
