"""Generate local images with the timed Qwen presets. Never publish custom prompts."""

import argparse
import hashlib
import os
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from bench import CONFIG, ensure_space, save_json
from sampling import INDICES, TRAINED, check_schedule, nodes

ROOT = Path(__file__).resolve().parents[2] / ".local/qwen"


class VerifySchedule:
    def __init__(self, mode):
        self.expected = nodes(mode, TRAINED)

    def call_before_loop(self, config, **_):
        check_schedule(config.scheduler.sigmas.tolist(), self.expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--mode", choices=INDICES, default="exact")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "exact" and (version("mflux"), version("mlx")) != ("0.24.0", "0.32.5"):
        parser.error("Exact mode requires MFLUX 0.24.0 and MLX 0.32.5.")
    if any(not p.strip() for p in args.prompts):
        parser.error("Provide a nonempty prompt")
    os.chdir(ROOT.parents[1])
    ensure_space()
    if not (ROOT / "weights/transformer/00-header.safetensors").is_file():
        parser.error("Run the pinned benchmark first. See tools/qwen/README.md.")
    os.environ["HF_HOME"] = str(ROOT / "hfcache")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "mpl")
    import mlx.core as mx
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    from speedup import optimize

    mx.set_cache_limit(512 << 20)
    mx.set_memory_limit(22 << 30)
    model = QwenImage21(
        model_path=str(ROOT / "weights"), model_config=ModelConfig.qwen_image_21_turbo()
    )
    if model.bits != 4:
        raise ValueError("Expected a 4-bit transformer")
    if args.mode in ("exact", "optimized", "fast", "preview"):
        optimize(model, mode=args.mode)
    model.callbacks.register(VerifySchedule(args.mode))
    config = dict(CONFIG, seed=args.seed, num_inference_steps=len(INDICES[args.mode]))
    out = ROOT / "images" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    for i, prompt in enumerate(args.prompts):
        ensure_space()
        model.prompt_cache.clear()
        mx.synchronize()
        start = time.perf_counter()
        image = model.generate_image(prompt=prompt, **config).image
        mx.synchronize()
        seconds = time.perf_counter() - start
        path = out / f"{args.mode}-{i + 1}.png"
        image.save(path)
        save_json(
            path.with_suffix(".json"),
            {
                "mode": args.mode,
                "prompt": prompt,
                "config": config,
                "seconds": seconds,
                "device": mx.device_info()["device_name"],
                "sigmas": nodes(args.mode, TRAINED),
                "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            },
        )
        print(f"{seconds:.3f} s  {path}", flush=True)


if __name__ == "__main__":
    main()
