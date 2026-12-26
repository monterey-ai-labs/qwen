#!/usr/bin/env python3
"""Local MFLUX 0.24.0 / MLX 0.32.x benchmark of Qwen-Image 2.1 Turbo q4.

Run from the project root (the directory that contains .local/), not from .local/qwen:
    python3.12 tools/qwen/bench.py [baseline|exact|optimized|fast|preview|stock4]
"""

import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from sampling import INDICES, check_schedule, nodes

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DIGEST = "9fa538a801ba8d35c670a10f03a5b35a20f049c786fbc06ed0bf4fc3b8058133"
PROMPT = (
    "A sunlit still life photograph of one shiny red ceramic mug beside a whole yellow "
    "lemon and a sprig of rosemary on a wooden kitchen table. Soft natural shadows, "
    "blue plaster wall."
)
CONFIG = {"seed": 42, "width": 1024, "height": 1024, "num_inference_steps": 8, "guidance": 1.0}


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def status(phase, running=True):
    save_json(
        Path.cwd() / ".local/qwen/status.json",
        {"at": round(time.time() * 1000), "phase": phase, "running": running},
    )


class StepProgress:
    def __init__(self, expected):
        self.expected = expected
        self.count = len(expected) - 1

    def call_before_loop(self, config, **_):
        self.sigmas = config.scheduler.sigmas.tolist()
        check_schedule(self.sigmas, self.expected)

    def call_in_loop(self, t, **_):
        ensure_space()
        self.steps.append(int(t))
        status(f"{self.label} · step {t + 1} of {self.count}")

    def call_after_loop(self, **_):
        if self.steps != list(range(self.count)):
            raise RuntimeError(f"Unexpected schedule {self.steps}")
        self.decode_start = time.perf_counter()
        status(f"{self.label} · decoding")


def ensure_space():
    free = shutil.disk_usage(Path.cwd()).free
    if free < 4 * 1024**3:
        sys.exit(f"Need 4 GiB free before running. Found {free / 1024**3:.2f} GiB")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    if len(sys.argv) > 2 or mode not in INDICES:
        sys.exit(f"usage: bench.py [{'|'.join(INDICES)}]")
    config = {**CONFIG, "num_inference_steps": len(INDICES[mode])}
    tuned = mode in ("optimized", "fast", "preview")
    ensure_space()
    status("Checking local model")

    root = Path.cwd() / ".local/qwen/weights"
    os.environ["MPLCONFIGDIR"] = str(root.parent / "mpl")
    os.environ["HF_HOME"] = str(root.parent / "hfcache")
    transformer = root / "transformer"
    weights = transformer / "model.safetensors"
    if not weights.is_file():
        sys.exit(f"Missing {weights}; run this from the project root")
    versions = {"mflux": version("mflux"), "mlx": version("mlx")}
    if versions["mflux"] != "0.24.0" or not versions["mlx"].startswith("0.32."):
        sys.exit(f"Need mflux 0.24.0 and mlx 0.32.x; found {versions}")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            sys.exit("Transformer SHA256 mismatch")
    header = transformer / "00-header.safetensors"
    others = {p.name for p in transformer.glob("*.safetensors")} - {header.name, weights.name}
    if others or list(transformer.glob("*.index.json")):
        sys.exit("Transformer directory must be unindexed, with no extra safetensors shards")

    import mlx.core as mx

    mx.set_cache_limit(512 << 20)
    mx.set_memory_limit(22 << 30)
    from mflux.models.common.config import ModelConfig
    from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

    # Metadata-only first shard; the original 4 GB file stays unmodified.
    if not header.exists():
        mx.save_safetensors(str(header), {}, metadata={"quantization_level": "4"})
    assert mx.load(str(header), return_metadata=True) == ({}, {"quantization_level": "4"})

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"-{os.getpid()}"
    output = root.parent / mode / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "mode": mode,
        "prompt": PROMPT,
        "config": config,
        "versions": versions,
        "transformer_sha256": DIGEST,
        "device": mx.device_info()["device_name"],
        "decoder": os.getenv("QWEN_DECODE", "bf16") if tuned else "float32",
        "fast_norm": tuned and os.getenv("QWEN_FAST_NORM", "1") == "1",
        "prompt_cache": False,
        "lowered_from": int(os.getenv("QWEN_UP_FROM", "0")) if tuned else None,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "note": "MLX loads lazily, so cold may include weight loading not counted in init.",
        "stages": {},
    }
    report_path = output / "results.json"
    save_json(report_path, report)

    def measure(name, work):
        ensure_space()
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        value = work()
        mx.synchronize()
        seconds = time.perf_counter() - start
        report["stages"][name] = {"seconds": seconds, "peak_memory_bytes": mx.get_peak_memory()}
        save_json(report_path, report)
        print(f"{name}: {seconds:.3f} s", flush=True)
        return value

    status("Loading image model")
    model = measure(
        "initialization",
        lambda: QwenImage21(model_path=str(root), model_config=ModelConfig.qwen_image_21_turbo()),
    )
    assert model.bits == 4
    sigmas = json.loads((root / "model_index.json").read_text())["sample_sigmas"]
    assert tuple(sigmas) == Qwen21TurboScheduler.SIGMA_NODES

    if tuned or mode == "exact":
        from speedup import optimize

        measure("optimization", lambda: optimize(model, mode=mode))

    progress = StepProgress(nodes(mode, sigmas))
    model.callbacks.register(progress)
    for name, caption in (
        ("cold", "first image"),
        ("warm1", "warm run 1"),
        ("warm2", "warm run 2"),
    ):
        progress.label = f"{mode.title()} · {caption}"
        progress.steps = []
        status(progress.label)
        model.prompt_cache.clear()
        image = measure(name, lambda: model.generate_image(prompt=PROMPT, **config).image)
        report["stages"][name]["sigmas"] = progress.sigmas
        report["stages"][name]["decode_and_convert_seconds"] = (
            time.perf_counter() - progress.decode_start
        )
        report["stages"][name]["steps"] = len(progress.steps)
        assert image.size == (CONFIG["width"], CONFIG["height"])
        assert any(a != b for a, b in image.convert("RGB").getextrema()), "flat output"
        report["stages"][name]["pixel_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
        image.save(output / f"{name}.png")
        save_json(report_path, report)

    warm = [report["stages"][name]["seconds"] for name in ("warm1", "warm2")]
    report["warm_mean_seconds"] = sum(warm) / len(warm)
    report["status"] = "complete"
    save_json(report_path, report)
    status(mode.title() + " complete", False)
    print(f"Results: {report_path}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        status("Benchmark interrupted", False)
        raise
