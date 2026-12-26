#!/usr/bin/env python3
"""Compare baseline and optimized MFLUX q4 benchmark folders (timing, memory, pixel consistency)."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from PIL import Image
from quality import compare_images
from sampling import INDICES, TRAINED, check_schedule, nodes

# decoder and fast_norm may be the optimizations under test: reported per arm, not required to match.
SAME = ("prompt", "transformer_sha256", "versions", "device")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, name, positive=True):
    need(
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0),
        f"invalid {name}: {value!r}",
    )
    return value


def reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def load(folder, mode):
    r = json.loads((folder / "results.json").read_text(), parse_constant=reject_constant)
    need(r["status"] == "complete" and r["mode"] == mode, f"{folder}: need a complete {mode} run")
    need(r["prompt_cache"] is False, f"{mode}: prompt_cache must be false")
    c, stages = r["config"], r["stages"]
    if mode == "exact":
        need(
            r["decoder"] == "float32" and r["fast_norm"] is False and r["lowered_from"] is None,
            "exact: decoder precision must match the reference",
        )
    steps = len(INDICES[mode])
    need(
        type(c["seed"]) is int
        and type(c["num_inference_steps"]) is int
        and c["num_inference_steps"] == steps,
        f"{mode}: need an integer seed and {steps} steps",
    )
    need(number(c["guidance"], "guidance") == 1, f"{mode}: guidance must be 1")
    need(
        all(type(c[k]) is int and c[k] > 0 for k in ("width", "height")),
        f"{mode}: invalid dimensions",
    )
    for name in {"initialization", "cold", "warm1", "warm2", *stages}:
        number(stages[name]["seconds"], f"{mode} {name} seconds")
        number(stages[name]["peak_memory_bytes"], f"{mode} {name} peak memory", False)
    for name in ("cold", "warm1", "warm2"):
        need(
            type(stages[name]["steps"]) is int and stages[name]["steps"] == steps,
            f"{mode} {name}: need {steps} steps",
        )
        # Legacy full-length runs predate per-image schedule recording.
        if mode == "exact" or steps != 8 or "sigmas" in stages[name]:
            check_schedule(stages[name]["sigmas"], nodes(mode, TRAINED))
    mean = (stages["warm1"]["seconds"] + stages["warm2"]["seconds"]) / 2
    need(
        math.isclose(mean, number(r["warm_mean_seconds"], "warm mean"), rel_tol=1e-6, abs_tol=1e-6),
        f"{mode}: warm_mean_seconds disagrees with stage timings",
    )
    images = {}
    for name in ("cold", "warm1", "warm2"):
        # Older runs saved only the second warm run's hash.
        if name == "warm2" and not (folder / f"{name}.png").exists() and mode != "exact":
            continue
        with Image.open(folder / f"{name}.png") as image:
            need(
                image.mode == "RGB" and image.size == (c["width"], c["height"]),
                f"{mode} {name}: wrong image mode or dimensions",
            )
            need(
                hashlib.sha256(image.tobytes()).hexdigest() == stages[name]["pixel_sha256"],
                f"{mode} {name}: pixel hash mismatch",
            )
            images[name] = image.copy()
    return r, images, mean


def summary(r, mean):
    stages = r["stages"]
    setup = sum(stages[n]["seconds"] for n in ("initialization", "optimization") if n in stages)
    return {
        "mode": r["mode"],
        "steps": r["config"]["num_inference_steps"],
        "decoder": r["decoder"],
        "fast_norm": r["fast_norm"],
        "first_image_seconds": stages["cold"]["seconds"],
        "warm_seconds": [stages[n]["seconds"] for n in ("warm1", "warm2")],
        "warm_mean_seconds": mean,
        "cold_total_seconds": setup + stages["cold"]["seconds"],
        "mlx_peak_memory_bytes": max(s["peak_memory_bytes"] for s in stages.values()),
        "warm1_warm2_pixel_hash_match": stages["warm1"]["pixel_sha256"]
        == stages["warm2"]["pixel_sha256"],
    }


def compare(ref, test):
    identical = ref.tobytes() == test.tobytes()
    metrics = compare_images(ref, test)
    values = {k: float(metrics[k]) for k in ("psnr_db", "ssim_luma_approx")}
    if identical:
        values["psnr_db"] = None
    need(all(v is None or math.isfinite(v) for v in values.values()), "non-finite image metric")
    return {"identical": identical, **values}


def comparison(baseline_dir, candidate_dir, mode="exact"):
    base, base_images, base_mean = load(baseline_dir, "baseline")
    opt, opt_images, opt_mean = load(candidate_dir, mode)
    for key in SAME:
        need(base[key] == opt[key], f"runs differ in {key}")
    expected = {**base["config"], "num_inference_steps": len(INDICES[mode])}
    need(opt["config"] == expected, "runs differ in other generation settings")
    identical = all(
        base["stages"][stage]["pixel_sha256"] == opt["stages"][stage]["pixel_sha256"]
        for stage in ("cold", "warm1", "warm2")
    )
    if mode == "exact":
        need(identical, "Exact mode changed pixels. Rejecting the timing.")
    pairs = {
        name: compare(image, opt_images[name])
        for name, image in base_images.items()
        if name in opt_images
    }
    ratio = opt_mean / base_mean
    return {
        "all_pixels_identical": identical,
        "same_schedule": INDICES[mode] == INDICES["baseline"],
        "speedup": 1 / ratio,
        "sample_sizes": {
            "prompts": 1,
            "seeds": 1,
            "cold_runs_per_arm": 1,
            "warm_runs_per_arm": 2,
            "image_pairs": len(pairs),
        },
        "baseline": summary(base, base_mean),
        mode: summary(opt, opt_mean),
        "warm_time_ratio_optimized_over_baseline": ratio,
        "warm_time_reduction_percent": (1 - ratio) * 100,
        "pixel_consistency": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("--mode", choices=sorted(set(INDICES) - {"baseline"}), default="exact")
    args = parser.parse_args()
    report = comparison(args.baseline_dir, args.candidate_dir, args.mode)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"error: {type(error).__name__}: {error}")
