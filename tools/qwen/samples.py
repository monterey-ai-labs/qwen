"""Pin the verified full-precision and shorter measurements for a local build."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from bench import CONFIG, DIGEST, PROMPT, save_json
from compare import comparison, load, need, number
from paired import CASES, check_pair
from sampling import TRAINED, check_schedule, nodes

BASE = Path(__file__).resolve().parents[2]
MODES = {"exact": "Exact", "stock4": "Standard", "fast": "Fast", "preview": "Preview"}


def paired_timings(folder, base):
    """Export only checked timings. Keep new prompts and personal paths local."""
    data = json.loads((folder / "results.json").read_text())
    need(data["status"] == "complete" and not data["prompt_cache"], "Incomplete paired runs")
    need(
        data["transformer_sha256"] == DIGEST and data["device"] == base["device"],
        "Wrong device or weights",
    )
    need(all(data[k] == v for k, v in base["versions"].items()), "Mismatched versions")
    code = Path(__file__).with_name("exact.py").read_bytes()
    need(data["exact_sha256"] == hashlib.sha256(code).hexdigest(), "Exact implementation changed")
    timings = []
    for case, pair in zip(CASES, data["pairs"], strict=True):
        label, seed, prompt = case
        need(pair["label"] == label and pair["prompt"] == prompt, "Wrong paired prompt")
        need(pair["config"] == dict(CONFIG, seed=seed), "Wrong paired config")
        check_pair(pair["baseline"], pair["exact"])
        check_schedule(pair["exact"]["sigmas"], nodes("exact", TRAINED))
        need(len(pair["exact"]["step_hashes"]) == 8, "Missing step hashes")
        times = {"label": label}
        for mode in ("baseline", "exact"):
            with Image.open(folder / f"{label}-{mode}.png") as image:
                need(image.mode == "RGB" and image.size == (1024, 1024), "Wrong image dimensions")
                need(
                    hashlib.sha256(image.tobytes()).hexdigest() == pair[mode]["pixel_sha256"],
                    "Changed PNG",
                )
            times[mode] = number(pair[mode]["seconds"], "paired seconds")
        timings.append(times)
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--paired", type=Path)
    for mode in MODES:
        parser.add_argument(mode, type=Path)
    args = parser.parse_args()
    base, _, _ = load(args.baseline, "baseline")
    need(base["prompt"] == PROMPT and base["config"] == CONFIG, "Expected the public still life")
    need(
        base["transformer_sha256"] == DIGEST and base["device"] == "Apple M5 Pro",
        "Wrong model or device",
    )
    rows = []
    for mode, name in MODES.items():
        folder = getattr(args, mode)
        metrics = comparison(args.baseline, folder, mode)
        result = json.loads((folder / "results.json").read_text())
        cold, first, second = [result["stages"][key] for key in ("cold", "warm1", "warm2")]
        need(metrics[mode]["warm1_warm2_pixel_hash_match"], "Warm images differ")
        rows.append(
            dict(
                name=name,
                mode=mode,
                steps=first["steps"],
                cold=cold["seconds"],
                warm1=first["seconds"],
                warm2=second["seconds"],
                seconds=result["warm_mean_seconds"],
                pixels=first["pixel_sha256"],
                decode=first["decode_and_convert_seconds"],
                at=round((folder / "results.json").stat().st_mtime * 1000),
                peakMemoryBytes=metrics[mode]["mlx_peak_memory_bytes"],
            )
        )
    exact = rows.pop(0)
    need(exact["pixels"] == base["stages"]["warm1"]["pixel_sha256"], "Changed exact output")
    if args.paired:
        exact["pairs"] = paired_timings(args.paired, base)
    # The two lossless PNGs decode to the same pixels. Keep one asset.
    shutil.copyfile(args.baseline / "warm1.png", BASE / "baseline.png")
    for row in rows:
        mode = row["mode"]
        shutil.copyfile(getattr(args, mode) / "warm1.png", BASE / f"{mode}.png")
    save_json(
        BASE / "tools/qwen/presets.json",
        {
            "baselinePixels": base["stages"]["warm1"]["pixel_sha256"],
            "baselineWarm1": base["stages"]["warm1"]["seconds"],
            "baselineWarm2": base["stages"]["warm2"]["seconds"],
            "exact": exact,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
