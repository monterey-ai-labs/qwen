"""Time the pinned presets in separate processes and validate each against stock."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from sampling import INDICES

BASE = Path(__file__).resolve().parents[2]
WORK = BASE / ".local/qwen"
TOOL = BASE / "tools/qwen"
PYTHON = WORK / "venv/bin/python"


def run_trial(mode):
    result = subprocess.run(
        [PYTHON, "-u", TOOL / "bench.py", mode],
        cwd=BASE,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    print(result.stdout, end="", flush=True)
    # Use this child's result, even when another invocation has written a newer file.
    path = Path(result.stdout.strip().splitlines()[-1].removeprefix("Results: "))
    if not path.is_file() or path.parent.parent != WORK / mode:
        raise RuntimeError(f"Missing {mode} measurement")
    return path.parent


def compare(baseline, mode, folder):
    output = subprocess.check_output(
        [PYTHON, TOOL / "compare.py", baseline, folder, "--mode", mode],
        cwd=BASE,
    )
    report = json.loads(output)
    dest = folder / "comparison.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Comparison saved in {dest}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=sorted(set(INDICES) - {"baseline"}),
        default=["exact"],
        help="Presets to compare with the eight-step baseline",
    )
    args = parser.parse_args()
    if not PYTHON.exists():
        sys.exit("Set up .local/qwen/venv first. See tools/qwen/README.md.")
    subprocess.run([PYTHON, TOOL / "prepare.py"], cwd=BASE, check=True)
    baseline = run_trial("baseline")
    comparisons = {}
    for mode in args.modes:
        folder = run_trial(mode)
        comparisons[mode] = compare(baseline, mode, folder)
    print("\nMean seconds per warm image")
    base = comparisons[args.modes[0]]["baseline"]
    print(f"baseline   8 steps  {base['warm_mean_seconds']:6.2f} s")
    for mode, report in comparisons.items():
        row = report[mode]
        print(
            f"{mode:10} {row['steps']} steps  {row['warm_mean_seconds']:6.2f} s"
            f"   {report['speedup']:.2f}x   "
            + ("identical pixels" if report["all_pixels_identical"] else "pixels changed")
        )


if __name__ == "__main__":
    main()
