# Local Qwen Image 2.1 Turbo benchmark

Run from the root of this repo on Apple Silicon. This is an offline inference experiment once the files are prepared. The [Qwen research license](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE) limits use to research or evaluation without a separate commercial license. The weights aren’t in this repo.

## Retested on December 26, 2026

A fresh copy of this repo on the same M5 Pro made the published image in all six modes, pixel for pixel. This time the Mac was on battery and slowed by about a quarter as it warmed up, so times from different modes run one after another aren’t comparable. `alternate.py` and `paired.py` switch between versions on every prompt instead.

**Fast took half the time: 13.74 seconds per image, down from 27.63 (2.01×).** It does four steps instead of eight, so the picture changes.

| Prompt | Original | Fast | Speed |
| --- | ---: | ---: | ---: |
| Kingfisher | 27.00 | 13.50 | 2.00× |
| Alps poster | 27.74 | 13.47 | 2.06× |
| Rainy street | 28.15 | 14.26 | 1.97× |
| **Mean** | **27.63** | **13.74** | **2.01×** |

**Exact was 1.04× faster over six prompts**, 28.44 seconds against 29.47. It was quicker on every prompt, and every step and pixel matched.

```sh
.local/qwen/venv/bin/python tools/qwen/alternate.py
```

## Exact results on the M5 Pro

The 4-bit model generated a 1024 × 1024 image in **21.58 seconds** on average, down from **22.31 seconds** over six prompts. That is **1.03×**. The twofold target would require 11.15 seconds. Every output matched the baseline at all eight sampling steps, at the decoder’s full precision and in the saved RGB pixels.

I timed this on December 21, 2026 with a 20-core M5 Pro GPU, 64 GB of unified memory, MLX 0.32.5 and MFLUX 0.24.0. Each pair used the same 4-bit weights, prompt, seed, guidance of 1.0 and all eight noise levels. The two variants alternated which ran first, starting with Exact. All times are seconds per image. The first pair includes first-use costs.

| Prompt | Seed | Original | Exact | Saved |
| --- | ---: | ---: | ---: | ---: |
| Still life | 42 | 22.07 | 21.35 | 0.72 |
| Kingfisher | 731 | 21.99 | 21.37 | 0.62 |
| Alps poster | 731 | 22.24 | 21.51 | 0.73 |
| Rainy street | 731 | 22.32 | 21.64 | 0.68 |
| Glass prisms | 9103 | 22.65 | 21.75 | 0.90 |
| Rice fields | 1108 | 22.57 | 21.84 | 0.73 |
| **Mean** | | **22.31** | **21.58** | **0.73** |

The timing includes tokenization, fresh prompt encoding, generation, decoding, conversion to a PIL image and waiting for the GPU to finish. Setup, validation and PNG writes are outside the timer. No prompt or generation result is reused. The six comparisons share one loaded model. The raw images, prompts, run order, times and hashes are in `.local/qwen/paired/20261221T114338487748Z/`.

### Why the result is short of 2×

I timed just the 1,792 large image matrix multiplications from eight steps, using the checkpoint’s real weights and random inputs of the same shapes. They took 14.99, 16.42 and 16.70 seconds. A fresh process repeated the test in 16.41, 16.57 and 16.43 seconds. Even the fastest run exceeded the 11.15-second budget before attention, text encoding or image decoding. These measurements describe the current implementation on this Mac.

Exact reads the shared scaling values once per image layer and applies them during [normalization](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/layer_norm.metal). It keeps the original 4-bit projections and sampling schedule. The decoder skips discarded video frames and combines normalization and activation at the original precision. Its Metal kernel preserves the [order of summation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/reduction/reduce_col.h) used by MLX 0.32.5. This version is pinned because a different order can change pixels.

The decoder-only version averaged 22.67 seconds against 23.36 seconds in an earlier six-prompt comparison. Reversing the pair order and testing the combined changes produced the table above. The Mac’s speed varied between rounds, so compare versions within a round.

### Still life in separate processes

Each version started with a fresh model. The first image includes lazy loading and compilation. The two repeats use the same prompt and seed with fresh encoding. All three pairs had identical pixels.

| Mode | First | Warm 1 | Warm 2 | Warm mean | Peak MLX memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 23.08 | 22.30 | 22.22 | 22.26 | 22.55 GiB |
| Exact | 22.30 | 21.73 | 22.18 | 21.96 | 22.67 GiB |

The warm speedup was 1.01×. [Open the verified still life](../../baseline.png).

I also checked the default command against the original with seed 22341. Both saved images matched pixel for pixel. “A pear.” took 21.34 seconds with Exact and 23.11 seconds with the original. A 552-character bookshop prompt took 22.01 and 22.50 seconds respectively. These two checks are separate from the six-prompt mean.

## Generate locally

Exact is the default. After setup, pass one or more prompts. Each image uses fresh prompt encoding and the same loaded model. The command writes PNGs and timings under `.local/qwen/images/`, separate from the public benchmark.

```sh
.local/qwen/venv/bin/python tools/qwen/generate.py --mode exact --seed 42 "A kingfisher on a branch over a river"
```

## Reproduce

Use the existing environment if present. For a clean setup install Python 3.12 and uv, then run these commands from the project root.

```sh
uv venv --python 3.12 .local/qwen/venv
uv pip install --python .local/qwen/venv/bin/python --no-cache mflux==0.24.0 mlx==0.32.5
```

The first command verifies the pinned files and compares full image runs. The second alternates six pairs, starting with Exact. The third isolates the large matrix multiplications.

```sh
.local/qwen/venv/bin/python tools/qwen/run.py
.local/qwen/venv/bin/python tools/qwen/paired.py --exact-first
.local/qwen/venv/bin/python tools/qwen/projection_probe.py
```

The preparation step verifies each file against pinned checksums. It works offline with the saved weights and only contacts Hugging Face to fetch missing files. Interrupted downloads resume where HTTP ranges are supported. The third encoder shard is entirely visual and language-output weights unused by text-to-image inference, so the text-only loader needs just shards 0 and 1. Plan on approximately 8.98 GB of weights plus the Python environment, output files, swap headroom and 4 GiB disk reserve for inference. On a space-constrained machine, an empty temporary volume of at least 2.5 GiB mounted at `.local/qwen/ram` can hold the largest text encoder shard. On removal of this volume, that shard must be downloaded again or supplied from another local copy. The helper never formats a drive. Do not unmount the volume during a run.

For already verified files, run individual trials offline. A small metadata-only first transformer shard supplies the 4-bit setting required by the MFLUX 0.24.0 directory loader. The original weight file is hashed and left intact.

```sh
.local/qwen/venv/bin/python tools/qwen/bench.py baseline
.local/qwen/venv/bin/python tools/qwen/bench.py exact
.local/qwen/venv/bin/python tools/qwen/decoder_probe.py
.local/qwen/venv/bin/python tools/qwen/test_speedup.py
```

## How comparisons are checked

- [4-bit MLX transformer](https://huggingface.co/abenzerps/Qwen-Image-2.1-Turbo-Quantized), [4-bit text encoder](https://huggingface.co/mflux-community/qwen-image-2-1-turbo-mflux-q4) and [Qwen processor, scheduler and VAE](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) revisions are fixed in `prepare.py`.
- `compare.py` rejects a changed pixel in any Exact run. `paired.py` also checks the eight intermediate states and the full decoder result. The evidence covers these prompts, seeds, software versions and device.
- Other presets are optional. Optimized lowers decoder precision. Stock four uses MFLUX’s schedule at indices 0, 2, 4 and 6. Fast uses 0, 2, 5 and 7. Preview uses 0, 4 and 7. All three shorter schedules change the output. To include every preset, use `run.py --modes exact optimized stock4 fast preview`.
- Timings, images and comparisons live in `.local/qwen/<mode>/<timestamp>/`. The app shows the extra comparisons only when the verified baseline pixels and warm times match. To refresh the measurements, pass the five result folders to `samples.py` in baseline, exact, stock4, fast and preview order. Pass `--paired` followed by the six-prompt folder to include those timings. After a refresh, the app compares all presets against the latest verified baseline. The older table below keeps its original reference.

## Earlier trials that changed the output

These earlier trials used the same hardware and software. The speed ratios use the original 23.56-second baseline from that round. Only the shorter schedules reached 2×, and each of those changed the output. Times are seconds per image.

| Preset | Steps | First | Warm 1 | Warm 2 | Warm mean | Speed | Luma SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Baseline](../../baseline.png) | 8 | 23.89 | 24.01 | 23.10 | 23.56 | 1.00× | 1 |
| [Optimized](../../optimized.png) | 8 | 20.95 | 20.74 | 20.84 | 20.79 | 1.13× | 0.999 |
| [Stock four](../../stock4.png) | 4 | 13.49 | 13.70 | 12.60 | 13.15 | 1.79× | 0.754 |
| [Fast](../../fast.png) | 4 | 12.38 | 11.09 | 11.14 | 11.12 | 2.12× | 0.814 |
| [Preview](../../preview.png) | 3 | 8.94 | 8.57 | 8.65 | 8.61 | 2.74× | 0.723 |

Fast kept more texture on the lemon and the wall than the built-in four-step schedule. The lighting and rosemary changed relative to the eight-step run. Preview is for drafts. Use Exact for matching pixels. The two eight-step images differ slightly (52.76 dB RGB PSNR). Peak MLX allocation fell from 22.55 GiB to 14.79 GiB.

These results cover one prompt used to choose the schedule. Different prompts and sustained workloads can take longer. All three generations per mode had matching pixel hashes within that mode.

### Three more prompts

After choosing the presets, I ran three more prompts with seed 731 at 1024 × 1024. Each mode started a fresh process and ran the three prompts in order, once each. The first image in each column includes initial loading inside generation. Times are seconds. Later runs on the same Mac took longer. Fast averaged 2.00× and Preview averaged 2.81× the baseline speed.

| Prompt | Baseline | Fast | Preview |
| --- | ---: | ---: | ---: |
| Kingfisher | 28.92 | 14.65 | 9.56 |
| Alps poster | 29.17 | 15.06 | 11.29 |
| Rainy street | 32.00 | 15.43 | 11.17 |
| Mean | 30.03 | 15.05 | 10.67 |

## Yukon experiments

[Yukon’s Qwen 4 task](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/blob/main/TASK.md) scores text on an M5 Max. [Predicting multiple tokens](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/pull/3) relies on a text prediction head. The transferable ideas were [removing repeated work](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/pull/650) and [timing alternatives after checking output](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/pull/829). Packing the projections in a real transformer block preserved its values but took 84–85 ms versus 80–81 ms in a small test, so it stayed out. Starting at half resolution produced double edges. The full-resolution short schedules worked better.

The two [public local test prompts](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/tree/main/correctness_prompts/qwen4-35b-a3b-mlx-v1) contain repeated passages on memory management and spacecraft navigation. Copying and verifying repeated text helps that workload. New image noise and full-frame attention leave no equivalent text to copy. The review covered 91 promoted submissions on [Qwen 4](https://www.yukon.org/mlxfast?benchmark=qwen4-35b-a3b&platform=mlx) at the time of testing, plus the [Qwen 3.8 results](https://www.yukon.org/mlxfast?benchmark=qwen38&platform=mlx). The public notes describe the changes. I couldn't verify the private prompts used by the solvers.

The optional `claude.py` helper uses Opus 5.5 at high effort through an existing Claude Max subscription. It records usage in `.local/qwen/usage.json`. Model inference and all timers run on the Mac.
