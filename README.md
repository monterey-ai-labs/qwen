# qwen image 2.1 turbo

How fast can a Mac generate an image with the 4-bit model? Compare timed runs on an M5 Pro.

**[Open it](https://opentoken-projects.vercel.app/qwen/)** · **[On OpenToken](https://opentoken2.vercel.app/p/qwen)**

Want to change something? Fork it and open a pull request. If it works in the browser, it merges by itself and is live a couple of minutes later. More in [AGENTS.md](AGENTS.md).

Fast mode makes an image in half the time (2.01× in the [latest test](tools/qwen/README.md)) by doing four steps instead of eight, which changes some details. Exact mode keeps every pixel and is about 3% faster.

This is the timing chart from the post, with every run behind it and the scripts that made the images.

## Where things are

Plain JavaScript. No build step.

| | |
|---|---|
| `app.js` | the chart, the pictures and the run details |
| `timings.json` | every timed run, its settings and a hash of its pixels |
| `*.png` | the image each run made from the same prompt and seed |
| `tools/qwen/` | the scripts that speed up the model, time it and compare the pixels. Start with [its README](tools/qwen/README.md) |

Each time averages two runs after a warm-up, at 1024 × 1024 with seed 42. A picture is only shown if its hash matches the timed run, so new timings need new images.

## Sources

The code is MIT. The images aren’t covered by that.

- The images were made on the Mac with Qwen Image 2.1 Turbo, a model by the Qwen team. The model isn’t included. Its [research licence](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE) covers research and evaluation only, so don’t use the images commercially without checking it.
- `lib/`: [Preact](https://preactjs.com), MIT. The icons in `icons.js` are from [Lucide](https://lucide.dev), ISC.
