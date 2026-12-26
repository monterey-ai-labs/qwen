import json
import platform
import resource
import statistics
import time
from importlib.metadata import version
import mlx.core as mx

M, K, N1 = 4096, 4096, 4096
GS, BITS, RUNS, LIMIT = 64, 4, 5, 2 << 30
mx.set_cache_limit(256 << 20)
peak_all = 0


def rss_mib():
    scale = 1 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / (1 << 20)


def note_peak():
    global peak_all
    peak = mx.get_peak_memory()
    peak_all = max(peak_all, peak)
    if peak >= LIMIT:
        raise SystemExit(f"ABORT: MLX peak {peak / (1 << 30):.2f} GiB reached the 2 GiB budget")
    return peak / (1 << 20)


def bench(name, n, fn):
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    mx.eval(fn())
    mx.synchronize()
    times = []
    for i in range(RUNS):
        start = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        times.append(time.perf_counter() - start)
        if i < RUNS - 1:
            del out
    med = statistics.median(times)
    print(
        json.dumps(
            {
                "case": name,
                "N": n,
                "median_ms": round(med * 1000, 3),
                "min_ms": round(min(times) * 1000, 3),
                "max_ms": round(max(times) * 1000, 3),
                "eff_TFLOP_s": round(2 * M * n * K / med / 1e12, 3),
                "mlx_peak_MiB": round(note_peak(), 1),
                "process_maxrss_MiB": round(rss_mib(), 1),
            }
        ),
        flush=True,
    )
    return out


def delta(label, a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    d = a - b
    rms = mx.sqrt(mx.mean(d * d))
    rel = rms / mx.sqrt(mx.mean(b * b))
    mx.eval(rms, rel)
    print(
        json.dumps(
            {
                "delta": label,
                "rms": rms.item(),
                "relative_rms": rel.item(),
                "max_abs": mx.max(mx.abs(d)).item(),
            }
        ),
        flush=True,
    )
    note_peak()


print(
    json.dumps(
        {
            "mlx": version("mlx"),
            "device": mx.device_info().get("device_name"),
            "scope": "single matmul microbenchmark, NOT image generation time",
        }
    ),
    flush=True,
)
xkey, k1, k3 = mx.random.split(mx.random.key(1234), 3)
xb = mx.random.normal((M, K), key=xkey).astype(mx.bfloat16)
xf = xb.astype(mx.float16)
mx.eval(xb, xf)

for N, key in ((N1, k1), (3 * N1, k3)):
    w = (mx.random.normal((N, K), key=key) * 0.02).astype(mx.bfloat16)
    wq, sb, bb = mx.quantize(w, group_size=GS, bits=BITS, mode="affine")
    mx.eval(wq, sb, bb)
    del w
    sf, bf = sb.astype(mx.float16), bb.astype(mx.float16)
    db = mx.dequantize(wq, sb, bb, group_size=GS, bits=BITS, mode="affine").astype(mx.bfloat16)
    df = db.astype(mx.float16)
    mx.eval(sf, bf, db, df)

    def qmm(x, q, s, b):
        return mx.quantized_matmul(
            x, q, scales=s, biases=b, transpose=True, group_size=GS, bits=BITS, mode="affine"
        )

    ref = bench("q4_bf16", N, lambda: qmm(xb, wq, sb, bb))
    for name, fn in (
        ("q4_fp16", lambda: qmm(xf, wq, sf, bf)),
        ("dense_bf16", lambda: xb @ db.T),
        ("dense_fp16", lambda: xf @ df.T),
    ):
        out = bench(name, N, fn)
        print(json.dumps({"output_dtype": str(out.dtype)}))
        delta(f"{name}_vs_q4_bf16_N{N}", out, ref)
        del out
    if N == 3 * N1:
        del db, df
        for tag, x, s, b in (("bf16", xb, sb, bb), ("fp16", xf, sf, bf)):
            parts = [
                tuple(mx.contiguous(a[i * N1 : (i + 1) * N1]) for a in (wq, s, b)) for i in range(3)
            ]
            mx.eval(parts)
            fused = bench(f"qkv_fused_{tag}", N, lambda: qmm(x, wq, s, b))
            split = bench(f"qkv_split3_{tag}", N, lambda: [qmm(x, *p) for p in parts])
            joined = mx.concatenate(split, axis=-1)
            delta(f"qkv_split3_vs_fused_{tag}", joined, fused)
            del parts, fused, split, joined
    del ref

print(
    json.dumps(
        {
            "overall_mlx_peak_MiB": round(peak_all / (1 << 20), 1),
            "process_maxrss_MiB": round(rss_mib(), 1),
            "note": "concurrent downloads can perturb timings; rerun when idle",
        }
    )
)
