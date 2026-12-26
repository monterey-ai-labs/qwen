"""Small offline checks. No checkpoint download or full image generation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler
from mflux.models.qwen21.model.qwen21_vae.qwen21_dup_up import Qwen21DupUp
from PIL import Image

from compare import comparison, load
from exact import channels_last, exact_transformer
from paired import check_pair
from sampling import INDICES, TRAINED, ShortSchedule, check_schedule, nodes
from speedup import StillShortcut


class OptimizationTests(unittest.TestCase):
    def test_image_scaling_preserves_block_outputs(self):
        from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer_block import (
            Qwen21TransformerBlock,
        )
        from mlx.utils import tree_map

        mx.random.seed(344)
        block = Qwen21TransformerBlock(dim=256, num_attention_heads=2, attention_head_dim=128)
        block.update(tree_map(lambda x: x.astype(mx.bfloat16), block.parameters()))
        reference = SimpleNamespace(transformer_blocks=[block])
        candidate = exact_transformer(reference).transformer_blocks[0]
        self.assertIsNot(candidate, block)
        self.assertIs(candidate.attn, block.attn)
        self.assertNotIn("image_forward", vars(block))
        for size in (19, 128):
            inputs = [
                mx.random.normal((1, size, 256), dtype=mx.bfloat16),
                *[mx.random.normal((1, 2, 31, 128), dtype=mx.bfloat16) for _ in range(2)],
                *[
                    mx.broadcast_to(
                        mx.random.normal((1, 1, 512), dtype=mx.bfloat16), (1, size, 512)
                    )
                    for _ in range(2)
                ],
                mx.random.normal((size, 64)),
                mx.random.normal((size, 64)),
            ]
            original = mx.compile(block.image_forward)(*inputs)
            actual = mx.compile(candidate.image_forward)(*inputs)
            self.assertTrue(mx.array_equal(original.view(mx.uint16), actual.view(mx.uint16)).item())

    def test_exact_timing_rejects_one_changed_warm_pixel(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp) / mode for mode in ("baseline", "exact")]
            for folder in folders:
                folder.mkdir()
                stages = {"initialization": dict(seconds=0.3, peak_memory_bytes=4096)}
                for name in ("cold", "warm1", "warm2"):
                    image = Image.new("RGB", (16, 16))
                    if folder.name == "exact" and name == "warm2":
                        image.putpixel((5, 5), (0, 1, 0))
                    image.save(folder / f"{name}.png")
                    stages[name] = dict(
                        seconds=1,
                        peak_memory_bytes=4096,
                        steps=8,
                        sigmas=nodes(folder.name, TRAINED),
                        pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                    )
                record = dict(
                    status="complete",
                    mode=folder.name,
                    prompt_cache=False,
                    prompt="test",
                    config=dict(seed=42, guidance=1, width=16, height=16, num_inference_steps=8),
                    decoder="float32",
                    fast_norm=False,
                    lowered_from=None,
                    device="test",
                    warm_mean_seconds=1,
                    stages=stages,
                    transformer_sha256="same",
                    versions={},
                )
                (folder / "results.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "changed pixels"):
                comparison(*folders)

    def test_full_precision_channel_kernel(self):
        import mlx.nn as nn
        from mflux.models.qwen21.model.qwen21_vae.blocks import ChannelNorm

        for c in (144, 288, 576, 1152):
            norm = ChannelNorm(c, text_mode=True)
            norm.gamma = mx.random.normal((c,), key=mx.random.key(c)).astype(mx.bfloat16)
            x = mx.random.normal((1, 128, 256, c), key=mx.random.key(42))
            x[:, 0, 0, :] = 0
            x[:, 1, 1, :] *= 1e-17
            for value in [x.transpose(0, 3, 1, 2), mx.contiguous(x.transpose(0, 3, 1, 2))]:
                for silu in (True, False):
                    expected = norm(value)
                    if silu:
                        expected = nn.silu(expected)
                    result = channels_last(value, norm, silu=silu).transpose(0, 3, 1, 2)
                    self.assertTrue(
                        mx.array_equal(result.view(mx.uint32), expected.view(mx.uint32)).item(),
                        (c, silu),
                    )
        with self.assertRaisesRegex(ValueError, "feature map"):
            channels_last(mx.zeros((1, 144, 8, 8)), norm, silu=False)

    def test_pair_rejects_hidden_differences(self):
        item = dict(sigmas=TRAINED, step_hashes=["a"] * 8, decoder_hash="b", pixel_sha256="c")
        check_pair(item, dict(item))
        for key in item:
            with self.assertRaisesRegex(ValueError, key):
                check_pair(item, {**item, key: "changed"})

    def test_shortcut_matches_both_temporal_layouts(self):
        for channels in (8, 16):
            for factor in (1, 2):
                original = Qwen21DupUp(channels, 8, factor)
                fast = StillShortcut(original)
                shape = (2, 3, 7, channels)
                x = mx.arange(2 * 3 * 7 * channels).reshape(shape).transpose(0, 3, 1, 2)
                for value in (x, mx.contiguous(x)):
                    self.assertTrue(mx.array_equal(fast(value), original(value)).item())

    def test_schedule_is_local(self):
        self.assertEqual(TRAINED, Qwen21TurboScheduler.SIGMA_NODES)
        for mode, indices in INDICES.items():
            cfg = SimpleNamespace(num_inference_steps=len(indices), guidance=1.0, image_path=None)
            cfg.scheduler = Qwen21TurboScheduler(cfg)
            if mode in ("fast", "preview"):
                ShortSchedule(mode).call_before_loop(cfg)
            check_schedule(cfg.scheduler.sigmas.tolist(), nodes(mode, TRAINED))
            self.assertEqual(Qwen21TurboScheduler.SIGMA_NODES, TRAINED)
            check_schedule(
                Qwen21TurboScheduler(SimpleNamespace(num_inference_steps=8)).sigmas.tolist(),
                [*TRAINED, 0.0],
            )

    def test_reject_wrong_length(self):
        cfg = SimpleNamespace(num_inference_steps=8, guidance=1.0, image_path=None)
        cfg.scheduler = Qwen21TurboScheduler(cfg)
        with self.assertRaises(ValueError):
            ShortSchedule("fast").call_before_loop(cfg)

    def test_presets_match_their_images(self):
        root = Path(__file__).resolve().parents[2]
        data = json.loads((root / "tools/qwen/presets.json").read_text())
        with Image.open(root / "baseline.png") as image:
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            self.assertEqual(digest, data["baselinePixels"])
            self.assertEqual(digest, data["exact"]["pixels"])
        for row in data["rows"]:
            with Image.open(root / f"{row['mode']}.png") as image:
                self.assertEqual(image.size, (1024, 1024))
                self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), row["pixels"])

    def test_changed_schedule_cannot_pass_as_stock(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            # The validator checks the observed sigma sequence before loading images.
            stage = dict(seconds=1, peak_memory_bytes=1, steps=4, sigmas=nodes("stock4", TRAINED))
            record = dict(
                status="complete",
                mode="fast",
                prompt_cache=False,
                config=dict(seed=42, guidance=1, width=1024, height=1024, num_inference_steps=4),
                stages=dict(initialization=stage, cold=stage, warm1=stage, warm2=stage),
            )
            (directory / "results.json").write_text(json.dumps(record))

            with self.assertRaisesRegex(ValueError, "Unexpected noise levels"):
                load(directory, "fast")
            with self.assertRaisesRegex(ValueError, "complete baseline"):
                comparison(directory, directory)


if __name__ == "__main__":
    unittest.main()
