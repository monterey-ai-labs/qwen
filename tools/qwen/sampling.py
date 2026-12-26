"""Short text-to-image schedules for the pinned Qwen 2.1 Turbo model."""

import math

# sample_sigmas in the pinned Qwen model_index.json, for offline result checks.
TRAINED = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)

# Keep the checkpoint's last low-noise pass. MFLUX's standard four-step
# interpolation ends its model evaluations earlier, at sigma 0.704534.
INDICES = {
    "baseline": tuple(range(8)),
    "exact": tuple(range(8)),
    "optimized": tuple(range(8)),
    "stock4": (0, 2, 4, 6),
    "fast": (0, 2, 5, 7),
    "preview": (0, 4, 7),
}


def nodes(mode, trained):
    if len(trained) != 8:
        raise ValueError("Expected the eight Qwen Image 2.1 Turbo noise levels")
    return [trained[i] for i in INDICES[mode]] + [0.0]


def check_schedule(actual, expected):
    if len(actual) != len(expected) or not all(
        math.isclose(a, b, abs_tol=1e-7) for a, b in zip(actual, expected)
    ):
        raise ValueError(f"Unexpected noise levels: {actual}")


class ShortSchedule:
    """Install on a dedicated inference model. Only change this generation's scheduler."""

    def __init__(self, mode):
        if mode not in ("fast", "preview"):
            raise ValueError("Expected fast or preview")
        self.mode = mode

    def call_before_loop(self, config, **_):
        import mlx.core as mx
        from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler

        if (
            type(config.scheduler) is not Qwen21TurboScheduler
            or config.image_path is not None
            or config.num_inference_steps != len(INDICES[self.mode])
            or config.guidance != 1
        ):
            raise ValueError("Incompatible Qwen Turbo text-to-image settings")
        # In MFLUX 0.24.0 both timestep selection and the Euler update read
        # this array. Replace it before step 0, without changing class defaults.
        config.scheduler._sigmas = mx.array(
            nodes(self.mode, Qwen21TurboScheduler.SIGMA_NODES), dtype=mx.float32
        )
