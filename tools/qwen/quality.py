import numpy as np
from PIL import Image


def compare_images(ref: Image.Image, test: Image.Image, window: int = 11) -> dict:
    """RGB PSNR (dB) and approximate luma SSIM (uniform window, valid region only)."""
    if ref.mode != "RGB" or test.mode != "RGB":
        raise ValueError("Both images must be RGB")
    if ref.size != test.size:
        raise ValueError("Image sizes differ")
    if not 1 < window <= min(ref.size):
        raise ValueError("Invalid window size")

    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)

    mse = np.mean((a - b) ** 2)
    psnr = float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))

    weights = np.array([0.299, 0.587, 0.114])  # BT.601 luma
    x, y = a @ weights, b @ weights

    def box_mean(v):
        s = np.pad(v, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        w = window
        return (s[w:, w:] - s[:-w, w:] - s[w:, :-w] + s[:-w, :-w]) / (w * w)

    mx, my = box_mean(x), box_mean(y)
    vx = np.maximum(box_mean(x * x) - mx * mx, 0)
    vy = np.maximum(box_mean(y * y) - my * my, 0)
    cov = box_mean(x * y) - mx * my

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return {"psnr_db": psnr, "ssim_luma_approx": float(ssim.mean())}
