"""Scores for a generated frame against the real frame from the satellite.

Image quality   MSE, RMSE (K), PSNR, SSIM, FSIM
Cloud position  motion_err: how far cloud features ended up from where they really were (km)
Cloud shape     csi_cold:   overlap of cloud tops colder than 235 K (1 = perfect)
Blur            sharpness:  fine detail kept, relative to the real frame (1 = same, below 1 = blurred)
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

from . import BT_SPAN, normalise

COLD = 235.0  # K, usual threshold for deep convective cloud

# name: (label, unit, higher is better)
INFO = {
    "rmse": ("RMSE", "K", False), "mse": ("MSE", "K²", False), "psnr": ("PSNR", "dB", True),
    "ssim": ("SSIM", "", True), "fsim": ("FSIM", "", True),
    "motion_err": ("Cloud position error", "km", False),
    "csi_cold": ("Cold-cloud overlap (CSI)", "", True), "sharpness": ("Sharpness", "", None),
}


def _valid_box(bad):
    """Largest simple crop without missing pixels: trim whichever edge is worst until clean."""
    r0, c0, (r1, c1) = 0, 0, bad.shape
    while bad[r0:r1, c0:c1].any():
        b = bad[r0:r1, c0:c1]
        edges = [b[0].mean(), b[-1].mean(), b[:, 0].mean(), b[:, -1].mean()]
        if max(edges) == 0 or min(b.shape) < 64:
            return None  # the gap is inside the image, so no clean rectangle by trimming
        k = int(np.argmax(edges))
        r0, r1, c0, c1 = r0 + (k == 0), r1 - (k == 1), c0 + (k == 2), c1 - (k == 3)
    return np.s_[r0:r1, c0:c1]


def feature_offsets(pred, truth, block=40, reach=8, min_std=4.0):
    """Offset in pixels between matching cloud features, one value per textured cloudy block.

    Takes a patch of the real frame and finds where it best matches in the generated frame
    (normalised cross-correlation, as in operational cloud-motion winds). It is a different
    algorithm from those used to generate frames, so no method marks its own work.
    """
    pred, truth, out = pred.astype(np.float32), truth.astype(np.float32), []
    for r in range(reach, truth.shape[0] - block - reach + 1, block):
        for c in range(reach, truth.shape[1] - block - reach + 1, block):
            t = truth[r:r + block, c:c + block]
            if t.std() < min_std or np.percentile(t, 25) > 275:
                continue
            area = pred[r - reach:r + block + reach, c - reach:c + block + reach]
            m = cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED)
            y, x = np.unravel_index(np.argmax(m), m.shape)
            if m[y, x] < 0.5 or y in (0, 2 * reach) or x in (0, 2 * reach):
                out.append(float(reach))  # no match: counts as the maximum error, not ignored
                continue

            def peak(lo, mid, hi):  # sub-pixel position from a parabola through three points
                d = lo - 2 * mid + hi
                return 0.0 if d == 0 else 0.5 * (lo - hi) / d
            dy = y - reach + peak(m[y - 1, x], m[y, x], m[y + 1, x])
            dx = x - reach + peak(m[y, x - 1], m[y, x], m[y, x + 1])
            out.append(float(np.hypot(dx, dy)))
    return out


def _detail(x):
    x = x.astype(np.float32)
    return float((x - cv2.GaussianBlur(x, (0, 0), 2.0)).std())


def score(pred, truth, pixel_km=4.0, fsim=True) -> dict:
    """All metrics for one frame pair, in Kelvin. NaN pixels are ignored."""
    bad = np.isnan(pred) | np.isnan(truth)
    if bad.all():
        raise ValueError("No valid pixels in common")
    d = (pred - truth)[~bad]
    mse = float(np.mean(d.astype(np.float64) ** 2))
    cold_p, cold_t = (pred < COLD) & ~bad, (truth < COLD) & ~bad
    union = int((cold_p | cold_t).sum())
    out = {"mse": mse, "rmse": mse ** 0.5, "psnr": 10 * np.log10(BT_SPAN ** 2 / max(mse, 1e-9)),
           "csi_cold": float((cold_p & cold_t).sum() / union) if union >= 50 else np.nan,
           "ssim": np.nan, "fsim": np.nan, "motion_err": np.nan, "sharpness": np.nan}
    if 0 < bad.mean() < 0.002:  # a few lost pixels: make them equal in both, then score the whole frame
        fill = float(np.nanmean(truth))
        pred, truth, bad = np.where(bad, fill, pred), np.where(bad, fill, truth), np.zeros_like(bad)
    box = _valid_box(bad)
    if box is not None:
        p, t = pred[box], truth[box]
        out["ssim"] = float(structural_similarity(normalise(p), normalise(t), data_range=1.0,
                                                  gaussian_weights=True, sigma=1.5, use_sample_covariance=False))
        if fsim:
            import piq
            x, y = [torch.from_numpy(np.clip(normalise(v), 0, 1).astype(np.float32))[None, None] for v in (p, t)]
            out["fsim"] = float(piq.fsim(x, y, data_range=1.0, chromatic=False))
        off = feature_offsets(p, t)
        out["motion_err"] = float(np.mean(off)) * pixel_km if off else np.nan
        out["sharpness"] = _detail(p) / max(_detail(t), 1e-6)
    return {k: float(out[k]) for k in INFO}


def scene_change(a, b):
    """How much the scene changed between the inputs (K): used to compare calm and active scenes."""
    return float(np.sqrt(np.nanmean((a - b) ** 2)))
