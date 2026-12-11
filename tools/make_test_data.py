"""Build ARTIFICIAL test data to check that the code runs. Never report results from it.

It takes one real GOES image and moves, grows and dissolves its clouds with a formula, so the
true frame is known at every minute. Everything it writes is labelled SYNTHETIC-TEST.

  python tools/make_test_data.py path/to/real_goes_c13.nc data/synthetic
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aviral.goes import pack  # noqa: E402
from aviral.io import Frame, read_goes, write_nc  # noqa: E402


def scene(img, minute, seed):
    """The image at a given minute: rotation + drift + slowly changing cloud-top temperature."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    t = minute / 30.0
    ang = rng.uniform(0, 2 * np.pi)
    dx, dy = np.cos(ang) * 7 * t + 1.5 * t * t, np.sin(ang) * 5 * t
    for _ in range(4):  # vortices
        cy, cx, r, s = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(60, 140), rng.uniform(-9, 9)
        g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)) * s * t / r
        dx, dy = dx - (yy - cy) * g, dy + (xx - cx) * g
    out = map_coordinates(img, [yy - dy, xx - dx], order=1, mode="reflect")
    blob = gaussian_filter(rng.normal(size=(h, w)), 25)
    out += blob / blob.std() * 4.0 * np.sin(t * 1.3) * (out < 270)
    return np.clip(out, 182, 328).astype(np.float32)


def main(src, out):
    out = Path(out)
    crops = [(900, 800), (1100, 1300), (500, 1200), (1500, 1100), (1000, 500), (1700, 1500)]
    splits = ["train"] * 4 + ["val", "test"]
    start = datetime(2000, 1, 1, tzinfo=timezone.utc)
    for k, ((r, c), split) in enumerate(zip(crops, splits)):
        img = read_goes(src, window=(r, r + 512, c, c + 640)).bt
        assert not np.isnan(img).any()
        times = [start + timedelta(days=k, minutes=5 * i) for i in range(19)]
        frames = [scene(img, 5 * i, k) for i in range(19)]
        d = out / "cache" / split / f"SYNTHETIC_{k}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "bt.npy", np.stack([pack(f) for f in frames]))
        (d / "meta.json").write_text(json.dumps({"satellite": "SYNTHETIC-TEST", "product": "SYNTHETIC",
                                                 "pixel_km": 4.0, "times": [t.isoformat() for t in times]}))
        if split == "test":
            for t, f in zip(times, frames):
                write_nc(out / "nc" / f"synthetic_{t:%H%M}.nc",
                         [Frame(f, t, "SYNTHETIC-TEST", source="make_test_data.py")], "Synthetic test frame")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
