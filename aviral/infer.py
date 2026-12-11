"""Turn a sequence of satellite files into one with shorter time steps. .nc/.h5 in, .nc out.

  python -m aviral.infer data/demo/*.nc --factor 2 --out outputs/result.nc        # 30 -> 15 min
  python -m aviral.infer data/insat/*.h5 --factor 4 --out outputs/insat_7p5.nc    # 30 -> 7.5 min
  python -m aviral.infer data/demo/*.nc --forecast 4 --out outputs/forecast.nc    # next 4 steps
"""

from __future__ import annotations

import argparse
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import torch

from . import denormalise, normalise
from .goes import ROOT
from .io import FORECAST, INTERPOLATED, Frame, read_sequence, write_nc
from .model import AviralNet, load_checkpoint, pick_device

CKPT = {"interpolate": ROOT / "weights" / "aviral_interpolate.pt",
        "forecast": ROOT / "weights" / "aviral_forecast.pt"}

LABELS = {"linear": "Plain average", "farneback": "Classical optical flow",
          "rife": "RIFE, not fine-tuned", "aviral": "Aviral, fine-tuned",
          "persistence": "No change (persistence)"}


def _fill(bt):
    """Replace missing pixels with the frame mean so they cannot distort the flow."""
    bad = np.isnan(bt)
    return (np.where(bad, np.nanmean(bt) if not bad.all() else 250.0, bt), bad) if bad.any() else (bt, bad)


# ------------------------------------------------------------------ classical methods

def _flow(a, b):
    """Farneback flow f with a(x) = b(x + f)."""
    u8 = [np.clip(normalise(v) * 255, 0, 255).astype(np.uint8) for v in (a, b)]
    return cv2.calcOpticalFlowFarneback(*u8, None, 0.5, 5, 21, 3, 7, 1.5, cv2.OPTFLOW_FARNEBACK_GAUSSIAN)


def _sample(img, flow):
    h, w = img.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Linear:
    def __call__(self, a, b):
        return (a + b) / 2


class Persistence:
    def __call__(self, a, b):
        return b.copy()


class Farneback:
    def __init__(self, task="interpolate"):
        self.task = task

    def __call__(self, a, b):
        (fa, na), (fb, nb) = _fill(a), _fill(b)
        if self.task == "forecast":            # keep moving the newest frame the same way
            out = _sample(fb, _flow(fb, fa))
        else:                                  # cloud now at x came from x - f/2, so sample backwards
            out = 0.5 * _sample(fa, -0.5 * _flow(fa, fb)) + 0.5 * _sample(fb, -0.5 * _flow(fb, fa))
        out[na | nb] = np.nan
        return out


# ------------------------------------------------------------------ neural methods

class Neural:
    """Runs AviralNet on images of any size, in overlapping tiles if they are large."""

    def __init__(self, model: AviralNet, device=None, tile=1024, overlap=128):
        self.device = pick_device(device)
        self.model, self.tile, self.overlap = model.to(self.device).eval(), tile, overlap

    @torch.inference_mode()
    def _run(self, a, b):
        h, w = a.shape
        ph, pw = -h % 32, -w % 32
        x = [torch.from_numpy(np.pad(normalise(v), ((0, ph), (0, pw)), mode="edge").astype(np.float32))
             [None, None].to(self.device) for v in (a, b)]
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            y = self.model(*x)
        return denormalise(y[0, 0, :h, :w].float().cpu().numpy())

    def _starts(self, n):
        if n <= self.tile:
            return [0]
        step = self.tile - self.overlap
        return list(range(0, n - self.tile, step)) + [n - self.tile]

    def __call__(self, a, b):
        (fa, na), (fb, nb) = _fill(a), _fill(b)
        h, w = a.shape
        total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for r in self._starts(h):
            for c in self._starts(w):
                box = np.s_[r:r + self.tile, c:c + self.tile]
                y = self._run(fa[box], fb[box])
                ry, rx = [np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1).clip(max=self.overlap)
                          for n in y.shape]
                win = (ry[:, None] * rx[None]).astype(np.float32)  # fade tiles into each other
                total[box] += y * win
                weight[box] += win
        out = total / weight
        out[na | nb] = np.nan
        return out


def get_method(name, task="interpolate", ckpt=None, device=None):
    if name == "linear":
        return Linear()
    if name == "persistence":
        return Persistence()
    if name == "farneback":
        return Farneback(task)
    if name == "rife":
        return Neural(AviralNet(refine=False).load_base(), device)
    if name == "aviral":
        path = Path(ckpt or CKPT[task])
        if not path.exists():
            raise FileNotFoundError(f"No trained weights at {path}. Train first (notebooks/train.ipynb), "
                                    f"then copy best.pt there.")
        model, _ = load_checkpoint(path)
        if model.task != task:
            raise ValueError(f"{path} was trained to {model.task}, not {task}")
        return Neural(model, device)
    raise ValueError(f"Unknown method {name!r}")


# ------------------------------------------------------------------ sequences

def densify(frames: list[Frame], method, factor=2, max_gap=65.0, progress=None) -> list[Frame]:
    """Insert generated frames. factor 2 halves the time step, 4 quarters it (by repeating the halving)."""
    if factor not in (2, 4, 8):
        raise ValueError("factor must be 2, 4 or 8")
    passes, out = {2: 1, 4: 2, 8: 3}[factor], frames
    total, done = (len(frames) - 1) * (factor - 1), 0
    for _ in range(passes):
        new = [out[0]]
        for a, b in zip(out, out[1:]):
            if (b.time - a.time).total_seconds() / 60 <= max_gap:  # never invent frames across a data gap
                new.append(a.like(method(a.bt, b.bt), a.time + (b.time - a.time) / 2, INTERPOLATED,
                                  f"{a.source} + {b.source}" if a.kind == b.kind == 0 else "from generated frames"))
            new.append(b)
            done += 1
            if progress:
                progress(min(done / total, 1.0))
        out = new
    return out


def extend(frames: list[Frame], method, steps: int) -> list[Frame]:
    """Forecast `steps` frames ahead, feeding each prediction back in."""
    out, dt = list(frames), frames[-1].time - frames[-2].time
    for _ in range(steps):
        a, b = out[-2], out[-1]
        out.append(b.like(method(a.bt, b.bt), b.time + dt, FORECAST, "forecast"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "result.nc")
    ap.add_argument("--factor", type=int, default=2, choices=[2, 4, 8])
    ap.add_argument("--forecast", type=int, metavar="STEPS", help="predict future frames instead")
    ap.add_argument("--method", default="aviral", choices=["aviral", "rife", "farneback", "linear"])
    ap.add_argument("--weights", type=Path)
    a = ap.parse_args()
    paths = sorted({p for pat in a.inputs for p in (glob(pat) or [pat])})  # Windows does not expand *
    frames = read_sequence(paths)
    if len(frames) < 2:
        ap.error("Need at least two frames")
    task = "forecast" if a.forecast else "interpolate"
    if a.forecast and a.method in ("rife", "linear"):
        ap.error("--forecast works with --method aviral or farneback")
    method = get_method(a.method, task, a.weights)
    out = extend(frames, method, a.forecast) if a.forecast else densify(frames, method, a.factor)
    write_nc(a.out, out, f"{frames[0].satellite} {task}d sequence" if task == "interpolate" else
             f"{frames[0].satellite} forecast", LABELS[a.method])
    print(f"{len(frames)} input frames, {sum(f.kind != 0 for f in out)} generated. Saved {a.out}")


if __name__ == "__main__":
    main()
