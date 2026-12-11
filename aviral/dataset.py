"""Training samples: two input frames and the REAL frame the model has to reproduce."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import normalise
from .goes import unpack


class Window:
    """One continuous period of imagery, memory-mapped from disk."""

    def __init__(self, folder: Path):
        meta = json.loads((folder / "meta.json").read_text())
        self.name, self.meta = folder.name, meta
        self.bt = np.load(folder / "bt.npy", mmap_mode="r")
        self.times = [datetime.fromisoformat(t) for t in meta["times"]]
        self.minutes = np.array([(t - self.times[0]).total_seconds() / 60 for t in self.times])

    def find(self, minute, tol=0.75):
        """Index of the frame at this minute, or None if that scan is missing."""
        i = int(np.argmin(np.abs(self.minutes - minute)))
        return i if abs(self.minutes[i] - minute) <= tol else None

    def triplets(self, gap, task="interpolate"):
        """(input A, input B, target) index triplets.

        interpolate: A = t, B = t + gap, target = t + gap/2
        forecast:    A = t, B = t + gap, target = t + 2*gap
        """
        step = gap / 2 if task == "interpolate" else 2 * gap
        out = []
        for i, m in enumerate(self.minutes):
            b, c = self.find(m + gap), self.find(m + step)
            if b is not None and c is not None and len({i, b, c}) == 3:
                out.append((i, b, c))
        return out


def load_windows(root, split):
    folders = sorted(p.parent for p in (Path(root) / split).glob("*/meta.json"))
    if not folders:
        raise FileNotFoundError(f"No cached data in {Path(root) / split}. Run: python -m aviral.goes cache")
    return [Window(f) for f in folders]


class Triplets(Dataset):
    """Random crops for training, or fixed centre crops for validation."""

    def __init__(self, windows, gaps: dict, task="interpolate", crop=256, train=True, length=None, seed=0):
        self.windows, self.task, self.crop, self.train = windows, task, crop, train
        self.items, weights = [], []
        for gap, weight in gaps.items():
            found = [(w, t) for w, win in enumerate(windows) for t in win.triplets(gap, task)]
            self.items += found
            weights += [weight / max(len(found), 1)] * len(found)
        if not self.items:
            raise ValueError("No usable triplets: check the gaps against the data's time step")
        self.p = np.array(weights) / np.sum(weights)
        if train:
            self.length = length or len(self.items)
        else:  # evenly spaced, the same every time
            keep = np.linspace(0, len(self.items) - 1, min(length or 64, len(self.items))).astype(int)
            self.items = [self.items[k] for k in keep]
            self.length = len(self.items)
        self.seed = seed

    def __len__(self):
        return self.length

    def _cut(self, win, idx, r, c):
        return np.stack([unpack(np.asarray(win.bt[i, r:r + self.crop, c:c + self.crop])) for i in idx])

    def __getitem__(self, k):
        if not self.train:
            w, idx = self.items[k]
            _, h, wd = self.windows[w].bt.shape
            x = self._cut(self.windows[w], idx, (h - self.crop) // 2, (wd - self.crop) // 2)
            return torch.from_numpy(normalise(np.nan_to_num(x, nan=250.0)))[:, None]

        rng = np.random.default_rng((self.seed, torch.initial_seed() % 2**32, k))
        x = None
        for attempt in range(12):
            w, idx = self.items[rng.choice(len(self.items), p=self.p)]
            win = self.windows[w]
            _, h, wd = win.bt.shape
            got = self._cut(win, idx, rng.integers(0, h - self.crop + 1), rng.integers(0, wd - self.crop + 1))
            if np.isnan(got).any():
                continue
            x = got
            # Clear sky hardly moves. Prefer crops where the scene really changes.
            change = np.abs(x[0] - x[1]).mean()
            if change > 2.0 or rng.random() < 0.15:
                break
        if x is None:
            raise RuntimeError("Could not find a crop without missing data")
        if rng.random() < 0.5:
            x = x[:, :, ::-1]
        if rng.random() < 0.5:
            x = x[:, ::-1]
        if rng.random() < 0.5:
            x = x.transpose(0, 2, 1)
        if self.task == "interpolate" and rng.random() < 0.5:
            x = x[[1, 0, 2]]  # playing time backwards is still a valid interpolation example
        return torch.from_numpy(normalise(x.copy()))[:, None]
