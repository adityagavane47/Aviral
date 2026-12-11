"""Prepare time-lapses for the web dashboard.

Test against real frames (hides every other frame, regenerates it, scores it):
  python -m aviral.export --window data/cache/test/CMIPC_20260718T0000 --gap 30 --factor 2

INSAT, or any files with no hidden truth to compare with:
  python -m aviral.export --inputs data/insat/*.h5 --factor 2 --title "INSAT-3DS over India"
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import timedelta
from glob import glob
from pathlib import Path

import cv2
import numpy as np

from . import BT_MAX, BT_MIN, normalise
from .dataset import Window
from .goes import ROOT, unpack
from .infer import CKPT, LABELS, densify, extend, get_method
from .io import INTERPOLATED, KIND_NAMES, Frame, read_sequence, write_nc
from .metrics import score

OUT = ROOT / "outputs" / "sequences"


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "sequence"


def save_png(path, bt):
    """8-bit image: 0 = no data, 1..255 = BT_MIN..BT_MAX. The browser applies the colours."""
    v = np.clip(np.round(normalise(np.nan_to_num(bt, nan=BT_MIN)) * 254) + 1, 1, 255)
    v[np.isnan(bt)] = 0
    if not cv2.imwrite(str(path), v.astype(np.uint8)):
        raise OSError(f"Could not write {path}")


def window_frames(folder, hours=None):
    w = Window(Path(folder))
    return [Frame(unpack(np.asarray(w.bt[i])), t, w.meta["satellite"], w.meta["pixel_km"], source=w.name)
            for i, t in enumerate(w.times) if hours is None or t <= w.times[0] + timedelta(hours=hours)]


def pick_every(frames, step):
    """Frames at t0, t0+step, t0+2*step ... stopping at the first missing one."""
    out, t = [], frames[0].time
    while True:
        near = min(frames, key=lambda f: abs(f.time - t))
        if abs((near.time - t).total_seconds()) > 60:
            return out
        out.append(near)
        t += timedelta(minutes=step)


def available_methods(task="interpolate"):
    names = ["rife", "farneback", "linear"] if task == "interpolate" else ["farneback", "persistence"]
    return (["aviral"] if CKPT[task].exists() else []) + names


def build(frames, out_dir, title, factor=2, gap=None, methods=None, weights=None, forecast=0, progress=None):
    """Write PNG frames, result .nc files and manifest.json for one sequence."""
    task = "forecast" if forecast else "interpolate"
    methods = methods or available_methods(task)
    truth = None
    if forecast:
        truth = pick_every(frames, gap) if gap else None
        if truth:
            if len(truth) < forecast + 2:
                raise ValueError(f"Need {forecast + 2} frames {gap} min apart; found {len(truth)}")
            truth = truth[: forecast + 2]
            inputs = truth[:2]
        else:
            inputs = frames
    elif gap:
        truth = pick_every(frames, gap / factor)
        truth = truth[: (len(truth) - 1) // factor * factor + 1]
        inputs = truth[::factor]
    else:
        inputs = frames
    if len(inputs) < 2:
        raise ValueError("Need at least two input frames")

    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tracks, times, kinds = {}, None, None

    for m, name in enumerate(methods):
        method = get_method(name, task, weights if name == "aviral" else None)

        def step(p, m=m):
            if progress:
                progress((m + p) / len(methods))
        seq = extend(inputs, method, forecast) if forecast else densify(inputs, method, factor, progress=step)
        times, kinds = [f.time for f in seq], [f.kind for f in seq]
        files, scores = [], []
        for i, f in enumerate(seq):
            fn = f"{'observed' if f.kind == 0 else name}_{i:03d}.png"
            if not (tmp / fn).exists():
                save_png(tmp / fn, f.bt)
            files.append(fn)
            if truth and f.kind:
                s = score(f.bt, truth[i].bt, f.pixel_km)
                scores.append({k: None if np.isnan(v) else round(v, 4) for k, v in s.items()})
            else:
                scores.append(None)
        write_nc(tmp / f"{name}.nc", seq, title, LABELS[name])
        tracks[name] = {"label": LABELS[name], "files": files, "scores": scores, "nc": f"{name}.nc"}

    if truth:
        if len(truth) != len(times):
            raise ValueError("The sequence has gaps; choose a period without missing scans")
        files = []
        for i, f in enumerate(truth):
            fn = f"{'observed' if kinds[i] == 0 else 'truth'}_{i:03d}.png"
            if not (tmp / fn).exists():
                save_png(tmp / fn, f.bt)
            files.append(fn)
        tracks["truth"] = {"label": "Real satellite frames", "files": files, "scores": None}
    # What you see without any interpolation: the last real frame stays until the next one
    last, files = 0, []
    for i, k in enumerate(kinds):
        last = i if k == 0 else last
        files.append(f"observed_{last:03d}.png")
    tracks["inputs"] = {"label": "Input frames only", "files": files, "scores": None}

    h, w = inputs[0].bt.shape
    manifest = {"title": title, "task": task, "satellite": inputs[0].satellite, "pixel_km": inputs[0].pixel_km,
                "synthetic": "SYNTHETIC" in inputs[0].satellite, "height": h, "width": w,
                "bt_min": BT_MIN, "bt_max": BT_MAX, "times": [t.isoformat() for t in times],
                "kinds": [KIND_NAMES[k] for k in kinds],
                "input_step_min": (inputs[1].time - inputs[0].time).total_seconds() / 60,
                "output_step_min": (times[1] - times[0]).total_seconds() / 60, "tracks": tracks}
    (tmp / "manifest.json").write_text(json.dumps(manifest))
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--window", type=Path, help="a cached window folder")
    src.add_argument("--inputs", nargs="+", help=".nc or .h5 files")
    ap.add_argument("--gap", type=float, help="minutes between inputs; frames in between are hidden and scored")
    ap.add_argument("--factor", type=int, default=2, choices=[2, 4, 8])
    ap.add_argument("--forecast", type=int, default=0, metavar="STEPS")
    ap.add_argument("--hours", type=float, default=4)
    ap.add_argument("--title")
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    frames = (window_frames(a.window, a.hours) if a.window else
              read_sequence(sorted({p for pat in a.inputs for p in (glob(pat) or [pat])})))
    title = a.title or f"{frames[0].satellite}, {frames[0].time:%d %b %Y %H:%M} UTC"
    m = build(frames, a.out / slug(title), title, a.factor, a.gap, a.methods, a.weights, a.forecast)
    print(f"{title}: {len(m['times'])} frames, {m['kinds'].count(KIND_NAMES[INTERPOLATED])} interpolated. "
          f"Saved {a.out / slug(title)}")


if __name__ == "__main__":
    main()
