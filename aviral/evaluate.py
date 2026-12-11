"""Score every method against real hidden frames on test dates, and write the report.

  python -m aviral.evaluate                      # all test windows -> outputs/report/
  python -m aviral.evaluate --per-window 3       # quick check

Writes report.html (one self-contained file; print to PDF from the browser), metrics.csv,
summary.json and the plots as PNG.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import BT_MAX, BT_MIN
from .dataset import load_windows
from .export import available_methods
from .goes import CACHE, ROOT, unpack
from .infer import LABELS, get_method
from .metrics import INFO, scene_change, score

# key: (label, minutes between inputs, how many times finer the output is)
EXPERIMENTS = {"30to15": ("30 min to 15 min", 30, 2), "20to10": ("20 min to 10 min", 20, 2),
               "20to5": ("20 min to 5 min (two passes)", 20, 4)}
COLOURS = {"aviral": "#257de0", "rife": "#f47230", "farneback": "#00b894", "linear": "#f2a600"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 130})


def cases(window, gap, factor, limit):
    """[(a, b, {fraction: truth index})] evenly spread over the window."""
    out = []
    for i, m in enumerate(window.minutes):
        b = window.find(m + gap)
        truth = {k / factor: window.find(m + gap * k / factor) for k in ((1,) if factor == 2 else (1, 3))}
        if b is not None and None not in truth.values() and len({i, b, *truth.values()}) == 2 + len(truth):
            out.append((i, b, truth))
    return [out[k] for k in np.unique(np.linspace(0, len(out) - 1, min(limit, len(out))).astype(int))] if out else []


def run(windows, methods, per_window):
    rows, example = [], None
    for key, (label, gap, factor) in EXPERIMENTS.items():
        for w in windows:
            todo = cases(w, gap, factor, per_window)
            for i, b, truth in todo:
                fa, fb = unpack(np.asarray(w.bt[i])), unpack(np.asarray(w.bt[b]))
                change, made = scene_change(fa, fb), {}
                for name, fn in methods.items():
                    mid = fn(fa, fb)
                    made[name] = {0.5: mid} if factor == 2 else {0.25: fn(fa, mid), 0.75: fn(mid, fb)}
                    for frac, t in truth.items():
                        s = score(made[name][frac], unpack(np.asarray(w.bt[t])), w.meta["pixel_km"])
                        rows.append({"experiment": key, "window": w.name, "time": w.times[t].isoformat(),
                                     "method": name, "scene_change_k": change, **s})
                if key == next(iter(EXPERIMENTS)) and (example is None or change > example["change"]):
                    example = {"change": change, "a": fa, "b": fb, "time": w.times[truth[0.5]], "window": w.name,
                               "truth": unpack(np.asarray(w.bt[truth[0.5]])), "made": {k: v[0.5] for k, v in made.items()}}
            if todo:
                print(f"{label}: {w.name}, {len(todo)} cases", flush=True)
    return rows, example


def summarise(rows, methods):
    out = {}
    for key, (label, *_) in EXPERIMENTS.items():
        sub = [r for r in rows if r["experiment"] == key]
        if not sub:
            continue
        table = {}
        for m in methods:
            mine = [r for r in sub if r["method"] == m]
            table[m] = {k: (float(np.nanmean(v)) if np.isfinite(v := np.array([r[k] for r in mine])).any() else None)
                        for k in INFO}
        res = {"label": label, "frames": len(sub) // len(methods), "windows": len({r["window"] for r in sub}),
               "methods": table}
        if "aviral" in methods:
            by = {(r["method"], r["window"], r["time"]): r["rmse"] for r in sub}
            res["wins"] = {m: float(np.mean([v < by[(m, *k[1:])] for k, v in by.items() if k[0] == "aviral"]))
                           for m in methods if m != "aviral"}
        out[key] = res
    return out


# ------------------------------------------------------------------ plots

def plot_bars(table, path):
    show = ["rmse", "mse", "psnr", "ssim", "fsim", "motion_err", "csi_cold", "sharpness"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
    names = list(table)
    for n, (ax, k) in enumerate(zip(axes.flat, show)):
        vals = [np.nan if table[m][k] is None else table[m][k] for m in names]
        ax.barh(range(len(names)), vals, color=[COLOURS[m] for m in names], height=0.62)
        for y, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(v, y, f" {v:.3f}" if abs(v) < 10 else f" {v:.1f}", va="center", fontsize=8.5)
        label, unit, up = INFO[k]
        hint = {True: "higher is better", False: "lower is better", None: "1 = as sharp as real"}[up]
        ax.set_title(f"{label}{f' ({unit})' if unit else ''}\n", fontsize=9.5)
        ax.text(0, 1.03, hint, transform=ax.transAxes, fontsize=8, color=MUTED)
        ax.set_yticks(range(len(names)), [LABELS[m] for m in names] if n % 4 == 0 else [])
        ax.tick_params(length=0)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(0, (np.nanmax(vals) if np.isfinite(vals).any() else 1) * 1.28)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_activity(rows, methods, path):
    sub = [r for r in rows if r["experiment"] == next(iter(EXPERIMENTS))]
    x = np.array([r["scene_change_k"] for r in sub if r["method"] == methods[0]])
    if len(x) < 8:
        return False
    edges = np.quantile(x, [0, 0.25, 0.5, 0.75, 1])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for m in methods:
        e = np.array([r["rmse"] for r in sub if r["method"] == m])
        which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 3)
        ys = [e[which == q].mean() if (which == q).any() else np.nan for q in range(4)]
        ax.plot(range(4), ys, color=COLOURS[m], lw=2, marker="o", ms=6, label=LABELS[m])
    ax.set_xticks(range(4), [f"{lo:.1f} to {hi:.1f} K" for lo, hi in zip(edges, edges[1:])])
    ax.set_xlabel("Change between the two input frames (calm scenes left, active scenes right)")
    ax.set_ylabel("RMSE (K)")
    ax.set_ylim(0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_example(ex, path, size=320):
    """Crop around the area that changed most, so differences are visible."""
    import cv2
    change = np.nan_to_num(np.abs(ex["a"] - ex["b"]))
    h, w = change.shape
    size = min(size, h, w)
    local = cv2.blur(change, (size, size))
    r, c = np.unravel_index(np.argmax(local), local.shape)
    r, c = np.clip(r - size // 2, 0, h - size), np.clip(c - size // 2, 0, w - size)
    box = np.s_[r:r + size, c:c + size]
    made = ex["made"]
    fig, axes = plt.subplots(2, len(made) + 1, figsize=(2.6 * (len(made) + 1), 5.7), layout="constrained")
    kw = dict(cmap="gray_r", vmin=BT_MIN + 10, vmax=310)
    axes[0, 0].imshow(ex["truth"][box], **kw)
    axes[0, 0].set_title("Real frame", fontsize=9.5)
    axes[1, 0].imshow((ex["b"] - ex["a"])[box], cmap="RdBu_r", vmin=-20, vmax=20)
    axes[1, 0].set_title("Second input minus first", fontsize=9.5)
    for j, (m, img) in enumerate(made.items(), 1):
        axes[0, j].imshow(img[box], **kw)
        axes[0, j].set_title(LABELS[m], fontsize=9.5)
        im = axes[1, j].imshow((img - ex["truth"])[box], cmap="RdBu_r", vmin=-20, vmax=20)
        axes[1, j].set_title("Error", fontsize=9.5)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[1], shrink=0.8, label="K")
    fig.savefig(path)
    plt.close(fig)


def plot_training(log, path):
    with open(log) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if len(rows) < 3:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot([r["step"] for r in rows], [r["val_rmse_k"] for r in rows], color=COLOURS["aviral"], lw=2)
    ax.axhline(rows[0]["val_rmse_k"], color=COLOURS["rife"], lw=1.5, ls="--")
    ax.text(rows[-1]["step"], rows[0]["val_rmse_k"], "RIFE before fine-tuning", ha="right", va="bottom", fontsize=9)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation RMSE (K)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return rows


# ------------------------------------------------------------------ report

def verdict(res):
    t = res["methods"]
    if "aviral" not in t:
        return "No fine-tuned weights were found, so this report covers the comparison methods only."
    others = {m: v["rmse"] for m, v in t.items() if m != "aviral"}
    best = min(others, key=others.get)
    pct = 100 * (1 - t["aviral"]["rmse"] / others[best])
    how = f"{abs(pct):.1f}% {'lower' if pct > 0 else 'higher'}"
    return (f"On {res['frames']} hidden real frames from {res['windows']} test period{'s' if res['windows'] != 1 else ''}, Aviral's RMSE is "
            f"{t['aviral']['rmse']:.2f} K, {how} than the best comparison method ({LABELS[best]}, "
            f"{others[best]:.2f} K). It had the lower error on {100 * res['wins'][best]:.0f}% of those frames.")


def write_report(out, summary, has, synthetic, example):
    def img(name, alt):
        data = base64.b64encode((out / name).read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'

    def table(res):
        head = "".join(f"<th>{INFO[k][0]}{f' ({INFO[k][1]})' if INFO[k][1] else ''}</th>" for k in INFO)
        body = ""
        for m, vals in res["methods"].items():
            cells = ""
            for k in INFO:
                col = [v[k] for v in res["methods"].values() if v[k] is not None]
                up, v = INFO[k][2], vals[k]
                top = v is not None and up is not None and v == (max(col) if up else min(col))
                cells += f"<td{' class=best' if top else ''}>{'n/a' if v is None else f'{v:.3f}'}</td>"
            body += f"<tr><th>{LABELS[m]}</th>{cells}</tr>"
        return (f"<h3>{res['label']}</h3><p>{res['frames']} hidden frames, {res['windows']} test periods. "
                f"Best value in bold.</p><div class=wide><table><tr><th>Method</th>{head}</tr>{body}</table></div>")

    main = next(iter(summary.values()))
    banner = ("<p class=warn>SYNTHETIC TEST DATA. These numbers only show that the code runs. "
              "Do not present them as results.</p>") if synthetic else ""
    page = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Aviral: interpolation report</title>
<meta name="viewport" content="width=device-width">
<style>body{{font:16px/1.6 system-ui,sans-serif;color:{INK};max-width:980px;margin:40px auto;padding:0 20px}}
h1{{font-size:30px;line-height:1.2}}h2{{margin-top:44px}}img{{max-width:100%}}.wide{{overflow-x:auto}}
table{{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}}
td,th{{padding:7px 10px;border-bottom:1px solid {GRID};text-align:right}}th:first-child{{text-align:left}}
.best{{font-weight:700}}.warn{{background:#dc3c3d;color:#fff;padding:12px 16px;font-weight:700}}</style>
<h1>Aviral: how close are the generated frames to real ones?</h1>{banner}
<p>{verdict(main)}</p>
<h2>Method</h2>
<p>Two real frames are given to each method and the real frames between them are hidden. Each generated frame is then
compared with the hidden one. Test dates were not used for training or for choosing the model. All comparisons are in
Kelvin on a fixed scale of {BT_MIN:.0f} to {BT_MAX:.0f} K, at 4 km per pixel to match INSAT.</p>
<h2>Results</h2>{img('metrics.png', 'Bar charts of all metrics for each method, ' + main['label'])}
<p>Chart: {main['label']}.</p>{''.join(table(r) for r in summary.values())}
<h2>Calm and active scenes</h2>{img('activity.png', 'RMSE by scene activity') if has['activity'] else '<p>Too few frames to split by activity.</p>'}
<h2>Example</h2><p>The most active test case: {example['time']:%d %b %Y %H:%M} UTC ({example['window']}). Top: frames. Bottom: errors.</p>
{img('example.png', 'Real frame, generated frames and their errors')}
{'<h2>Training</h2>' + img('training.png', 'Validation RMSE during training') if has['training'] else ''}
<h2>What the metrics mean</h2><ul>
<li><b>RMSE, MSE, PSNR:</b> size of the temperature error. PSNR uses the {BT_MAX - BT_MIN:.0f} K scale as its peak.</li>
<li><b>SSIM, FSIM:</b> similarity of structure and features. 1 is identical.</li>
<li><b>Cloud position error:</b> patches of real cloud are located in the generated frame by template matching. Patches
that cannot be matched count as 8 pixels.</li>
<li><b>Cold-cloud overlap:</b> intersection over union of cloud colder than 235 K.</li>
<li><b>Sharpness:</b> fine detail relative to the real frame. Below 1 means blurred.</li></ul>
<h2>Limits</h2><ul>
<li>Scores come from GOES-19 over the Americas. INSAT-3DS has no real frame at the generated times, so these numbers
do not directly measure accuracy over India.</li>
<li>Frames within one test period are related, so the number of periods matters more than the number of frames.</li>
<li>A storm that forms and disappears between two inputs cannot be recovered.</li></ul></html>"""
    (out / "report.html").write_text(page, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=CACHE)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--log", type=Path, default=ROOT / "runs" / "interpolate" / "log.csv")
    ap.add_argument("--per-window", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "report")
    a = ap.parse_args()
    names = available_methods()
    if a.weights and "aviral" not in names:
        names = ["aviral"] + names
    methods = {n: get_method(n, ckpt=a.weights if n == "aviral" else None) for n in names}
    windows = load_windows(a.data, "test")
    rows, example = run(windows, methods, a.per_window)
    if not rows or example is None:
        raise SystemExit("No test cases found: the test windows need frames 15 min apart")
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    summary = summarise(rows, names)
    synthetic = any("SYNTHETIC" in w.meta["satellite"] for w in windows)
    plot_bars(next(iter(summary.values()))["methods"], a.out / "metrics.png")
    has = {"activity": plot_activity(rows, names, a.out / "activity.png"),
           "training": bool("aviral" in names and a.log.exists() and plot_training(a.log, a.out / "training.png"))}
    plot_example(example, a.out / "example.png")
    (a.out / "summary.json").write_text(json.dumps(
        {"synthetic": synthetic, "verdict": verdict(next(iter(summary.values()))), "labels": LABELS,
         "metrics": {k: {"label": v[0], "unit": v[1], "higher_is_better": v[2]} for k, v in INFO.items()},
         "experiments": summary}, indent=1))
    write_report(a.out, summary, has, synthetic, example)
    print(verdict(next(iter(summary.values()))))
    print(f"Report: {a.out / 'report.html'}")


if __name__ == "__main__":
    main()
