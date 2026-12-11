"""Fine-tune AviralNet on real satellite triplets.

  python -m aviral.train --max-minutes 150                        # stage 1: interpolation
  python -m aviral.train --task forecast --max-minutes 90         # stage 2: forecasting

Training stops at --steps or --max-minutes, whichever comes first, and the learning rate
is scheduled against that same limit. Use --resume to continue after a disconnect.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time as clock
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import BT_SPAN, normalise
from .dataset import Triplets, load_windows
from .goes import CACHE, ROOT
from .model import AviralNet, load_checkpoint, pick_device, save_checkpoint

# minutes between the two inputs: sampling weight. INSAT needs 30, so it gets the most.
GAPS = {"interpolate": {10: 0.5, 20: 1.0, 30: 2.0, 40: 0.5}, "forecast": {10: 1.0, 15: 1.0, 30: 0.5}}


def charbonnier(d):
    return torch.sqrt(d * d + 1e-6)


def grad_xy(x):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def loss_fn(out, merged, flow, gt):
    # Cold cloud tops are rare but matter most, so errors there count up to 3x
    weight = 1 + 2 * torch.sigmoid((normalise(240.0) - gt) * BT_SPAN / 5.0)
    main = (weight * charbonnier(out - gt)).mean()
    warped = sum(0.6 ** (2 - i) * charbonnier(m - gt).mean() for i, m in enumerate(merged))
    edges = sum(charbonnier(a - b).mean() for a, b in zip(grad_xy(out), grad_xy(gt)))  # against blur
    smooth = sum(g.abs().mean() for g in grad_xy(flow))
    return main + 0.4 * warped + 0.5 * edges + 1e-4 * smooth


@torch.no_grad()
def validate(model, loader, device, task):
    """RMSE in Kelvin for the model and for the simplest baseline on the same frames."""
    model.eval()
    se, base, n = 0.0, 0.0, 0
    for x in loader:
        x = x.to(device)
        a, b, gt = x[:, 0], x[:, 1], x[:, 2]
        se += ((model(a, b) - gt) ** 2).mean((1, 2, 3)).sum().item()
        naive = (a + b) / 2 if task == "interpolate" else b
        base += ((naive - gt) ** 2).mean((1, 2, 3)).sum().item()
        n += len(x)
    return BT_SPAN * (se / n) ** 0.5, BT_SPAN * (base / n) ** 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="interpolate", choices=["interpolate", "forecast"])
    ap.add_argument("--data", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-refine", action="store_true", help="ablation: flow network only")
    ap.add_argument("--from-scratch", action="store_true", help="ablation: ignore pre-trained RIFE weights")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out = a.out or ROOT / "runs" / a.task
    if a.crop % 32:
        ap.error("--crop must be a multiple of 32")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = pick_device()
    amp = device.type == "cuda"
    a.out.mkdir(parents=True, exist_ok=True)

    train = Triplets(load_windows(a.data, "train"), GAPS[a.task], a.task, a.crop, length=a.steps * a.batch, seed=a.seed)
    val = Triplets(load_windows(a.data, "val"), {30 if a.task == "interpolate" else 15: 1.0},
                   a.task, crop=512, train=False, length=48)
    print(f"{device} | {len(train.items)} training triplets | {len(val)} validation triplets", flush=True)
    loader = DataLoader(train, a.batch, num_workers=a.workers, pin_memory=amp, drop_last=True,
                        persistent_workers=a.workers > 0)
    val_loader = DataLoader(val, 4)

    model = AviralNet(a.task, refine=not a.no_refine)
    if not a.from_scratch:
        model.load_base()
    model.to(device)
    ema = deepcopy(model).requires_grad_(False)
    # The pre-trained flow network moves slowly; the new refinement head learns faster
    groups = [{"params": model.flownet.parameters(), "peak": a.lr * (1.0 if a.from_scratch else 0.5)}]
    if model.refine is not None:
        groups.append({"params": model.refine.parameters(), "peak": a.lr * 2})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=amp)

    step, spent, best, last = 0, 0.0, float("inf"), a.out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck["raw"])
        ema.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, spent, best = ck["step"], ck["spent"], ck["best"]
        train.seed = a.seed + step  # new samples, not a repeat of the first ones
        print(f"resumed at step {step}", flush=True)
    log = a.out / "log.csv"
    if step == 0:
        log.write_text("step,minutes,train_loss,val_rmse_k,baseline_rmse_k\n")
        (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))

    began, running = clock.time(), []

    def checkpoint(name):
        save_checkpoint(a.out / name, ema, raw=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        step=step, spent=spent + (clock.time() - began) / 60, best=best)

    def check():
        nonlocal best
        rmse, base = validate(ema, val_loader, device, a.task)
        minutes = spent + (clock.time() - began) / 60
        loss = float(np.mean(running)) if running else float("nan")
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([step, f"{minutes:.1f}", f"{loss:.5f}", f"{rmse:.4f}", f"{base:.4f}"])
        mark = ""
        if rmse < best:
            best, mark = rmse, "  <- best"
            save_checkpoint(a.out / "best.pt", ema, step=step, val_rmse_k=rmse)
        print(f"step {step:6d} | {minutes:6.1f} min | loss {loss:.4f} | val RMSE {rmse:.3f} K "
              f"(baseline {base:.3f} K){mark}", flush=True)
        checkpoint("last.pt")
        running.clear()

    if step == 0:
        check()  # step 0 = pre-trained RIFE, before it has seen any satellite image
    model.train()
    for x in loader:
        done = max(step / a.steps, (spent + (clock.time() - began) / 60) / a.max_minutes)
        if done >= 1:
            break
        ramp = min(1.0, (step + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
        for g in opt.param_groups:
            g["lr"] = g["peak"] * ramp
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            out, merged, flow, _ = model(x[:, 0], x[:, 1], full=True)
        loss = loss_fn(out.float(), [m.float() for m in merged], flow.float(), x[:, 2])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        keep = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
                e.lerp_(p, 1 - keep)
        running.append(loss.item())
        if step % a.val_every == 0:
            check()
            model.train()
    if running:
        check()
    load_checkpoint(a.out / "best.pt")  # fail here, not during the demo
    print(f"Best validation RMSE: {best:.3f} K. Weights: {a.out / 'best.pt'}")


if __name__ == "__main__":
    main()
