"""AviralNet: RIFE's flow network, adapted to single-channel IR, plus a refinement head.

  img0, img1 --> FlowNet (3 coarse-to-fine blocks) --> flow to each input + blend mask
             --> warp both inputs to the target time and blend
             --> RefineNet adds a small correction in Kelvin

Warping can only move cloud that already exists. The refinement head is what lets the model
represent cloud growing, cooling or dissolving. It starts at exactly zero, so an untrained
AviralNet gives the same output as pre-trained RIFE, and training can only move it from there.

FlowNet follows the RIFE HDv3 layout (Huang et al., ECCV 2022, MIT licence) so that the
public weights load directly: https://github.com/hzwer/ECCV2022-RIFE
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "rife_hdv3_base.pkl"


def warp(img, flow):
    """Backward warp: output(x) = img(x + flow(x)). Flow is in pixels, (dx, dy)."""
    b, _, h, w = img.shape
    ys = torch.linspace(-1, 1, h, device=img.device, dtype=torch.float32)
    xs = torch.linspace(-1, 1, w, device=img.device, dtype=torch.float32)
    gx = xs.view(1, 1, w) + flow[:, 0].float() * (2.0 / (w - 1))
    gy = ys.view(1, h, 1) + flow[:, 1].float() * (2.0 / (h - 1))
    return F.grid_sample(img.float(), torch.stack((gx, gy), -1), mode="bilinear",
                         padding_mode="border", align_corners=True)


def _conv(i, o, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, p), nn.PReLU(o))


class FlowBlock(nn.Module):
    def __init__(self, inp, c=90):
        super().__init__()
        self.conv0 = nn.Sequential(_conv(inp, c // 2, s=2), _conv(c // 2, c, s=2))
        for i in range(4):
            setattr(self, f"convblock{i}", nn.Sequential(_conv(c, c), _conv(c, c)))
        self.conv1 = nn.Sequential(nn.ConvTranspose2d(c, c // 2, 4, 2, 1), nn.PReLU(c // 2),
                                   nn.ConvTranspose2d(c // 2, 4, 4, 2, 1))
        self.conv2 = nn.Sequential(nn.ConvTranspose2d(c, c // 2, 4, 2, 1), nn.PReLU(c // 2),
                                   nn.ConvTranspose2d(c // 2, 1, 4, 2, 1))

    def forward(self, x, flow, scale):
        def resize(t, s):
            return F.interpolate(t, scale_factor=s, mode="bilinear", align_corners=False,
                                 recompute_scale_factor=False) if s != 1 else t
        feat = self.conv0(torch.cat((resize(x, 1 / scale), resize(flow, 1 / scale) / scale), 1))
        for i in range(4):
            feat = getattr(self, f"convblock{i}")(feat) + feat
        return resize(self.conv1(feat), scale) * scale, resize(self.conv2(feat), scale)


class FlowNet(nn.Module):
    def __init__(self, symmetric=True):
        super().__init__()
        self.block0, self.block1, self.block2 = FlowBlock(11), FlowBlock(11), FlowBlock(11)
        # Interpolation is symmetric in time, so RIFE averages both input orders.
        # A forecast is not: the network must know which frame is newer.
        self.symmetric = symmetric

    def forward(self, i0, i1):
        b, _, h, w = i0.shape
        flow, mask = i0.new_zeros(b, 4, h, w), i0.new_zeros(b, 1, h, w)
        w0, w1, merged = i0, i1, []
        for block, scale in ((self.block0, 4), (self.block1, 2), (self.block2, 1)):
            a, c = w0.expand(-1, 3, -1, -1), w1.expand(-1, 3, -1, -1)  # RIFE expects 3 channels
            df, dm = block(torch.cat((a, c, mask), 1), flow, scale)
            if self.symmetric:
                rf, rm = block(torch.cat((c, a, -mask), 1), torch.cat((flow[:, 2:], flow[:, :2]), 1), scale)
                df = (df + torch.cat((rf[:, 2:], rf[:, :2]), 1)) / 2
                dm = (dm - rm) / 2
            flow, mask = flow + df, mask + dm
            w0, w1 = warp(i0, flow[:, :2]), warp(i1, flow[:, 2:])
            m = torch.sigmoid(mask)
            merged.append(w0 * m + w1 * (1 - m))
        return flow, m, w0, w1, merged


class RefineNet(nn.Module):
    """Small U-Net that predicts a residual. Last layer starts at zero."""

    def __init__(self, inp=10, c=32):
        super().__init__()
        self.e0 = nn.Sequential(_conv(inp, c), _conv(c, c))
        self.e1 = nn.Sequential(_conv(c, 2 * c, s=2), _conv(2 * c, 2 * c))
        self.e2 = nn.Sequential(_conv(2 * c, 4 * c, s=2), _conv(4 * c, 4 * c), _conv(4 * c, 4 * c))
        self.d1 = _conv(6 * c, 2 * c)
        self.d0 = _conv(3 * c, c)
        self.out = nn.Conv2d(c, 1, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        def up(t):
            return F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        a = self.e0(x)
        b = self.e1(a)
        c = self.e2(b)
        b = self.d1(torch.cat((up(c), b), 1))
        return self.out(self.d0(torch.cat((up(b), a), 1)))


class AviralNet(nn.Module):
    def __init__(self, task="interpolate", refine=True):
        super().__init__()
        if task not in ("interpolate", "forecast"):
            raise ValueError(task)
        self.task = task
        self.flownet = FlowNet(symmetric=task == "interpolate")
        self.refine = RefineNet() if refine else None

    def forward(self, x0, x1, full=False):
        """x0, x1: (B, 1, H, W), normalised, H and W multiples of 32."""
        flow, mask, w0, w1, merged = self.flownet(x0, x1)
        out = merged[-1]
        if self.refine is not None:
            # flow/20 keeps its scale comparable to the images
            out = out + self.refine(torch.cat((x0, x1, w0, w1, mask, flow / 20.0, out), 1))
        return (out, merged, flow, mask) if full else out

    def load_base(self, path=BASE_WEIGHTS):
        """Load public pre-trained RIFE HDv3 weights into the flow network."""
        raw = torch.load(path, map_location="cpu", weights_only=True)
        state = {k.replace("module.", ""): v for k, v in raw.items() if "block_tea" not in k}
        self.flownet.load_state_dict(state, strict=True)
        return self


def save_checkpoint(path, model, **extra):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "task": model.task,
                "refine": model.refine is not None, **extra}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = AviralNet(ck["task"], ck["refine"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def pick_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))
