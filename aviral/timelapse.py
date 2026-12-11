"""Animated GIF (and MP4 when ffmpeg is installed) of one track of a saved sequence, for the dashboard's download button.

The frames come from the 8-bit PNGs in outputs/sequences/<id>/ and use the same infrared colour scale as the browser.
Each frame has a strip along the bottom with the time in IST, a "Real" / "AI-made" label and a small "Aviral" caption.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Same stops as web/app.js (kelvin, rgb): grey for warm areas, then blue, green, yellow, red, purple, lavender.
IR_STOPS = [(330, (14, 18, 26)), (243, (212, 216, 222)), (242, (58, 108, 236)), (233, (52, 200, 110)),
            (223, (248, 222, 60)), (213, (232, 60, 44)), (200, (150, 40, 176)), (180, (238, 214, 255))]
NODATA = (4, 7, 13)
BANNER = (10, 16, 28)
WHITE, LIGHT, MID, PANEL = (255, 255, 255), (220, 229, 244), (132, 147, 171), (30, 42, 66)
IST = timedelta(hours=5, minutes=30)
MAX_BYTES = 15 * 1024 * 1024
AI_TRACKS = {"aviral", "rife"}                      # learned models; the other methods are plain computer maths


def ir_colour(kelvin: float):
    """Colour of the enhanced infrared scale at `kelvin` (the same as colourAt() in web/app.js)."""
    if kelvin >= IR_STOPS[0][0]:
        return IR_STOPS[0][1]
    for (k1, c1), (k2, c2) in zip(IR_STOPS, IR_STOPS[1:]):
        if kelvin >= k2:
            t = (k1 - kelvin) / (k1 - k2)
            return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))
    return IR_STOPS[-1][1]


def make_palette(bt_min, bt_max):
    """256 colours: 0 = no data, 1..250 = the infrared scale, 251..255 = white and greys for the text strip."""
    cols = [NODATA]
    for j in range(250):
        v = 1 + j * 254 / 249                       # 8-bit PNG value this palette slot stands for
        cols.append(ir_colour(bt_min + (v - 1) / 254 * (bt_max - bt_min)))
    cols += [WHITE, BANNER, LIGHT, MID, PANEL]
    return cols


def colour_lookup(bt_min, bt_max):
    """For every 8-bit PNG value, the RGB colour (a 256 x 3 array)."""
    lut = np.zeros((256, 3), np.uint8)
    lut[0] = NODATA
    for v in range(1, 256):
        lut[v] = ir_colour(bt_min + (v - 1) / 254 * (bt_max - bt_min))
    return lut


def ist_text(utc: datetime, with_date=True):
    t = utc.astimezone(timezone.utc) + IST
    s = f"{t.hour % 12 or 12}:{t.minute:02d} {'am' if t.hour < 12 else 'pm'} IST"
    return f"{s}, {t.day} {t:%b} {t.year}" if with_date else s


def frame_label(track: str, kind: str):
    """'Real' for a real satellite picture, 'AI-made' for a picture a learned model made."""
    if kind == "observed" or track in ("truth", "inputs"):
        return "Real"
    return "AI-made" if track in AI_TRACKS else "Computer-made"


def _font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _resize_values(vals, width):
    """Shrink an 8-bit value image without blending 'no data' into real temperatures."""
    h, w = vals.shape
    if width >= w:
        return vals
    size = (width, max(1, round(h * width / w)))
    valid = (vals > 0).astype(np.float32)
    num = cv2.resize(vals.astype(np.float32) * valid, size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
    out = np.where(den > 0.5, np.round(num / np.maximum(den, 1e-6)), 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def compose(vals, lut, when, label, caption, width):
    """One RGB frame: the picture plus the strip with time, Real / AI-made label and caption."""
    vals = _resize_values(vals, width)
    h, w = vals.shape
    bh = max(34, round(h * 0.075))
    img = Image.new("RGB", (w, h + bh), BANNER)
    img.paste(Image.fromarray(lut[vals], "RGB"), (0, 0))
    d = ImageDraw.Draw(img)
    f, small = _font(round(bh * 0.5)), _font(round(bh * 0.4))
    y = h + bh / 2
    d.text((12, y), when, font=f, fill=WHITE, anchor="lm")
    tw = d.textlength(label, font=f)
    x1 = w - 12 - d.textlength(caption, font=small) - 18
    x0 = x1 - tw - 28
    box = (x0, h + bh * 0.16, x1, h + bh * 0.84)
    if label == "Real":
        d.rounded_rectangle(box, radius=(box[3] - box[1]) / 2, outline=LIGHT, width=2)
        d.text(((x0 + x1) / 2, y), label, font=f, fill=WHITE, anchor="mm")
    else:                                            # picture made by a model or by maths: a solid, obvious label
        d.rounded_rectangle(box, radius=(box[3] - box[1]) / 2, fill=LIGHT)
        d.text(((x0 + x1) / 2, y), label, font=f, fill=BANNER, anchor="mm")
    d.text((w - 12, y), caption, font=small, fill=MID, anchor="rm")
    return img


def frame_times(manifest, track):
    """For each frame of the track, the time of the picture it actually shows (a held real picture keeps its own time)."""
    out = []
    for i, name in enumerate(manifest["tracks"][track]["files"]):
        m = re.search(r"_(\d+)\.png$", name)
        j = int(m.group(1)) if m else i
        out.append(datetime.fromisoformat(manifest["times"][min(j, len(manifest["times"]) - 1)]))
    return out


def render_frames(seq_dir: Path, manifest: dict, track: str, width: int):
    lut = colour_lookup(manifest["bt_min"], manifest["bt_max"])
    tr = manifest["tracks"][track]
    times = frame_times(manifest, track)
    caption = "Aviral" if track == "aviral" else f"Aviral · {tr['label']}"
    for i, name in enumerate(tr["files"]):
        vals = cv2.imread(str(seq_dir / name), cv2.IMREAD_UNCHANGED)
        if vals is None:
            raise OSError(f"Could not read {name}")
        label = frame_label(track, manifest["kinds"][i])
        yield compose(vals, lut, ist_text(times[i]), label, caption, width)


def make_gif(seq_dir: Path, manifest: dict, track: str, out: Path, max_bytes=MAX_BYTES, width=900, ms=350, min_width=240):
    """Write the GIF, shrinking the picture until the file is under max_bytes."""
    pal = Image.new("P", (1, 1))
    pal.putpalette([c for rgb in make_palette(manifest["bt_min"], manifest["bt_max"]) for c in rgb])
    w = min(width, manifest["width"])
    while True:
        frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in render_frames(seq_dir, manifest, track, w)]
        buf = io.BytesIO()
        durations = [ms] * (len(frames) - 1) + [ms * 4]           # rest a moment on the last picture
        frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
        if buf.tell() <= max_bytes or w <= min_width:
            break
        w = int(w * 0.8)
    out.write_bytes(buf.getvalue())
    return out


def ffmpeg_path():
    return shutil.which("ffmpeg")


def make_mp4(seq_dir: Path, manifest: dict, track: str, out: Path, width=1280, fps=3):
    """MP4 through ffmpeg (needs it on the machine). Frames are piped in as raw RGB."""
    exe = ffmpeg_path()
    if not exe:
        raise RuntimeError("ffmpeg is not installed")
    w = min(width, manifest["width"]) // 2 * 2
    frames = list(render_frames(seq_dir, manifest, track, w))
    fw, fh = frames[0].size
    fw2, fh2 = fw // 2 * 2, fh // 2 * 2                           # H.264 needs even sizes
    cmd = [exe, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{fw2}x{fh2}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out)]
    p = subprocess.run(cmd, input=b"".join(np.asarray(f.crop((0, 0, fw2, fh2))).tobytes() for f in frames),
                       capture_output=True, timeout=300)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[-300:])
    return out
