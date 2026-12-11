"""Web dashboard: python -m aviral.server   ->  http://127.0.0.1:8000

Serves the pages in web/, the time-lapses in outputs/sequences/ and the report in outputs/report/.
New sequences appear automatically: the folder is read again on every request.
The "Run" page uploads files, runs export.build in a worker thread and writes a new sequence folder.
"""

from __future__ import annotations

import json
import re
import shutil
import statistics
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
OUT = ROOT / "outputs" / "sequences"
REPORT = ROOT / "outputs" / "report"

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
FILE_RE = re.compile(r"^[A-Za-z0-9_-]{1,60}\.(png|nc|json)$")
UPLOAD_EXT = {".nc", ".h5"}
MAX_FILES = 64
MAX_BYTES = 2 * 1024**3          # per upload request
STEPS = {"15": 15.0, "7.5": 7.5}  # output step in minutes

app = FastAPI(title="Aviral", docs_url=None, redoc_url=None)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1)  # one model run at a time


# ---------- sequences ----------

def _sequence_dir(seq_id: str) -> Path:
    if not ID_RE.fullmatch(seq_id):
        raise HTTPException(404, "No such sequence")
    d = OUT / seq_id
    if not (d / "manifest.json").is_file():
        raise HTTPException(404, "No such sequence")
    return d


@app.get("/api/sequences")
def list_sequences():
    items = []
    if OUT.is_dir():
        for d in OUT.iterdir():
            mf = d / "manifest.json"
            if not (d.is_dir() and ID_RE.fullmatch(d.name) and mf.is_file()):
                continue  # also skips ".partial" folders that are still being written
            try:
                m = json.loads(mf.read_text())
                items.append({"id": d.name, "title": m["title"], "satellite": m["satellite"],
                              "synthetic": bool(m.get("synthetic")), "task": m.get("task"),
                              "frames": len(m["times"]), "has_truth": "truth" in m["tracks"],
                              "output_step_min": m.get("output_step_min"), "mtime": mf.stat().st_mtime})
            except (OSError, ValueError, KeyError):
                continue  # a half-written or damaged folder must not break the list
    items.sort(key=lambda s: -s["mtime"])
    return items


GEO_STEP = 8                                     # keep every 8th pixel of the lat/lon grid
_geo_cache: dict[tuple, dict | None] = {}


def downsample_geo(lat, lon, step=GEO_STEP):
    """Every `step`th pixel of the 2-D lat/lon arrays, as plain lists (missing = None)."""
    import numpy as np

    def rows(a):
        a = np.round(np.asarray(a, dtype=np.float64)[::step, ::step], 3)
        return [[None if not np.isfinite(v) else float(v) for v in r] for r in a]
    return {"step": step, "height": int(lat.shape[0]), "width": int(lat.shape[1]), "lat": rows(lat), "lon": rows(lon)}


def _geo_for(d: Path):
    """Lat/lon grid of a sequence, read from one of its .nc files and cached as geo.json. None if it has none."""
    mf = d / "manifest.json"
    key = (d.name, mf.stat().st_mtime_ns)
    if key in _geo_cache:
        return _geo_cache[key]
    geo = None
    cache = d / "geo.json"
    if cache.is_file() and cache.stat().st_mtime >= mf.stat().st_mtime:
        geo = json.loads(cache.read_text())
    else:
        import xarray as xr
        m = json.loads(mf.read_text())
        for nc in sorted(d.glob("*.nc"), key=lambda p: p.name != "aviral.nc"):
            try:
                with xr.open_dataset(nc, decode_times=False) as ds:
                    if "lat" not in ds.variables or "lon" not in ds.variables:
                        continue
                    lat, lon = ds["lat"].values, ds["lon"].values
            except Exception:
                continue
            if lat.ndim == 2 and lat.shape == lon.shape == (m["height"], m["width"]):
                geo = downsample_geo(lat, lon)
                cache.write_text(json.dumps(geo, separators=(",", ":")))
                break
    _geo_cache[key] = geo
    return geo


@app.get("/api/sequences/{seq_id}")
def get_manifest(seq_id: str):
    d = _sequence_dir(seq_id)
    m = json.loads((d / "manifest.json").read_text())
    m["has_geo"] = _geo_for(d) is not None
    return JSONResponse(m, headers={"Cache-Control": "no-cache"})


@app.get("/api/sequences/{seq_id}/geo")
def get_geo(seq_id: str):
    geo = _geo_for(_sequence_dir(seq_id))
    if geo is None:
        raise HTTPException(404, "This sequence has no latitude/longitude")
    return JSONResponse(geo, headers={"Cache-Control": "no-cache"})


@app.get("/api/sequences/{seq_id}/files/{name}")
def get_file(seq_id: str, name: str):
    d = _sequence_dir(seq_id)
    if not FILE_RE.fullmatch(name):
        raise HTTPException(404, "No such file")
    path = d / name
    if not path.is_file():
        raise HTTPException(404, "No such file")
    kw = {"filename": f"{seq_id}_{name}"} if name.endswith(".nc") else {}
    return FileResponse(path, headers={"Cache-Control": "no-cache"}, **kw)


COLD_C = -60.0                                   # "cold cloud" threshold for the storm chart
_stats_cache: dict[tuple, dict] = {}


def frame_stats(png, bt_min, bt_max, pixel_km, cold_c=COLD_C):
    """Storm numbers for one saved frame (8-bit: 0 = no data, 1..255 = bt_min..bt_max in kelvin).

    Returns the coldest cloud top in degrees C and the area colder than `cold_c` in km2
    (pixel count x pixel_km squared). Both are None when the frame has no data.
    Values are quantised to (bt_max - bt_min) / 254 K, about 0.6 K, by the 8-bit PNG.
    """
    import numpy as np
    png = np.asarray(png)
    valid = png > 0
    if not valid.any():
        return {"coldest_c": None, "area_km2": None}
    kelvin = bt_min + (png[valid].astype(np.float64) - 1) / 254 * (bt_max - bt_min)
    return {"coldest_c": round(float(kelvin.min() - 273.15), 1),
            "area_km2": int(round(np.count_nonzero(kelvin - 273.15 < cold_c) * pixel_km ** 2))}


@app.get("/api/sequences/{seq_id}/stats")
def get_stats(seq_id: str, track: str):
    """Coldest cloud top and cold-cloud area for every frame of one track (computed once, then cached)."""
    import cv2
    d = _sequence_dir(seq_id)
    mf = d / "manifest.json"
    m = json.loads(mf.read_text())
    if track not in m["tracks"]:
        raise HTTPException(404, "No such track")
    key = (seq_id, track, mf.stat().st_mtime_ns)
    if key not in _stats_cache:
        rows = []
        for name in m["tracks"][track]["files"]:
            if not FILE_RE.fullmatch(name):
                raise HTTPException(500, "Bad file name in manifest")
            img = cv2.imread(str(d / name), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise HTTPException(500, f"Could not read {name}")
            rows.append(frame_stats(img, m["bt_min"], m["bt_max"], m["pixel_km"]))
        for old in [k for k in _stats_cache if k[:2] == key[:2]]:
            _stats_cache.pop(old)
        _stats_cache[key] = {"track": track, "cold_c": COLD_C,
                             "coldest_c": [r["coldest_c"] for r in rows], "area_km2": [r["area_km2"] for r in rows]}
    return JSONResponse(_stats_cache[key], headers={"Cache-Control": "no-cache"})


_video_lock = threading.Lock()                   # one video at a time


@app.get("/api/capabilities")
def capabilities():
    from . import timelapse
    return {"mp4": timelapse.ffmpeg_path() is not None}


@app.get("/api/sequences/{seq_id}/timelapse")
def get_timelapse(seq_id: str, track: str = "aviral", format: str = "gif"):
    """An animated GIF (or MP4, if ffmpeg is installed) of one method's frames, with IST time and Real / AI-made labels."""
    from . import timelapse
    d = _sequence_dir(seq_id)
    mf = d / "manifest.json"
    m = json.loads(mf.read_text())
    if track not in m["tracks"]:
        raise HTTPException(404, "No such track")
    if format not in ("gif", "mp4"):
        raise HTTPException(400, "Choose gif or mp4")
    if format == "mp4" and timelapse.ffmpeg_path() is None:
        raise HTTPException(400, "MP4 needs ffmpeg, which is not installed on this machine. Use the GIF.")
    out = d / f"timelapse_{track}.{format}"
    with _video_lock:
        if not out.is_file() or out.stat().st_mtime < mf.stat().st_mtime:
            try:
                (timelapse.make_gif if format == "gif" else timelapse.make_mp4)(d, m, track, out)
            except Exception as e:
                out.unlink(missing_ok=True)
                raise HTTPException(500, f"Could not make the video: {e}")
    return FileResponse(out, media_type="image/gif" if format == "gif" else "video/mp4",
                        filename=f"{seq_id}_{track}.{format}", headers={"Cache-Control": "no-cache"})


@app.get("/api/summary")
def get_summary():
    p = REPORT / "summary.json"
    if not p.is_file():
        raise HTTPException(404, "No report yet. Run: python -m aviral.evaluate")
    return JSONResponse(json.loads(p.read_text()), headers={"Cache-Control": "no-cache"})


# ---------- runs ----------

def _update(job_id, **kw):
    with _lock:
        _jobs[job_id].update(kw)


def _run(job_id: str, tmp: Path, names: list[str], step: float):
    """Worker thread: read the files, run export.build, write outputs/sequences/<id>/."""
    try:
        from . import export, io  # heavy imports (torch, cv2) only when a run starts

        _update(job_id, state="reading", message="Reading files", progress=0.0)
        paths = sorted(tmp.glob("[0-9][0-9][0-9].*"))
        try:
            frames = io.read_sequence(paths)
        except Exception as e:  # show the user's own file names, not our stored ones
            msg = str(e)
            for p, n in zip(paths, names):
                msg = msg.replace(p.name, n)
            raise ValueError(msg) from None
        gaps = [(b.time - a.time).total_seconds() / 60 for a, b in zip(frames, frames[1:])]
        have = statistics.median(gaps)
        factor = round(have / step)
        if factor not in (2, 4, 8) or abs(have / step - factor) > 0.05:
            raise ValueError(f"The files are {have:g} min apart. For {step:g} min frames they must be "
                             f"{step * 2:g}, {step * 4:g} or {step * 8:g} min apart.")
        title = f"{frames[0].satellite}, {frames[0].time:%d %b %Y %H:%M} UTC (uploaded)"
        seq_id = f"run-{export.slug(frames[0].satellite)}-{frames[0].time:%Y%m%d-%H%M}-{uuid.uuid4().hex[:6]}"
        _update(job_id, state="running", message="Generating frames", progress=0.0)
        m = export.build(frames, OUT / seq_id, title, factor=factor,
                         progress=lambda p: _update(job_id, progress=round(float(p), 3)),
                         channel_paths={p.name: p for p in paths if p.suffix == ".h5"} or None)
        nc = "aviral.nc" if "aviral" in m["tracks"] else next(
            (t["nc"] for t in m["tracks"].values() if t.get("nc")), None)
        _update(job_id, state="done", message="Done", progress=1.0, sequence=seq_id, nc=nc,
                generated=m["kinds"].count("interpolated"))
    except Exception as e:
        _update(job_id, state="error", message=str(e) or e.__class__.__name__)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/runs")
def start_run(files: list[UploadFile] = File(...), step: str = Form("15")):
    if step not in STEPS:
        raise HTTPException(400, "Choose 15 or 7.5 minutes")
    if not 2 <= len(files) <= MAX_FILES:
        raise HTTPException(400, f"Upload between 2 and {MAX_FILES} files")
    exts = [Path(f.filename or "").suffix.lower() for f in files]
    if any(e not in UPLOAD_EXT for e in exts):
        raise HTTPException(400, "Only .nc and .h5 files are accepted")
    tmp, total = Path(tempfile.mkdtemp(prefix="aviral-run-")), 0
    try:
        for i, (f, ext) in enumerate(zip(files, exts)):
            with open(tmp / f"{i:03d}{ext}", "wb") as out:  # our own name: the uploaded name is never a path
                while chunk := f.file.read(1 << 20):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise HTTPException(413, "Upload is too large (limit 2 GB)")
                    out.write(chunk)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        for old in sorted(_jobs, key=lambda j: _jobs[j]["created"])[:-20]:
            _jobs.pop(old)  # keep the last 20 jobs
        _jobs[job_id] = {"id": job_id, "state": "queued", "message": "Waiting for the previous run",
                         "progress": 0.0, "created": time.time()}
    names = [Path(f.filename).name[:80] for f in files]
    _pool.submit(_run, job_id, tmp, names, STEPS[step])
    return {"id": job_id}


@app.get("/api/runs/{job_id}")
def get_run(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "No such run")
        return dict(job)


# ---------- pages ----------

app.mount("/report", StaticFiles(directory=REPORT, html=True, check_dir=False), name="report")
app.mount("/", StaticFiles(directory=WEB, html=True, check_dir=False), name="web")


def main():
    import argparse

    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"Aviral dashboard: http://127.0.0.1:{a.port}")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
