"""Read GOES/Himawari-style .nc, INSAT .h5 and our own .nc files; write CF-style .nc.

Every reader returns a list of Frame objects holding brightness temperature in Kelvin,
with NaN where there is no valid data (space, missing lines).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OBSERVED, INTERPOLATED, FORECAST = 0, 1, 2
KIND_NAMES = {OBSERVED: "observed", INTERPOLATED: "interpolated", FORECAST: "forecast"}

# Default INSAT crop: India and surrounding seas (lat_min, lat_max, lon_min, lon_max)
INDIA = (-2.0, 40.0, 60.0, 102.0)


@dataclass
class Frame:
    bt: np.ndarray                    # (H, W) float32, Kelvin, NaN = invalid
    time: datetime                    # UTC, scan start
    satellite: str = "unknown"
    pixel_km: float = 4.0             # nominal pixel size at nadir
    kind: int = OBSERVED
    source: str = ""                  # file name(s) the frame came from
    coords: dict = field(default_factory=dict)  # y, x (1-D) and/or lat, lon (2-D)
    proj: dict = field(default_factory=dict)    # grid-mapping attributes, if known

    def like(self, bt, time, kind, source):
        return replace(self, bt=bt.astype(np.float32), time=time, kind=kind, source=source)


# ------------------------------------------------------------------ helpers

def _utc(text: str) -> datetime:
    text = text.strip().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S",
                "%d-%b-%YT%H:%M:%S", "%d-%m-%YT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise ValueError(f"Cannot parse time: {text!r}")


def coarsen(a: np.ndarray, f: int) -> np.ndarray:
    """Block-average by f. A block is NaN if any pixel in it is NaN."""
    if f == 1:
        return a
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3)).astype(np.float32)


def _native(attrs) -> dict:
    """Attributes as plain Python types, so they can be written back to NetCDF."""
    out = {}
    for k, v in attrs.items():
        if isinstance(v, np.ndarray):
            v = v.tolist() if v.size > 1 else v.item()
        elif isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        out[str(k)] = v
    return out


# ------------------------------------------------------------------ GOES ABI

def read_goes(path, coarsen_to_4km=True, window=None) -> Frame:
    """GOES-R ABI L2 CMIP file (channel 13). window = (row0, row1, col0, col1) after coarsening."""
    import xarray as xr

    with xr.open_dataset(path) as ds:
        bt = ds["CMI"].values.astype(np.float32)
        band = int(np.atleast_1d(ds["band_id"].values)[0]) if "band_id" in ds else 13
        if band != 13:
            raise ValueError(f"{path}: band {band}; expected channel 13 (10.3 um)")
        y, x = ds["y"].values.astype(np.float64), ds["x"].values.astype(np.float64)
        time = _utc(ds.attrs["time_coverage_start"])
        sat = ds.attrs.get("platform_ID", "GOES").replace("G", "GOES-", 1)
        proj = _native(ds["goes_imager_projection"].attrs) if "goes_imager_projection" in ds else {}

    km = 2.0
    if coarsen_to_4km:  # match INSAT's 4 km TIR1 pixels
        bt = coarsen(bt, 2)
        y = y[: bt.shape[0] * 2].reshape(-1, 2).mean(1)
        x = x[: bt.shape[1] * 2].reshape(-1, 2).mean(1)
        km = 4.0
    if window:
        r0, r1, c0, c1 = window
        bt, y, x = bt[r0:r1, c0:c1], y[r0:r1], x[c0:c1]
    return Frame(bt, time, sat, km, source=Path(path).name, coords={"y": y, "x": x}, proj=proj)


# ------------------------------------------------------------------ INSAT imager

def _scaled(dset) -> np.ndarray:
    raw = dset[()]
    out = raw.astype(np.float32)
    if "_FillValue" in dset.attrs:
        out[raw == np.ravel(dset.attrs["_FillValue"])[0]] = np.nan
    scale = float(np.ravel(dset.attrs.get("scale_factor", 1.0))[0])
    offset = float(np.ravel(dset.attrs.get("add_offset", 0.0))[0])
    return out * scale + offset


def read_insat(path, bbox=INDIA, channel="TIR1") -> Frame:
    """INSAT-3D/3DR/3DS imager L1B (full disk) or L1C (map-projected sector) .h5 file.

    The image holds grey counts; IMG_TIR1_TEMP is the count -> Kelvin lookup table.
    """
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        img = f[f"IMG_{channel}"]
        counts = np.squeeze(img[()]).astype(np.int64)
        lut = np.ravel(f[f"IMG_{channel}_TEMP"][()]).astype(np.float32)
        bt = lut[np.clip(counts, 0, lut.size - 1)]
        bad = (counts < 0) | (counts >= lut.size)
        if "_FillValue" in img.attrs:
            bad |= counts == int(np.ravel(img.attrs["_FillValue"])[0])
        bt[bad | ~np.isfinite(bt) | (bt < 150) | (bt > 350)] = np.nan

        coords, proj = {}, {}
        if "Latitude" in f and "Longitude" in f:            # L1B: per-pixel lat/lon
            lat, lon = np.squeeze(_scaled(f["Latitude"])), np.squeeze(_scaled(f["Longitude"]))
            lat[np.abs(lat) > 90] = np.nan
            lon[np.abs(lon) > 360] = np.nan
            if bbox:
                inside = (lat >= bbox[0]) & (lat <= bbox[1]) & (lon >= bbox[2]) & (lon <= bbox[3])
                if not inside.any():
                    raise ValueError(f"{path.name}: no pixels inside {bbox}")
                rows, cols = np.where(inside.any(1))[0], np.where(inside.any(0))[0]
                box = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
                bt, lat, lon = bt[box], lat[box], lon[box]
            coords = {"lat": lat, "lon": lon}
        elif "X" in f and "Y" in f:                         # L1C: projected grid
            coords = {"y": np.ravel(f["Y"][()]).astype(float), "x": np.ravel(f["X"][()]).astype(float)}
            if "Projection_Information" in f:
                proj = _native(f["Projection_Information"].attrs)

        # Nominal slot from the file name (3SIMG_19JUN2026_0030_L1B_...), else the header
        m = re.match(r"(3[A-Z])IMG_(\d{2}[A-Za-z]{3}\d{4})_(\d{4})", path.name)
        if m:
            time = datetime.strptime(m[2] + m[3], "%d%b%Y%H%M").replace(tzinfo=timezone.utc)
        else:
            t = f.attrs["Acquisition_Start_Time"]
            t = t[0] if isinstance(t, np.ndarray) else t
            time = _utc(t.decode() if isinstance(t, bytes) else str(t))
    sat = {"3D": "INSAT-3D", "3R": "INSAT-3DR", "3S": "INSAT-3DS"}.get(path.name[:2], "INSAT")
    return Frame(bt.astype(np.float32), time, sat, 4.0, source=path.name, coords=coords, proj=proj)


# ------------------------------------------------------------------ our own format

def write_nc(path, frames: list[Frame], title="", method=""):
    """Write frames to one CF-style NetCDF file. Generated frames are flagged as such."""
    import xarray as xr

    first = frames[0]
    coords = {"time": [np.datetime64(f.time.replace(tzinfo=None), "ns") for f in frames]}
    for name in ("y", "x"):
        if name in first.coords:
            coords[name] = (name, first.coords[name])
    for name, unit in (("lat", "degrees_north"), ("lon", "degrees_east")):
        if name in first.coords:
            coords[name] = (("y", "x"), first.coords[name].astype(np.float32), {"units": unit})

    ds = xr.Dataset(
        {
            "brightness_temperature": (
                ("time", "y", "x"), np.stack([f.bt for f in frames]),
                {"units": "K", "long_name": "Thermal infrared (~10.5 um) brightness temperature",
                 "standard_name": "toa_brightness_temperature"}),
            "frame_type": (
                ("time",), np.array([f.kind for f in frames], np.int8),
                {"flag_values": np.array([0, 1, 2], np.int8),
                 "flag_meanings": "observed interpolated forecast"}),
            "source": (("time",), np.array([f.source for f in frames], dtype=object)),
        },
        coords=coords,
        attrs={
            "Conventions": "CF-1.8", "title": title or "Aviral sequence",
            "satellite": first.satellite, "pixel_km": float(first.pixel_km), "method": method,
            "comment": "Frames with frame_type 1 or 2 are model output, not satellite observations.",
        },
    )
    if first.proj:
        ds["projection"] = ((), 0, {k: v for k, v in first.proj.items() if v is not None})
        ds["brightness_temperature"].attrs["grid_mapping"] = "projection"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding={
        "brightness_temperature": {"dtype": "int16", "scale_factor": 0.01, "add_offset": 250.0,
                                   "_FillValue": -32768, "zlib": True, "complevel": 4},
        "time": {"units": "seconds since 2000-01-01 00:00:00"}})


def _read_own(path) -> list[Frame]:
    import xarray as xr

    with xr.open_dataset(path) as ds:
        bt = ds["brightness_temperature"].values.astype(np.float32)
        coords = {k: ds[k].values for k in ("y", "x", "lat", "lon") if k in ds.coords}
        proj = _native(ds["projection"].attrs) if "projection" in ds else {}
        secs = ds["time"].values.astype("datetime64[ms]").astype(np.int64) / 1000.0
        return [Frame(bt[i], datetime.fromtimestamp(float(secs[i]), timezone.utc),
                      ds.attrs.get("satellite", "unknown"), float(ds.attrs.get("pixel_km", 4.0)),
                      int(ds["frame_type"].values[i]), str(ds["source"].values[i]), coords, proj)
                for i in range(len(secs))]


def read_any(path, **kw) -> list[Frame]:
    """Read any supported file and return its frames."""
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5", ".hdf"):
        return [read_insat(path, **{k: v for k, v in kw.items() if k in ("bbox", "channel")})]
    if path.suffix.lower() != ".nc":
        raise ValueError(f"{path.name}: expected a .nc or .h5 file")
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as ds:
        names = set(ds.variables)
    if "brightness_temperature" in names and "frame_type" in names:
        return _read_own(path)
    if "CMI" in names:
        return [read_goes(path, **{k: v for k, v in kw.items() if k in ("coarsen_to_4km", "window")})]
    raise ValueError(f"{path.name}: not a GOES CMIP, INSAT or Aviral file (variables: {sorted(names)[:8]})")


def read_sequence(paths, **kw) -> list[Frame]:
    """Read many files into one time-ordered sequence on a common grid."""
    frames = sorted((f for p in paths for f in read_any(p, **kw)), key=lambda f: f.time)
    if not frames:
        raise ValueError("No input files")
    for a, b in zip(frames, frames[1:]):
        if a.time == b.time:
            raise ValueError(f"Two frames share the same time, {a.time:%Y-%m-%d %H:%M}")
        if a.satellite != b.satellite:
            raise ValueError(f"Frames come from different satellites ({a.satellite}, {b.satellite})")
        if a.bt.shape != b.bt.shape:
            raise ValueError(f"Frames have different sizes: {a.bt.shape} and {b.bt.shape}")
    return frames
