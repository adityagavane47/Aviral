"""Download GOES-19 channel-13 imagery from NOAA's public AWS bucket (no account needed).

  python -m aviral.goes cache --split train val test     # training data, as compact arrays
  python -m aviral.goes raw --start 2026-07-18T00:01 --hours 3 --out data/demo   # original .nc files
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time as clock
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

from .io import read_goes

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "windows.json"
CACHE = ROOT / "data" / "cache"
_session = requests.Session()


def _get(url, tries=4, **kw):
    for i in range(tries):
        try:
            r = _session.get(url, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            clock.sleep(2 ** i)


def list_files(satellite, product, start: datetime, hours: float):
    """[(scan start, url)] for channel 13, in time order."""
    base = f"https://noaa-{satellite}.s3.amazonaws.com/"
    end, out = start + timedelta(hours=hours), {}
    hour = start.replace(minute=0, second=0, microsecond=0)
    while hour <= end:
        prefix = f"ABI-L2-{product}/{hour:%Y/%j/%H}/OR_ABI-L2-{product}-M6C13_"
        tree = ET.fromstring(_get(base, params={"list-type": "2", "prefix": prefix}).content)
        for el in tree.iter("{http://s3.amazonaws.com/doc/2006-03-01/}Key"):
            s = re.search(r"_s(\d{13})", el.text)
            t = datetime.strptime(s[1], "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
            if start <= t <= end:
                out[t] = base + el.text
        hour += timedelta(hours=1)
    return sorted(out.items())


# Cache encoding: uint16 = (K - 100) * 100, with 0 meaning "no data"
def pack(bt):
    q = np.clip(np.round((np.nan_to_num(bt, nan=100.0) - 100.0) * 100.0), 0, 65535)
    return q.astype(np.uint16)


def unpack(q):
    bt = q.astype(np.float32) / 100.0 + 100.0
    bt[q == 0] = np.nan
    return bt


def window_name(product, start):
    return f"{product}_{start.replace(':', '').replace('-', '')}"


def cache_window(satellite, product, start, hours, crop, out: Path, workers=8):
    done = out / "meta.json"
    if done.exists():
        print(f"  {out.name}: already cached")
        return
    t0 = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    files = list_files(satellite, product, t0, hours)
    if len(files) < 3:
        print(f"  {out.name}: only {len(files)} files in the bucket, skipped")
        return

    def one(item):
        t, url = item
        try:
            with tempfile.NamedTemporaryFile(suffix=".nc") as tmp:
                tmp.write(_get(url).content)
                tmp.flush()
                return t, pack(read_goes_locked(tmp.name, crop))
        except Exception as e:  # one bad file should not end a long download
            print(f"    skipped {url.rsplit('/', 1)[-1]}: {e}")
            return None

    began = clock.time()
    with ThreadPoolExecutor(workers) as ex:
        got = [g for g in ex.map(one, files) if g is not None]
    if len(got) < 3:
        print(f"  {out.name}: fewer than 3 readable files, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "bt.npy", np.stack([g[1] for g in got]))
    done.write_text(json.dumps({"satellite": satellite.upper().replace("GOES", "GOES-"), "product": product,
                                "pixel_km": 4.0, "times": [g[0].isoformat() for g in got]}))
    print(f"  {out.name}: {len(got)} frames, {clock.time() - began:.0f} s")


_lock = __import__("threading").Lock()


def read_goes_locked(path, crop):
    with _lock:  # the NetCDF C library is not thread-safe; downloads still run in parallel
        return read_goes(path, window=crop).bt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--split", nargs="+", default=["train", "val", "test"])
    c.add_argument("--config", type=Path, default=CONFIG)
    c.add_argument("--out", type=Path, default=CACHE)
    c.add_argument("--limit", type=int, help="only the first N windows of each split (quick trial)")
    r = sub.add_parser("raw")
    r.add_argument("--satellite", default="goes19")
    r.add_argument("--product", default="CMIPC", choices=["CMIPC", "CMIPF"])
    r.add_argument("--start", required=True)
    r.add_argument("--hours", type=float, default=3)
    r.add_argument("--out", type=Path, default=ROOT / "data" / "demo")
    a = ap.parse_args()

    if a.cmd == "raw":
        a.out.mkdir(parents=True, exist_ok=True)
        files = list_files(a.satellite, a.product, datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc), a.hours)
        for _, url in files:
            dest = a.out / url.rsplit("/", 1)[-1]
            if not dest.exists():
                dest.write_bytes(_get(url).content)
        print(f"{len(files)} files in {a.out}")
        return

    cfg = json.loads(a.config.read_text())
    for split in a.split:
        print(split)
        for product, start, hours in cfg[split][: a.limit]:
            cache_window(cfg["satellite"], product, start, hours, cfg["crop_4km"][product],
                         a.out / split / window_name(product, start))


if __name__ == "__main__":
    main()
