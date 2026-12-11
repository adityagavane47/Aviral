"""Run with:  python -m pytest -q      (needs no downloads)"""
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np
import pytest
import torch

from aviral.goes import pack, unpack
from aviral.infer import Farneback, Linear, Neural, densify
from aviral.io import Frame, read_any, read_insat, read_sequence, write_nc
from aviral.metrics import feature_offsets, score
from aviral.model import AviralNet, warp

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def clouds(h=256, w=320, seed=0):
    from scipy.ndimage import gaussian_filter
    x = gaussian_filter(np.random.default_rng(seed).normal(size=(h, w)), 5)
    return (260 + 18 * x / x.std()).clip(185, 325).astype(np.float32)


def moved(d):
    """(first, true middle, last) for cloud moving d pixels to the left."""
    big = clouds(256, 400)
    return [big[:, 20 + k:340 + k].copy() for k in (0, d // 2, d)]


def test_warp_direction():
    img = torch.zeros(1, 1, 32, 32)
    img[0, 0, 10, 12] = 1
    flow = torch.zeros(1, 2, 32, 32)
    flow[:, 0] = 2  # sample 2 px to the right, so the dot appears 2 px to the left
    assert warp(img, flow)[0, 0, 10, 10] == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("make", [Farneback, lambda: Neural(AviralNet().load_base(), "cpu")])
def test_motion_beats_averaging(make):
    """Catches the sign error of the old version, where 'optical flow' was worse than averaging."""
    a, mid, b = moved(12)
    inner = np.s_[24:-24, 24:-24]
    err = [np.sqrt(np.mean((m(a, b) - mid)[inner] ** 2)) for m in (make(), Linear())]
    assert err[0] < 0.35 * err[1]


def test_untrained_refinement_changes_nothing():
    a, _, b = moved(8)
    x, y = [torch.from_numpy(v)[None, None, :256, :320] / 300 for v in (a, b)]
    with torch.no_grad():
        assert torch.equal(AviralNet().load_base()(x, y), AviralNet(refine=False).load_base()(x, y))


def test_tiles_have_no_seams():
    a, _, b = moved(8)
    net = AviralNet().load_base()
    whole, tiled = Neural(net, "cpu", tile=1024)(a, b), Neural(net, "cpu", tile=192, overlap=64)(a, b)
    assert np.abs(whole - tiled).mean() < 0.3


def test_missing_pixels_stay_missing():
    a, _, b = moved(8)
    a[:20, :30] = np.nan
    out = Neural(AviralNet().load_base(), "cpu")(a, b)
    assert np.isnan(out[:20, :30]).all() and not np.isnan(out[20:]).any()


def test_densify_times_and_gap():
    f = [Frame(clouds(64, 64), T0 + timedelta(minutes=m)) for m in (0, 30, 150)]
    out = densify(f, Linear(), 4)
    assert [(x.time - T0).seconds / 60 for x in out] == [0, 7.5, 15, 22.5, 30, 150]
    assert [x.kind for x in out] == [0, 1, 1, 1, 0, 0]


def test_netcdf_round_trip(tmp_path):
    bt = clouds(64, 80)
    bt[0, :5] = np.nan
    f = [Frame(bt, T0 + timedelta(minutes=7.5 * i), "INSAT-3DS", kind=i % 2, source=f"f{i}",
               coords={"lat": np.ones((64, 80)), "lon": np.ones((64, 80))}) for i in range(3)]
    write_nc(tmp_path / "x.nc", f)
    g = read_any(tmp_path / "x.nc")
    assert [x.time for x in g] == [x.time for x in f] and [x.kind for x in g] == [0, 1, 0]
    np.testing.assert_allclose(g[1].bt, bt, atol=0.006)


def test_insat_layout(tmp_path):
    """A stand-in file with the documented INSAT L1B layout (not a real product)."""
    p = tmp_path / "3SIMG_19JUN2026_0030_L1B_STD_V01R00.h5"
    lat, lon = np.meshgrid(np.linspace(60, -60, 120), np.linspace(20, 140, 130), indexing="ij")
    with h5py.File(p, "w") as f:
        counts = np.full((1, 120, 130), 500, np.uint16)
        counts[0, 50, 60] = 1023
        f["IMG_TIR1"] = counts
        f["IMG_TIR1"].attrs["_FillValue"] = np.array([1023], np.uint16)
        f["IMG_TIR1_TEMP"] = np.linspace(340, 180, 1024).astype(np.float32)
        for n, v in (("Latitude", lat), ("Longitude", lon)):
            f[n] = np.round(v * 100).astype(np.int16)
            f[n].attrs["scale_factor"] = np.array([0.01], np.float32)
    fr = read_insat(p)
    assert fr.satellite == "INSAT-3DS" and fr.time == datetime(2026, 6, 19, 0, 30, tzinfo=timezone.utc)
    assert np.isnan(fr.bt).sum() == 1
    assert np.nanmax(fr.bt) == pytest.approx(340 - 160 * 500 / 1023, abs=0.01)
    assert fr.coords["lat"].min() >= -3 and fr.coords["lon"].max() <= 103


def test_mixed_satellites_rejected(tmp_path):
    for i, s in enumerate(("INSAT-3DS", "INSAT-3DR")):
        write_nc(tmp_path / f"{i}.nc", [Frame(clouds(64, 64), T0 + timedelta(minutes=15 * i), s)])
    with pytest.raises(ValueError, match="different satellites"):
        read_sequence(tmp_path.glob("*.nc"))


def test_metrics():
    t = clouds(256, 320)
    s = score(t, t)
    assert s["rmse"] == 0 and s["ssim"] == pytest.approx(1) and s["motion_err"] < 0.1
    big = clouds(256, 400)
    assert np.mean(feature_offsets(big[:, 23:343], big[:, 20:340])) == pytest.approx(3, abs=0.5)
    assert score(np.full_like(t, t.mean()) + t * 0.2 - t.mean() * 0.2, t)["sharpness"] < 0.3


def test_pack():
    x = np.array([[np.nan, 182.34, 329.99]], np.float32)
    np.testing.assert_allclose(unpack(pack(x)), x, atol=0.006)


def test_insat_other_channels(tmp_path):
    """Stand-in L1B file: VIS is 4x finer than TIR1; every channel lands on the TIR1 India crop."""
    from aviral.io import CHANNELS, insat_crop_box, read_insat_channel
    p = tmp_path / "3SIMG_19JUN2026_0030_L1B_STD_V01R00.h5"
    lat, lon = np.meshgrid(np.linspace(60, -60, 120), np.linspace(20, 140, 130), indexing="ij")
    with h5py.File(p, "w") as f:
        for n, v in (("Latitude", lat), ("Longitude", lon)):
            f[n] = np.round(v * 100).astype(np.int16)
            f[n].attrs["scale_factor"] = np.array([0.01], np.float32)
        for name in ("TIR1", "TIR2", "MIR", "WV"):
            counts = np.full((1, 120, 130), 500, np.uint16)
            counts[0, 50, 60] = 1023                                       # fill value
            f[f"IMG_{name}"] = counts
            f[f"IMG_{name}"].attrs["_FillValue"] = np.array([1023], np.uint16)
            f[f"IMG_{name}_TEMP"] = np.linspace(340, 180, 1024).astype(np.float32)
    box = insat_crop_box(p)
    r0, c0 = box[0].start, box[1].start
    with h5py.File(p, "a") as f:                                           # VIS: 4x finer, added once the crop is known
        vis = np.full((1, 480, 520), 200, np.uint16)
        vis[0, 4 * (r0 + 1):4 * (r0 + 2), 4 * (c0 + 2):4 * (c0 + 3)] = 0   # a whole 4x4 block of fill values
        vis[0, 4 * (r0 + 3) + 1, 4 * (c0 + 3) + 1] = 0                     # one bad pixel in another block
        f["IMG_VIS"] = vis
        f["IMG_VIS"].attrs["_FillValue"] = np.array([0], np.uint16)
        f["IMG_VIS_ALBEDO"] = np.linspace(0, 100, 1024).astype(np.float32)  # this table has no fill value
    ref = read_insat(p)
    for key in CHANNELS:
        a = read_insat_channel(p, key)
        assert a.shape == ref.bt.shape and a.dtype == np.float32
        np.testing.assert_array_equal(a, read_insat_channel(p, key, box=box))
    wv = read_insat_channel(p, "wv")
    np.testing.assert_array_equal(np.isnan(wv), np.isnan(ref.bt))          # same fill value, same crop
    assert np.nanmax(wv) == pytest.approx(340 - 160 * 500 / 1023, abs=0.01)
    v = read_insat_channel(p, "vis")
    albedo = 100 * 200 / 1023
    assert np.isnan(v[1, 2]) and np.isnan(v).sum() == 1                    # only the all-fill block is missing
    assert v[3, 3] == pytest.approx(albedo, abs=0.01)                      # the single bad pixel is ignored
    assert v[0, 0] == pytest.approx(albedo, abs=0.01)
