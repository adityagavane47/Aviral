"""Dashboard server: listing, safe file access, upload checks."""
import json

import pytest
from fastapi.testclient import TestClient

from aviral import server


@pytest.fixture()
def client(tmp_path, monkeypatch):
    seq = tmp_path / "seq-a"
    seq.mkdir()
    (seq / "manifest.json").write_text(json.dumps({"title": "T", "satellite": "GOES-19", "times": ["x", "y"],
                                                   "tracks": {"inputs": {}}}))
    (seq / "observed_000.png").write_bytes(b"png")
    (tmp_path / "secret.png").write_bytes(b"no")
    (tmp_path / "broken").mkdir()                      # no manifest: must not appear
    (tmp_path / "half.partial").mkdir()
    monkeypatch.setattr(server, "OUT", tmp_path)
    return TestClient(server.app)


def test_lists_only_finished_sequences(client):
    assert [s["id"] for s in client.get("/api/sequences").json()] == ["seq-a"]


def test_files_are_confined_to_the_sequence_folder(client):
    assert client.get("/api/sequences/seq-a/files/observed_000.png").content == b"png"
    for bad in ("/api/sequences/..%2Fseq-a/files/observed_000.png", "/api/sequences/seq-a/files/..%2Fsecret.png",
                "/api/sequences/seq-a/files/secret.txt", "/api/sequences/broken", "/api/sequences/half.partial"):
        assert client.get(bad).status_code == 404


def test_upload_accepts_only_nc_and_h5(client):
    files = [("files", ("a.txt", b"x")), ("files", ("b.nc", b"x"))]
    assert client.post("/api/runs", files=files, data={"step": "15"}).status_code == 400
    assert client.post("/api/runs", files=[("files", ("b.nc", b"x"))], data={"step": "15"}).status_code == 400
    ok = [("files", ("a.nc", b"x")), ("files", ("b.nc", b"x"))]
    assert client.post("/api/runs", files=ok, data={"step": "9"}).status_code == 400


def test_frame_stats():
    import numpy as np
    png = np.zeros((4, 4), np.uint8)               # 0 = no data
    png[0, 0] = 1                                   # = bt_min = 180 K = -93.15 C
    png[0, 1] = 255                                 # = bt_max = 330 K
    png[1, :] = 100                                 # 180 + 99/254*150 = 238.46 K = -34.7 C: not cold enough
    png[2, :2] = 40                                 # 180 + 39/254*150 = 203.0 K = -70.1 C: colder than -60 C
    s = server.frame_stats(png, 180.0, 330.0, pixel_km=4.0)
    assert abs(s["coldest_c"] - (-93.15)) < 0.06
    assert s["area_km2"] == 3 * 16                  # the bt_min pixel and the two 40s
    assert server.frame_stats(np.zeros((2, 2), np.uint8), 180.0, 330.0, 4.0) == {"coldest_c": None, "area_km2": None}


def test_stats_endpoint_uses_saved_pngs(client):
    import cv2
    import numpy as np
    d = server.OUT / "seq-a"
    m = json.loads((d / "manifest.json").read_text())
    m.update(bt_min=180.0, bt_max=330.0, pixel_km=4.0)
    m["tracks"] = {"aviral": {"files": ["a_000.png", "a_001.png"]}}
    (d / "manifest.json").write_text(json.dumps(m))
    cv2.imwrite(str(d / "a_000.png"), np.full((3, 3), 255, np.uint8))
    cv2.imwrite(str(d / "a_001.png"), np.full((3, 3), 1, np.uint8))
    r = client.get("/api/sequences/seq-a/stats", params={"track": "aviral"}).json()
    assert abs(r["coldest_c"][0] - 56.85) < 0.06 and abs(r["coldest_c"][1] + 93.15) < 0.06
    assert r["area_km2"] == [0, 9 * 16]
    assert client.get("/api/sequences/seq-a/stats", params={"track": "nope"}).status_code == 404


def test_geo_grid_is_downsampled_and_optional(client):
    import numpy as np
    import xarray as xr
    d = server.OUT / "seq-a"
    m = json.loads((d / "manifest.json").read_text())
    m.update(height=20, width=17)
    (d / "manifest.json").write_text(json.dumps(m))
    assert client.get("/api/sequences/seq-a").json()["has_geo"] is False        # no .nc yet (like the GOES ones)
    assert client.get("/api/sequences/seq-a/geo").status_code == 404
    lat = np.linspace(10, 30, 20)[:, None] + np.zeros((20, 17))
    lon = np.linspace(70, 90, 17)[None, :] + np.zeros((20, 17))
    lat[0, 0] = np.nan
    xr.Dataset(coords={"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)}).to_netcdf(d / "aviral.nc")
    server._geo_cache.clear()
    g = client.get("/api/sequences/seq-a/geo").json()
    assert (g["step"], len(g["lat"]), len(g["lat"][0])) == (8, 3, 3)             # rows 0, 8, 16 and columns 0, 8, 16
    assert g["lat"][0][0] is None and abs(g["lat"][1][0] - lat[8, 0]) < 1e-3
    assert abs(g["lon"][0][2] - lon[0, 16]) < 1e-3
    assert client.get("/api/sequences/seq-a").json()["has_geo"] is True


def _tiny_sequence(root):
    """A 3-frame sequence on disk: real, generated, real."""
    import cv2
    import numpy as np
    d = root / "tl"
    d.mkdir()
    rng = np.random.default_rng(0)
    for name in ("observed_000.png", "aviral_001.png", "observed_002.png"):
        v = rng.integers(1, 256, (40, 60)).astype(np.uint8)
        v[:5] = 0                                                       # a strip of "no data"
        cv2.imwrite(str(d / name), v)
    files = ["observed_000.png", "aviral_001.png", "observed_002.png"]
    m = {"title": "T", "satellite": "GOES-19", "task": "interpolate", "synthetic": False, "width": 60, "height": 40,
         "pixel_km": 4.0, "bt_min": 180.0, "bt_max": 330.0,
         "times": ["2026-10-27T00:00:00+00:00", "2026-10-27T00:15:00+00:00", "2026-10-27T00:30:00+00:00"],
         "kinds": ["observed", "interpolated", "observed"], "input_step_min": 30, "output_step_min": 15,
         "tracks": {"aviral": {"label": "Aviral", "files": files, "scores": None},
                    "inputs": {"label": "Input frames only", "files": ["observed_000.png"] * 2 + ["observed_002.png"], "scores": None}}}
    (d / "manifest.json").write_text(json.dumps(m))
    return d, m


def test_ist_clock_and_labels():
    from datetime import datetime, timezone
    from aviral import timelapse
    assert timelapse.ist_text(datetime(2026, 10, 27, 2, 45, tzinfo=timezone.utc), with_date=False) == "8:15 am IST"
    assert timelapse.ist_text(datetime(2026, 10, 27, 18, 30, tzinfo=timezone.utc), with_date=False) == "12:00 am IST"
    assert timelapse.frame_label("aviral", "interpolated") == "AI-made"
    assert timelapse.frame_label("aviral", "observed") == "Real"
    assert timelapse.frame_label("inputs", "interpolated") == "Real"
    assert timelapse.frame_label("farneback", "interpolated") == "Computer-made"


def test_timelapse_gif(client):
    from PIL import Image
    d, m = _tiny_sequence(server.OUT)
    r = client.get("/api/sequences/tl/timelapse", params={"track": "aviral"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/gif"
    gif = d / "timelapse_aviral.gif"
    with Image.open(gif) as im:
        assert im.n_frames == 3 and im.size[0] == 60 and im.size[1] > 40      # the picture plus the text strip
    assert client.get("/api/sequences/tl/timelapse", params={"track": "nope"}).status_code == 404
    assert client.get("/api/sequences/tl/timelapse", params={"format": "avi"}).status_code == 400
    from aviral import timelapse
    if timelapse.ffmpeg_path() is None:
        assert client.get("/api/sequences/tl/timelapse", params={"format": "mp4"}).status_code == 400
    assert client.get("/api/capabilities").json() == {"mp4": timelapse.ffmpeg_path() is not None}


def test_gif_shrinks_to_fit_the_size_limit(tmp_path):
    from PIL import Image
    from aviral import timelapse
    d, m = _tiny_sequence(tmp_path)
    small = timelapse.make_gif(d, m, "aviral", tmp_path / "a.gif", max_bytes=10**9, width=60)
    tiny = timelapse.make_gif(d, m, "aviral", tmp_path / "b.gif", max_bytes=1, width=60, min_width=20)   # impossible limit: shrinks to the floor
    with Image.open(small) as a, Image.open(tiny) as b:
        assert a.size[0] == 60 and b.size[0] <= 38
