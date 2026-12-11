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
