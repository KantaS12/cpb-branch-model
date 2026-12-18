"""Checks for the pinned downloads: the SHA-256 guard, the skip for a verified copy and the local map."""
import hashlib

import pytest

import fetch_data as FD
from roads import PBF


def test_check_sha256_refuses_other_bytes():
    sha = hashlib.sha256(b"map").hexdigest()
    assert FD.check_sha256(b"map", sha, "map") == b"map"
    with pytest.raises(ValueError, match="SHA-256"):
        FD.check_sha256(b"other", sha, "map")


def test_fetch_pinned_keeps_a_verified_copy_and_refuses_a_bad_download(tmp_path, monkeypatch):
    path, sha = tmp_path / "map.pbf", hashlib.sha256(b"map").hexdigest()
    path.write_bytes(b"map")
    monkeypatch.setattr(FD, "get", lambda url: pytest.fail("downloaded although a verified copy exists"))
    assert FD.fetch_pinned("https://example.org/map.pbf", path, sha) == b"map"
    path.write_bytes(b"stale")
    monkeypatch.setattr(FD, "get", lambda url: type("Response", (), {"content": b"tampered"}))
    with pytest.raises(ValueError, match="SHA-256"):
        FD.fetch_pinned("https://example.org/map.pbf", path, sha)
    assert path.read_bytes() == b"stale"


@pytest.mark.skipif(not PBF.exists(), reason="run src/fetch_data.py first")
def test_local_map_is_the_pinned_map():
    assert hashlib.sha256(PBF.read_bytes()).hexdigest() == FD.OSM_SHA256
