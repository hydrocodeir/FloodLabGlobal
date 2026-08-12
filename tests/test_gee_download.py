import pytest
import requests

from floodlab.gee import geotiff_download


class FakeResponse:
    def __init__(self, payload: bytes, status_code: int = 200):
        self.payload = payload
        self.status_code = status_code
        self.text = payload.decode(errors="replace")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error

    def iter_content(self, chunk_size: int):
        yield from (
            self.payload[index : index + chunk_size]
            for index in range(0, len(self.payload), chunk_size)
        )


def test_geotiff_download_returns_a_valid_zip(monkeypatch):
    payload = b"PK\x03\x04geotiff"
    monkeypatch.setattr("floodlab.gee.geotiff_download_url", lambda *_args: "https://example.test")
    monkeypatch.setattr(
        "floodlab.gee.requests.get",
        lambda *_args, **_kwargs: FakeResponse(payload),
    )

    assert geotiff_download(None, None, "test", 250) == payload


def test_geotiff_download_surfaces_earth_engine_errors(monkeypatch):
    monkeypatch.setattr("floodlab.gee.geotiff_download_url", lambda *_args: "https://example.test")
    monkeypatch.setattr(
        "floodlab.gee.requests.get",
        lambda *_args, **_kwargs: FakeResponse(b"Request too large", status_code=400),
    )

    with pytest.raises(RuntimeError, match="Request too large"):
        geotiff_download(None, None, "test", 250)


def test_geotiff_download_rejects_non_zip_payload(monkeypatch):
    monkeypatch.setattr("floodlab.gee.geotiff_download_url", lambda *_args: "https://example.test")
    monkeypatch.setattr(
        "floodlab.gee.requests.get",
        lambda *_args, **_kwargs: FakeResponse(b"not a zip"),
    )

    with pytest.raises(RuntimeError, match="invalid GeoTIFF ZIP"):
        geotiff_download(None, None, "test", 250)
