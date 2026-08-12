import pytest

from floodlab.gee import _normalize_orbit_histogram


def test_orbit_histogram_accepts_decimal_string_keys():
    assert _normalize_orbit_histogram({"64.0": 3, "117": 2.0}) == {64: 3, 117: 2}


def test_orbit_histogram_merges_equivalent_key_formats():
    assert _normalize_orbit_histogram({"64": 2, "64.0": 3}) == {64: 5}


@pytest.mark.parametrize("invalid_track", ["64.5", "not-a-track", float("inf"), -1, 0])
def test_orbit_histogram_rejects_invalid_tracks(invalid_track):
    with pytest.raises(ValueError, match="invalid"):
        _normalize_orbit_histogram({invalid_track: 1})
