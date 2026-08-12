from floodlab.mapping import (
    ANALYSIS_BOUNDARY,
    CONTINUOUS_FSI,
    analysis_map,
)


class FakeTileFetcher:
    url_format = "https://example.test/{z}/{x}/{y}"


class FakeImage:
    def __init__(self, name: str, calls: list[str]):
        self.name = name
        self.calls = calls

    def getMapId(self, _visualization):
        self.calls.append(self.name)
        return {"tile_fetcher": FakeTileFetcher()}


def test_map_requests_only_the_default_susceptibility_layer():
    calls: list[str] = []
    susceptibility = {
        "classes": FakeImage("classes", calls),
        "fsi": FakeImage("fsi", calls),
        "sensitivity_range": None,
    }

    analysis_map(
        [35.7, 51.4],
        [[35.0, 50.5], [36.0, 52.0]],
        FakeImage("boundary", calls),
        susceptibility,
        None,
        None,
        ["Very low", "Low", "Moderate", "High", "Very high"],
        ["#2166ac", "#67a9cf", "#ffffbf", "#ef8a62", "#b2182b"],
    )

    assert calls == ["classes"]


def test_map_requests_extra_layers_only_when_selected():
    calls: list[str] = []
    susceptibility = {
        "classes": FakeImage("classes", calls),
        "fsi": FakeImage("fsi", calls),
        "sensitivity_range": None,
    }

    analysis_map(
        [35.7, 51.4],
        [[35.0, 50.5], [36.0, 52.0]],
        FakeImage("boundary", calls),
        susceptibility,
        None,
        None,
        ["Very low", "Low", "Moderate", "High", "Very high"],
        ["#2166ac", "#67a9cf", "#ffffbf", "#ef8a62", "#b2182b"],
        layers=[CONTINUOUS_FSI, ANALYSIS_BOUNDARY],
    )

    assert calls == ["fsi", "boundary"]
