import pandas as pd
import pytest

from floodlab.validation import validate_inventory_frame, validation_metrics


def test_inventory_validation_filters_invalid_coordinates():
    frame = pd.DataFrame(
        {
            "longitude": list(range(20)) + [500],
            "latitude": [35] * 21,
            "observed": [0, 1] * 10 + [1],
        }
    )
    clean = validate_inventory_frame(frame)
    assert len(clean) == 20


def test_validation_metrics_perfect_ranking():
    sampled = pd.DataFrame(
        {
            "observed": [0] * 10 + [1] * 10,
            "fsi": [1.2] * 10 + [4.6] * 10,
        }
    )
    result = validation_metrics(sampled)
    assert result["auc"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(1.0)
    assert result["confusion"].tolist() == [[10, 0], [0, 10]]
