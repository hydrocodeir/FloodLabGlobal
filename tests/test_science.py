import numpy as np
import pytest

from floodlab.science import ahp_eigenvector, build_reciprocal_matrix, clamp, otsu_threshold


def test_equal_ahp_has_equal_weights_and_zero_cr():
    matrix = build_reciprocal_matrix([1.0] * 15, 6)
    result = ahp_eigenvector(matrix)
    assert np.allclose(result.weights, np.repeat(1 / 6, 6))
    assert result.consistency_ratio == pytest.approx(0.0, abs=1e-12)


def test_ahp_recovers_consistent_ratio_weights():
    expected = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
    matrix = expected[:, None] / expected[None, :]
    result = ahp_eigenvector(matrix)
    assert np.allclose(result.weights, expected)
    assert result.consistency_ratio == pytest.approx(0.0, abs=1e-12)


def test_rejects_non_reciprocal_ahp_matrix():
    with pytest.raises(ValueError, match="reciprocal"):
        ahp_eigenvector([[1, 2, 3], [0.5, 1, 2], [0.5, 0.5, 1]])


def test_otsu_separates_two_modes():
    counts = [20, 35, 15, 0, 0, 10, 40, 25]
    means = [-4, -3, -2, -1, 0, 1, 2, 3]
    threshold = otsu_threshold(counts, means)
    assert -2 <= threshold <= 1


def test_clamp():
    assert clamp(-4, 1, 8) == 1
    assert clamp(9, 1, 8) == 8
    assert clamp(3, 1, 8) == 3
