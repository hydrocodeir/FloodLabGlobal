from floodlab.gee import analysis_coverage_issues


def test_supported_midlatitude_bounds_have_no_coverage_issues():
    assert analysis_coverage_issues([[24.0, 44.0], [40.0, 64.0]]) == []


def test_boundary_north_of_chirps_is_rejected():
    issues = analysis_coverage_issues([[45.0, -140.0], [70.0, -50.0]])

    assert len(issues) == 1
    assert "50°S–50°N" in issues[0]


def test_boundary_south_of_chirps_is_rejected():
    issues = analysis_coverage_issues([[-56.0, -76.0], [-17.0, -66.0]])

    assert len(issues) == 1
