import re
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def test_global_dashboard_renders_with_cascading_region_selector():
    with (
        patch("floodlab.gee.initialize_ee", return_value="ee-hydrocodeir.json"),
        patch(
            "floodlab.gee.countries",
            return_value=["France", "Iran (Islamic Republic of)", "Japan"],
        ),
        patch(
            "floodlab.gee.admin1_units",
            return_value=["First region", "Second region"],
        ) as admin1_mock,
        patch("floodlab.gee.admin2_units", return_value=["Tehran County", "Ray County"]),
    ):
        app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=20).run()
        app = app.selectbox[0].select("France").run()

    admin1_mock.assert_any_call("France")

    assert not app.exception
    assert any("FloodLab Global" in element.value for element in app.markdown)
    assert app.selectbox[0].label == "Country"
    assert app.selectbox[0].options == ["France", "Iran (Islamic Republic of)", "Japan"]
    assert app.selectbox[0].value == "France"
    assert app.selectbox[1].label == "State / province"
    assert app.selectbox[2].label == "County / district"
    assert app.button[0].label == "Run scientific analysis"
    assert any("Susceptibility" in element.value for element in app.markdown)
    assert [toggle.value for toggle in app.toggle] == [False, False, False]
    assert app.select_slider[0].label == "Summary resolution (m)"
    assert app.select_slider[0].value == 250
    app_source = Path(__file__).parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert not re.search(r"[\u0600-\u06ff]", app_source)

    sidebar_widgets = [
        *app.text_input,
        *app.segmented_control,
        *app.selectbox,
        *app.date_input,
        *app.slider,
        *app.select_slider,
        *app.radio,
        *app.toggle,
        *app.button,
    ]
    assert all(widget.help for widget in sidebar_widgets)
