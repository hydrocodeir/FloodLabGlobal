"""FloodLab Global — evidence-aware flood screening dashboard."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from floodlab.config import SUSCEPTIBILITY_COLORS, SUSCEPTIBILITY_LABELS
from floodlab.gee import (
    admin1_units,
    admin2_units,
    administrative_geometry,
    analysis_coverage_issues,
    boundary_image,
    build_inundation,
    build_susceptibility,
    countries,
    exposure_summary,
    geotiff_download,
    grouped_area_km2,
    initialize_ee,
    map_view,
    mask_area_km2,
    sample_validation_points,
)
from floodlab.mapping import (
    ANALYSIS_BOUNDARY,
    CONTINUOUS_FSI,
    EVENT_INUNDATION,
    FLOOD_SUSCEPTIBILITY,
    HAND,
    POPULATION,
    VV_CHANGE,
    WEIGHT_SENSITIVITY,
    analysis_map,
)
from floodlab.science import FACTOR_KEYS, FACTOR_LABELS, ahp_eigenvector, build_reciprocal_matrix
from floodlab.validation import validate_inventory_frame, validation_metrics

APP_ROOT = Path(__file__).resolve().parent
CREDENTIAL_FILE = APP_ROOT / "ee-hydrocodeir.json"

SIDEBAR_HELP = {
    "country": """**What is the study country?**

The country defines the national boundary used to query the global **FAO GAUL 2015** dataset. Changing it automatically refreshes the first- and second-level administrative units.

**Why it matters:** all imagery, administrative units, and output statistics are filtered to this country. GAUL boundaries are from 2015 and may differ from current official boundaries or national positions.""",
    "analysis_extent": """**Sets the spatial scale of the analysis.**

- **Entire country:** a national overview; slow and resource-intensive for large countries.
- **Admin level 1:** a state, province, region, or equivalent unit.
- **Admin level 2:** a county, district, or equivalent unit; usually the fastest choice.

**Recommended:** begin with Admin level 2 to validate dates and parameters, then expand the analysis if necessary. Larger areas take longer and are more likely to reach Earth Engine limits.

The rainfall model requires the selected boundary to fall entirely within 50°S–50°N. Coverage is checked before analysis.""",
    "province": """**Selects a first-level FAO GAUL administrative unit.** Depending on the country, this may be a state, province, department, or region.

It defines the analysis boundary and filters the second-level list. Keep dates and weights unchanged when comparing regions.

**Note:** names and boundaries follow GAUL 2015 and may not reflect recent administrative changes.""",
    "county": """**Selects a second-level FAO GAUL administrative unit.** Depending on the country, this may be a county, district, municipality, or equivalent unit.

This is the smallest supported analysis unit and is usually the fastest and most reliable option for analysis, validation, and GeoTIFF downloads.

If an expected place is missing, verify the first-level unit. Naming differences may come from GAUL 2015.""",
    "optical_start": """**Start of the optical-image period** used for Sentinel-2 and Dynamic World.

These images provide NDVI and land-cover inputs. The start date must precede the end date.

**Recommended:** use at least several months, preferably including the growing season, to obtain enough clear observations. Very short periods may lack coverage; very long periods may mix land-cover changes. Use the same season when comparing regions.""",
    "optical_end": """**End of the optical-image period** used to build the Sentinel-2 composite and dominant Dynamic World class.

Earth Engine generally treats the end date as exclusive, so select the day after the last desired observation date.

**Recommended:** include several months to reduce cloud gaps. For event comparisons, choose a period representative of land cover around the event, not only the event days.""",
    "climate_years": """**Defines the CHIRPS rainfall-climatology period.** The model calculates the pixel-wise 95th percentile of wet-day rainfall as an extreme-rainfall factor.

**Range:** 1981–2025.  
**General recommendation:** 1991–2020, a stable 30-year climate normal.

A shorter period is more responsive to recent conditions but less stable. For climate-change studies, run two equal-length periods separately. Avoid incomplete final years.""",
    "river_threshold": """**Minimum upstream area used to define the MERIT Hydro drainage network, in km².**

- **25–75:** includes more minor channels; more detail and heavier processing.
- **100:** balanced default.
- **250–500:** focuses on major rivers and produces a sparser network.

This changes each pixel's distance to drainage and therefore its susceptibility score. Lower values can suit small or mountainous catchments; higher values suit regional screening. Validate the extracted network against trusted local river data.""",
    "analysis_scale": """**Pixel scale used for regional area summaries, in metres.**

- **90 m:** full scientific resolution, aligned with MERIT Hydro; slowest.
- **250 m:** recommended interactive default; much faster with modest aggregation.
- **500 m:** rapid screening of large regions; not suitable for local detail.

This setting affects numerical area summaries and sensitivity reductions. It does not create information finer than the source datasets. Use 250 or 500 m while tuning parameters, then rerun at 90 m for a final documented result.""",
    "weighting": """**Selects how the six susceptibility factors are weighted.**

- **Equal weights:** transparent and reproducible; the best baseline without local evidence.
- **AHP:** derives weights from 15 pairwise judgments; use only with documented expert or local evidence.

The AHP consistency ratio must be **CR < 0.10**. Record the source and rationale for every judgment.""",
    "sensitivity": """**Runs one-at-a-time weight sensitivity analysis.**

Each factor weight is changed by ±20%, all weights are renormalized, and the model reports where the final class changes.

This creates 12 additional classification scenarios and a large regional reduction. It is scientifically useful for robustness testing but can substantially increase runtime. Leave it off for exploratory runs and enable it for final documented results.""",
    "event_toggle": """**Enables Sentinel-1 event-inundation detection.**

The model compares pre-event and event radar images from a common pass and relative orbit. This is evidence of event-specific inundation and is distinct from terrain susceptibility.

Turn it off if you only need susceptibility or lack reliable event dates. Disabling it significantly reduces runtime.""",
    "pre_start": """**Start of the pre-event Sentinel-1 reference period.**

This period should represent normal, non-flooded conditions and include several observations without a previous flood or major seasonal transition.

A window of roughly 2–6 weeks is often useful, but adequacy depends on images from a common relative orbit.""",
    "pre_end": """**End of the pre-event reference period.**

It must follow the pre-event start and be no later than the event start. Avoid a long gap, because seasonal moisture or land-cover changes can be mistaken for flooding.

Keep the main rainfall and flood event outside the reference window.""",
    "event_start": """**Start of the Sentinel-1 flood-event window.**

Choose a date near the reported onset so at least one satellite acquisition captures peak or persistent inundation.

Use trusted reports, gauges, or emergency records. Uncertain timing can cause the satellite window to miss the event.""",
    "event_end": """**End of the Sentinel-1 flood-event window.**

A very short window may contain no common-orbit image; a very long window can mix persistent water or unrelated change into the composite.

One to three weeks after onset is often suitable, but use the actual event duration and acquisition cycle.""",
    "satellite_pass": """**Restricts the Sentinel-1 flight direction.**

- **DESCENDING:** descending orbit with one viewing geometry.
- **ASCENDING:** ascending orbit with a different viewing geometry.

Choose the pass with enough images in both periods. If no common orbit is found, try the other pass or widen both windows. Never compare opposite viewing geometries directly.""",
    "smoothing": """**Spatial median-filter radius for Sentinel-1, in metres.** It reduces radar speckle.

- **10–20 m:** preserves more detail but leaves more noise.
- **30 m:** balanced default.
- **40–60 m:** smoother large floodplains, but may remove narrow or small flooded patches.

Use lower values for urban flooding or narrow channels and higher values for broad floodplains. Validate against independent imagery or observations.""",
    "exposure": """**Estimates population within high-susceptibility or event-inundation areas** using GHSL 2025.

This adds regional reductions and increases runtime. The result is modeled spatial exposure—not a census count or complete risk estimate. It does not model vulnerability, water depth, or damage.

Enable it for population screening; disable it for a faster physical-only analysis.""",
    "run": """Runs the analysis with the current settings. Changing controls does not automatically recompute stored results.

**Fastest workflow:** begin with Admin level 2, equal weights, and optional diagnostics disabled. Then enable Sentinel-1, exposure, and weight sensitivity only when needed. Runtime depends on area, date ranges, and Earth Engine load.""",
}


def ahp_pair_help(first: str, second: str) -> str:
    return f"""**Compare {FACTOR_LABELS[first]} with {FACTOR_LABELS[second]}**

The value expresses the importance of the first criterion relative to the second:

- **1:** equal importance.
- **3, 5, 7, 9:** the first criterion is moderately, strongly, very strongly, or extremely more important.
- **1/3, 1/5, 1/7, 1/9:** the second criterion is more important by the corresponding intensity.

Use documented local evidence or expert judgment. After all 15 comparisons, the app accepts only matrices with **CR < 0.10**."""

st.set_page_config(
    page_title="FloodLab Global | Scientific Flood Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {--ink:#102a43;--muted:#627d98;--line:#d9e2ec;--navy:#071e33;--blue:#0b6bcb;--cyan:#12b5cb;}
    .stApp {direction:ltr;background:linear-gradient(180deg,#f4f8fb 0,#f8fafc 45%,#f4f7f9 100%);color:var(--ink);}
    section[data-testid="stSidebar"] {direction:ltr;}
    section[data-testid="stSidebar"] * {text-align:left;}
    .block-container {padding-top:1.25rem;max-width:1500px;}
    div[data-testid="stMetric"] {background:rgba(255,255,255,.92);border:1px solid #d9e2ec;border-radius:18px;
      padding:18px 19px;box-shadow:0 10px 28px rgba(16,42,67,.055);}
    div[data-testid="stMetricLabel"] {color:#627d98;letter-spacing:.01em;}
    div[data-testid="stMetricValue"] {color:#102a43;font-weight:750;}
    .hero {background:radial-gradient(circle at 85% 10%,rgba(18,181,203,.32),transparent 26%),
      linear-gradient(130deg,#071e33 0%,#0a3859 62%,#075b72 100%);color:white;padding:34px 38px;border-radius:26px;
      margin-bottom:20px;position:relative;overflow:hidden;box-shadow:0 18px 45px rgba(7,30,51,.16);}
    .hero-intro {min-height:calc(100vh - 3.5rem);display:flex;align-items:center;}
    .hero-intro .hero-grid {width:100%;}
    .hero-grid {display:grid;grid-template-columns:1fr auto;gap:24px;align-items:end;}
    .hero-kicker {font-size:12px;letter-spacing:.16em;color:#7ddce8;font-weight:750;text-transform:uppercase;}
    .hero h1 {font-size:40px;line-height:1.08;margin:9px 0 10px;font-weight:800;letter-spacing:-.035em;}
    .hero p {margin:0;color:#cfe3ef;max-width:820px;line-height:1.7;font-size:15px;}
    .hero-badge {border:1px solid rgba(255,255,255,.2);background:rgba(255,255,255,.08);padding:10px 14px;
      border-radius:999px;font-size:12px;color:#d8f5f7;white-space:nowrap;backdrop-filter:blur(8px);}
    .results-header {display:flex;align-items:center;justify-content:space-between;gap:18px;background:#071e33;
      color:white;padding:10px 16px;border-radius:13px;margin-bottom:10px;box-shadow:0 8px 22px rgba(7,30,51,.12);}
    .results-header strong {font-size:15px;letter-spacing:-.01em;}
    .results-header span {color:#a9c8da;font-size:12px;white-space:nowrap;}
    .science-note {background:#fff;border-left:4px solid #12b5cb;padding:15px 18px;border-radius:12px;color:#486581;
      margin:9px 0 18px;box-shadow:0 6px 20px rgba(16,42,67,.04);}
    .method-card {background:rgba(255,255,255,.94);border:1px solid #d9e2ec;border-radius:18px;padding:21px;height:100%;
      box-shadow:0 8px 24px rgba(16,42,67,.045);}
    .method-card .num {font-size:12px;color:#0b6bcb;font-weight:800;letter-spacing:.1em;}
    .method-card h4 {margin:7px 0 8px;color:#102a43;font-size:18px;}
    .method-card p {color:#627d98;line-height:1.65;font-size:14px;margin:0;}
    .stTabs [data-baseweb="tab-list"] {gap:7px;background:transparent;}
    .stTabs [data-baseweb="tab"] {background:#fff;border-radius:11px;padding:9px 17px;border:1px solid #d9e2ec;}
    .stTabs [aria-selected="true"] {background:#e7f4ff;border-color:#84c5f4;color:#035388;}
    div[data-testid="stDataFrame"] {direction:ltr;}
    .source-pill {display:inline-block;background:#e7f4ff;color:#035388;border:1px solid #b6e0fe;border-radius:999px;
      padding:5px 10px;font-size:12px;font-weight:600;margin-right:6px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def connect_earth_engine() -> str:
    if CREDENTIAL_FILE.is_file():
        return initialize_ee(credential_path=CREDENTIAL_FILE)

    try:
        secrets = st.secrets.to_dict()
    except FileNotFoundError:
        secrets = None
    return initialize_ee(secrets, credential_path=CREDENTIAL_FILE)


@st.cache_data(ttl=86_400, show_spinner=False)
def cached_countries() -> list[str]:
    return countries()


@st.cache_data(ttl=86_400, max_entries=300, show_spinner=False)
def cached_admin1(country: str) -> list[str]:
    return admin1_units(country)


@st.cache_data(ttl=86_400, max_entries=512, show_spinner=False)
def cached_admin2(country: str, admin1: str) -> list[str]:
    return admin2_units(country, admin1)


def format_number(value: float) -> str:
    return f"{value:,.0f}"


def safe_name(value: str) -> str:
    return "_".join(value.lower().replace("/", " ").split())


def render_intro_header(container) -> None:
    container.markdown(
        """
    <div class="hero hero-intro">
      <div class="hero-grid">
        <div>
          <div class="hero-kicker">Global • Earth observation • Decision support</div>
          <h1>Flood intelligence,<br>with the evidence visible.</h1>
          <p>Explore terrain susceptibility, event-scale Sentinel-1 inundation and population exposure
          across worldwide national and subnational boundaries—without conflating susceptibility,
          hazard and risk.</p>
        </div>
      </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_results_header(
    container,
    region_label: str,
) -> None:
    container.markdown(
        f"""
        <div class="results-header">
          <strong>FloodLab Global · {region_label}</strong>
          <span>Scientific screening · results workspace</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


header_slot = st.empty()
existing_analysis = st.session_state.get("analysis")
if not existing_analysis:
    render_intro_header(header_slot)
else:
    render_results_header(header_slot, existing_analysis["region_label"])

try:
    auth_mode = connect_earth_engine()
except Exception as exc:
    st.error("Google Earth Engine authentication failed.")
    st.code(
        "Expected credential: ./ee-hydrocodeir.json\n"
        "The service account must be registered for Earth Engine and its project must have the API enabled."
    )
    with st.expander("Technical details"):
        st.exception(exc)
    st.stop()


with st.sidebar:
    st.markdown("## ◈ FloodLab Global")
    st.caption("Scientific flood screening workspace")
    st.divider()

    st.markdown("### Study area")
    all_countries = cached_countries()
    if not all_countries:
        st.error("No countries were found in the FAO GAUL country layer.")
        st.stop()
    default_country = next(
        (index for index, name in enumerate(all_countries) if "iran" in name.lower()),
        0,
    )
    country = st.selectbox(
        "Country",
        all_countries,
        index=default_country,
        help=SIDEBAR_HELP["country"],
    )
    region_level = st.segmented_control(
        "Analysis extent",
        ["Entire country", "Admin level 1", "Admin level 2"],
        default="Admin level 2",
        help=SIDEBAR_HELP["analysis_extent"],
        width="stretch",
    )
    admin1 = None
    admin2 = None
    region_ready = True
    if region_level != "Entire country":
        admin1_options = cached_admin1(country)
        if admin1_options:
            admin1 = st.selectbox(
                "State / province",
                admin1_options,
                help=SIDEBAR_HELP["province"],
            )
        else:
            region_ready = False
            st.warning("GAUL has no first-level units for this country. Choose Entire country.")
    if region_level == "Admin level 2" and admin1:
        admin2_options = cached_admin2(country, admin1)
        if admin2_options:
            admin2 = st.selectbox(
                "County / district",
                admin2_options,
                help=SIDEBAR_HELP["county"],
            )
        else:
            region_ready = False
            st.warning("GAUL has no second-level units here. Choose Admin level 1.")

    st.divider()
    st.markdown("### Susceptibility model")
    optical_start = st.date_input(
        "Land-cover period · start",
        dt.date(2024, 4, 1),
        help=SIDEBAR_HELP["optical_start"],
    )
    optical_end = st.date_input(
        "Land-cover period · end",
        dt.date(2024, 10, 1),
        help=SIDEBAR_HELP["optical_end"],
    )
    climate_years = st.slider(
        "CHIRPS climate baseline",
        1981,
        2025,
        (1991, 2020),
        help=SIDEBAR_HELP["climate_years"],
    )
    river_threshold = st.slider(
        "Drainage threshold (upstream km²)",
        25,
        500,
        100,
        25,
        help=SIDEBAR_HELP["river_threshold"],
    )
    analysis_scale = st.select_slider(
        "Summary resolution (m)",
        options=[90, 250, 500],
        value=250,
        help=SIDEBAR_HELP["analysis_scale"],
    )

    st.markdown("#### Criterion weights")
    weighting = st.radio(
        "Weighting method",
        ["Equal weights · baseline", "AHP · pairwise judgments"],
        help=SIDEBAR_HELP["weighting"],
    )
    run_sensitivity = st.toggle(
        "Run weight sensitivity analysis",
        value=False,
        help=SIDEBAR_HELP["sensitivity"],
    )
    judgments: list[float] = []
    if weighting.startswith("AHP"):
        scale_options = [1 / 9, 1 / 7, 1 / 5, 1 / 3, 1, 3, 5, 7, 9]
        scale_names = {
            1 / 9: "1/9 · second is extremely stronger",
            1 / 7: "1/7",
            1 / 5: "1/5",
            1 / 3: "1/3",
            1: "1 · equal importance",
            3: "3",
            5: "5",
            7: "7",
            9: "9 · first is extremely stronger",
        }
        with st.expander("15 pairwise judgments"):
            st.caption("Choose the importance of the first criterion relative to the second.")
            for index, first in enumerate(FACTOR_KEYS):
                for second in FACTOR_KEYS[index + 1 :]:
                    judgments.append(
                        st.selectbox(
                            f"{FACTOR_LABELS[first]} ↔ {FACTOR_LABELS[second]}",
                            scale_options,
                            index=4,
                            format_func=lambda x, names=scale_names: names[x],
                            key=f"ahp_{first}_{second}",
                            help=ahp_pair_help(first, second),
                        )
                    )

    st.divider()
    st.markdown("### Event inundation")
    run_event = st.toggle(
        "Run Sentinel-1 change detection",
        value=False,
        help=SIDEBAR_HELP["event_toggle"],
    )
    pre_start = st.date_input(
        "Pre-event · start",
        dt.date(2024, 6, 15),
        disabled=not run_event,
        help=SIDEBAR_HELP["pre_start"],
    )
    pre_end = st.date_input(
        "Pre-event · end",
        dt.date(2024, 7, 15),
        disabled=not run_event,
        help=SIDEBAR_HELP["pre_end"],
    )
    event_start = st.date_input(
        "Event · start",
        dt.date(2024, 7, 20),
        disabled=not run_event,
        help=SIDEBAR_HELP["event_start"],
    )
    event_end = st.date_input(
        "Event · end",
        dt.date(2024, 8, 5),
        disabled=not run_event,
        help=SIDEBAR_HELP["event_end"],
    )
    pass_label = st.selectbox(
        "Satellite pass",
        ["DESCENDING", "ASCENDING"],
        disabled=not run_event,
        help=SIDEBAR_HELP["satellite_pass"],
    )
    smoothing = st.slider(
        "Median-filter radius (m)",
        10,
        60,
        30,
        10,
        disabled=not run_event,
        help=SIDEBAR_HELP["smoothing"],
    )
    include_exposure = st.toggle(
        "Estimate population exposure",
        value=False,
        help=SIDEBAR_HELP["exposure"],
    )
    run_analysis = st.button(
        "Run scientific analysis",
        type="primary",
        width="stretch",
        help=SIDEBAR_HELP["run"],
        disabled=not region_ready,
    )
    st.caption(f"Earth Engine auth · {auth_mode}")


if weighting.startswith("AHP"):
    matrix = build_reciprocal_matrix(judgments, len(FACTOR_KEYS))
    ahp = ahp_eigenvector(matrix)
    weights = dict(zip(FACTOR_KEYS, ahp.weights, strict=True))
else:
    ahp = None
    weights = {key: 1 / len(FACTOR_KEYS) for key in FACTOR_KEYS}


if run_analysis:
    errors = []
    if optical_start >= optical_end:
        errors.append("The land-cover start date must precede its end date.")
    if run_event and not (pre_start < pre_end <= event_start < event_end):
        errors.append("Sentinel-1 periods must be valid, non-overlapping and ordered pre-event → event.")
    if ahp and ahp.consistency_ratio >= 0.10:
        errors.append(
            f"AHP consistency ratio is {ahp.consistency_ratio:.3f}; it must be below 0.10."
        )
    if errors:
        for error in errors:
            st.error(error)
    else:
        region_label = " · ".join(value for value in (admin2, admin1, country) if value)
        render_results_header(header_slot, region_label)
        status = None
        try:
            status = st.status("Running server-side geospatial analysis…", expanded=True)
            status.write("01 · Resolving the FAO GAUL boundary and processing buffer")
            admin_geometry, processing_geometry = administrative_geometry(country, admin1, admin2)
            center, bounds = map_view(admin_geometry)
            coverage_issues = analysis_coverage_issues(bounds)
            if coverage_issues:
                raise ValueError(" ".join(coverage_issues))
            status.write("02 · Verifying global input coverage")
            status.write("03 · Building hydromorphometric factors and susceptibility index")
            susceptibility = build_susceptibility(
                admin_geometry,
                processing_geometry,
                optical_start,
                optical_end,
                climate_years[0],
                climate_years[1],
                weights,
                river_threshold,
                run_sensitivity,
            )
            class_areas = grouped_area_km2(
                susceptibility["classes"],
                admin_geometry,
                scale=analysis_scale,
            )
            sensitivity_area = None
            if susceptibility["sensitivity_range"] is not None:
                status.write("04 · Summarizing weight-sensitivity diagnostics")
                sensitivity_area = mask_area_km2(
                    susceptibility["sensitivity_range"],
                    admin_geometry,
                    scale=analysis_scale,
                )
            inundation = None
            if run_event:
                status.write("05 · Matching Sentinel-1 orbit geometry and detecting change")
                inundation = build_inundation(
                    admin_geometry,
                    processing_geometry,
                    pre_start,
                    pre_end,
                    event_start,
                    event_end,
                    pass_label,
                    smoothing,
                )
            exposure = None
            if include_exposure:
                status.write("06 · Overlaying the GHSL 2025 population projection")
                exposure = exposure_summary(
                    susceptibility["classes"],
                    inundation["flood"] if inundation else None,
                    admin_geometry,
                )
            st.session_state["analysis"] = {
                "id": dt.datetime.now(dt.UTC).isoformat(),
                "region_label": region_label,
                "country": country,
                "geometry": admin_geometry,
                "susceptibility": susceptibility,
                "class_areas": class_areas,
                "sensitivity_area": sensitivity_area,
                "inundation": inundation,
                "exposure": exposure,
                "center": center,
                "bounds": bounds,
                "weights": weights,
                "cr": ahp.consistency_ratio if ahp else 0.0,
                "weighting": weighting,
                "parameters": {
                    "optical_period": f"{optical_start} to {optical_end}",
                    "climate_period": f"{climate_years[0]}–{climate_years[1]}",
                    "river_threshold": river_threshold,
                    "analysis_scale": analysis_scale,
                },
            }
            st.session_state.pop("geotiff_download", None)
            st.session_state.pop("map_cache", None)
            status.update(label="Analysis complete", state="complete", expanded=False)
        except Exception as exc:
            if status is not None:
                status.update(label="Analysis stopped", state="error", expanded=False)
            if isinstance(exc, ValueError):
                st.error(str(exc))
            else:
                st.error("The analysis did not complete. Check data coverage and Earth Engine access.")
                with st.expander("Technical details"):
                    st.exception(exc)


analysis = st.session_state.get("analysis")
if not analysis:
    st.markdown(
        """
        <div class="science-note"><b>Product definition.</b> FloodLab does not claim to be a hydraulic
        simulation or a flood-probability model. It separately reports terrain susceptibility,
        SAR-observed event inundation and population exposure. Without vulnerability data, the result
        is deliberately not labeled “risk”.</div>
        """,
        unsafe_allow_html=True,
    )
    cards = [
        ("01 · TERRAIN", "Susceptibility", "HAND, drainage distance, slope, extreme rainfall, land cover and NDVI on a fixed reproducible scale."),
        ("02 · EVENT", "Inundation", "Same-pass, same-orbit Sentinel-1 pre/event change with adaptive thresholds and terrain constraints."),
        ("03 · EVIDENCE", "Validation", "Threshold sensitivity, full provenance and held-out inventory validation with ROC–AUC and bootstrap CI."),
    ]
    for column, card in zip(st.columns(3), cards, strict=True):
        with column:
            column.markdown(
                f'<div class="method-card"><div class="num">{card[0]}</div><h4>{card[1]}</h4>'
                f'<p>{card[2]}</p></div>',
                unsafe_allow_html=True,
            )
    st.stop()


sus = analysis["susceptibility"]
event = analysis["inundation"]
exposure = analysis["exposure"]
total_land = sum(analysis["class_areas"].values())
high_area = analysis["class_areas"][4] + analysis["class_areas"][5]

with st.container(key="results_navigation"):
    results_view = st.segmented_control(
        "Results view",
        ["Overview", "Interactive map", "Validation", "Data & exports", "Method & provenance"],
        default="Overview",
        key="results_view",
        label_visibility="collapsed",
        width="stretch",
    )

if results_view != "Interactive map":
    st.markdown(f"### {analysis['region_label']} · analysis snapshot")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Analyzed land", f"{total_land:,.1f} km²")
    m2.metric(
        "High + very high",
        f"{high_area:,.1f} km²",
        f"{100 * high_area / total_land:.1f}% of analyzed land" if total_land else None,
    )
    if event:
        m3.metric("Central inundation estimate", f"{event['areas']['central']:,.1f} km²")
        m4.metric(
            "Threshold-sensitivity range",
            f"{event['areas']['conservative']:,.1f}–{event['areas']['liberal']:,.1f} km²",
        )
    else:
        m3.metric("Event module", "Not run")
        m4.metric("AHP consistency ratio", f"{analysis['cr']:.3f}")

if results_view == "Overview":
    left, right = st.columns([1.35, 1])
    area_frame = pd.DataFrame(
        {
            "Class": SUSCEPTIBILITY_LABELS,
            "Area (km²)": [analysis["class_areas"][index] for index in range(1, 6)],
        }
    )
    with left:
        figure = px.bar(
            area_frame,
            x="Class",
            y="Area (km²)",
            color="Class",
            color_discrete_sequence=SUSCEPTIBILITY_COLORS,
            title="Susceptibility class distribution",
        )
        figure.update_layout(showlegend=False, font_family="Inter", plot_bgcolor="white")
        st.plotly_chart(figure, width="stretch")
    with right:
        weight_frame = pd.DataFrame(
            {
                "Factor": [FACTOR_LABELS[key] for key in FACTOR_KEYS],
                "Weight": [analysis["weights"][key] for key in FACTOR_KEYS],
            }
        ).sort_values("Weight")
        weight_figure = px.bar(
            weight_frame,
            x="Weight",
            y="Factor",
            orientation="h",
            title="Criterion weights",
        )
        weight_figure.update_traces(marker_color="#0b6bcb")
        weight_figure.update_layout(font_family="Inter", plot_bgcolor="white")
        st.plotly_chart(weight_figure, width="stretch")

    if analysis["sensitivity_area"] is not None:
        sensitivity_pct = 100 * analysis["sensitivity_area"] / total_land if total_land else 0
        st.info(
            f"One-at-a-time ±20% weight perturbation changes the class of "
            f"{analysis['sensitivity_area']:,.1f} km² ({sensitivity_pct:.1f}%). "
            "This is a sensitivity diagnostic—not a probability or confidence interval."
        )
    else:
        st.caption(
            "Weight sensitivity was skipped for this fast run. Enable it in the sidebar "
            "for final robustness reporting."
        )

    if exposure:
        st.markdown("#### Population exposure · not risk")
        e1, e2 = st.columns(2)
        e1.metric(
            "Population in high / very-high susceptibility",
            format_number(exposure["population_high_susceptibility"]),
            help="GHSL 2025 projection at 100 m; not an exact headcount or vulnerability measure.",
        )
        if event:
            e2.metric(
                "Population within event inundation",
                format_number(exposure.get("population_event_inundation", 0)),
            )
        st.caption("Source: GHSL P2023A · 2025 projection · 100 m residential population grid")

if results_view == "Interactive map":
    available_layers = [FLOOD_SUSCEPTIBILITY, CONTINUOUS_FSI, HAND]
    if sus["sensitivity_range"] is not None:
        available_layers.append(WEIGHT_SENSITIVITY)
    if event:
        available_layers.extend([EVENT_INUNDATION, VV_CHANGE])
    if exposure:
        available_layers.append(POPULATION)
    available_layers.append(ANALYSIS_BOUNDARY)
    map_cache = st.session_state.setdefault("map_cache", {})
    map_key = analysis["id"]
    if map_key not in map_cache:
        with st.spinner("Preparing Earth Engine map layers…"):
            flood_map = analysis_map(
                analysis["center"],
                analysis["bounds"],
                boundary_image(analysis["geometry"]),
                sus,
                event,
                exposure,
                SUSCEPTIBILITY_LABELS,
                SUSCEPTIBILITY_COLORS,
                layers=available_layers,
            )
        map_cache.clear()
        map_cache[map_key] = flood_map
    else:
        flood_map = map_cache[map_key]
    st_folium(
        flood_map,
        key=f"analysis-map-{analysis['id']}",
        use_container_width=True,
        height=600,
        returned_objects=[],
        wrap_longitude=True,
    )
    st.caption(
        "Use the layer control inside the map to inspect each surface. Statistics are clipped to "
        "the selected FAO GAUL boundary; the 5 km buffer is used for processing only."
    )

if results_view == "Validation":
    st.markdown("#### Validate against an independent flood inventory")
    st.write(
        "Upload a CSV with `longitude`, `latitude`, and `observed`; observed must be 0 (non-event) or 1 (event)."
    )
    st.warning(
        "Points used to tune weights or thresholds must not be reused here. Spatial and temporal "
        "independence of the inventory remains the researcher's responsibility."
    )
    template = "longitude,latitude,observed\n51.40,35.70,1\n51.55,35.65,0\n"
    st.download_button("Download CSV template", template, "flood_inventory_template.csv", "text/csv")
    inventory_file = st.file_uploader("Independent inventory", type=["csv"], key="inventory")
    if inventory_file and st.button("Calculate validation metrics"):
        try:
            inventory = validate_inventory_frame(pd.read_csv(inventory_file))
            sampled_records = sample_validation_points(sus["fsi"], inventory.to_dict("records"))
            sampled = pd.DataFrame(sampled_records)
            metrics = validation_metrics(sampled)
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("ROC–AUC", f"{metrics['auc']:.3f}")
            v2.metric("95% bootstrap CI", f"{metrics['auc_ci'][0]:.3f}–{metrics['auc_ci'][1]:.3f}")
            v3.metric("F1 · FSI ≥ 3.4", f"{metrics['f1']:.3f}")
            v4.metric("Recall", f"{metrics['recall']:.3f}")
            roc_figure = px.line(metrics["roc"], x="fpr", y="tpr", title="ROC curve")
            roc_figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dash")
            roc_figure.update_layout(
                font_family="Inter", xaxis_title="False-positive rate", yaxis_title="True-positive rate"
            )
            st.plotly_chart(roc_figure, width="stretch")
            confusion = pd.DataFrame(
                metrics["confusion"],
                index=["Observed 0", "Observed 1"],
                columns=["Predicted 0", "Predicted 1"],
            )
            st.dataframe(confusion, width="stretch")
            if len(sampled) < len(inventory):
                st.info(f"{len(inventory) - len(sampled)} points were removed because raster data were missing.")
        except Exception as exc:
            st.error(str(exc))

if results_view == "Data & exports":
    st.markdown("#### Reproducible outputs")
    st.caption(
        "Downloads are generated through the authenticated Earth Engine session and clipped to the selected boundary."
    )
    summary_rows = [
        {"metric": f"susceptibility_area_class_{index}_km2", "value": analysis["class_areas"][index]}
        for index in range(1, 6)
    ]
    if event:
        summary_rows.extend(
            {"metric": f"inundation_{name}_km2", "value": value}
            for name, value in event["areas"].items()
        )
    if exposure:
        summary_rows.extend(
            [
                {
                    "metric": "population_high_susceptibility_ghsl_2025",
                    "value": exposure["population_high_susceptibility"],
                },
                {
                    "metric": "population_event_inundation_ghsl_2025",
                    "value": exposure.get("population_event_inundation", "not_run"),
                },
            ]
        )
    summary_csv = pd.DataFrame(summary_rows).to_csv(index=False)
    st.download_button(
        "Download summary CSV",
        summary_csv,
        f"floodlab_{safe_name(analysis['region_label'])}_summary.csv",
        "text/csv",
    )

    products = {
        "Continuous susceptibility index (FSI)": sus["fsi"],
        "Susceptibility classes": sus["classes"],
    }
    if sus["sensitivity_range"] is not None:
        products["Weight-sensitivity class range"] = sus["sensitivity_range"]
    if event:
        products["Event inundation mask"] = event["flood"]
        products["Sentinel-1 VV change"] = event["change"]
    if exposure:
        products["GHSL 2025 population projection"] = exposure["population_image"]
    product_name = st.selectbox("Raster product", list(products))
    export_scale = st.select_slider("GeoTIFF pixel size", options=[30, 90, 250, 500, 1000], value=250)
    estimated_pixels = total_land * 1_000_000 / export_scale**2
    st.caption(
        f"Approximate land pixels: {estimated_pixels:,.0f}. Earth Engine direct downloads are limited "
        "to 32 MB and a maximum grid dimension of 10,000 pixels."
    )
    download_name = (
        f"floodlab_{safe_name(analysis['region_label'])}_{safe_name(product_name)}"
    )
    download_key = (analysis["id"], product_name, export_scale)
    if st.button("Prepare GeoTIFF download"):
        if estimated_pixels > 8_000_000:
            st.error(
                "This request is too large for a direct download. Increase the pixel size or select "
                "a smaller administrative unit."
            )
        else:
            try:
                with st.spinner("Generating and retrieving the GeoTIFF from Earth Engine…"):
                    download_data = geotiff_download(
                        products[product_name],
                        analysis["geometry"],
                        download_name,
                        export_scale,
                    )
                st.session_state["geotiff_download"] = {
                    "key": download_key,
                    "data": download_data,
                    "file_name": f"{download_name}.zip",
                }
                st.success(f"GeoTIFF ready · {len(download_data) / 1_048_576:.1f} MB")
            except Exception as exc:
                st.error(f"Earth Engine could not prepare this download: {exc}")
    prepared_download = st.session_state.get("geotiff_download")
    if prepared_download and prepared_download["key"] == download_key:
        st.download_button(
            "Download ZIP GeoTIFF",
            data=prepared_download["data"],
            file_name=prepared_download["file_name"],
            mime="application/zip",
            key="download-geotiff",
            on_click="ignore",
            type="primary",
        )

if results_view == "Method & provenance":
    st.markdown("#### Run provenance")
    metadata = {
        "Region": analysis["region_label"],
        "Boundary source": "FAO GAUL 2015",
        "Weighting": analysis["weighting"],
        "AHP consistency ratio": analysis["cr"],
        "Optical period": analysis["parameters"]["optical_period"],
        "Climate period": analysis["parameters"]["climate_period"],
        "Drainage threshold (upstream km²)": analysis["parameters"]["river_threshold"],
        "Summary resolution (m)": analysis["parameters"]["analysis_scale"],
        "Sentinel-2 images": sus["counts"]["sentinel2"],
        "Dynamic World images": sus["counts"]["dynamic_world"],
        "Population source": "GHSL P2023A · 2025 projection" if exposure else "Not run",
    }
    if event:
        metadata.update(
            {
                "Sentinel-1 pass": event["pass"],
                "Relative orbit": event["track"],
                "Pre/event image count": f"{event['counts']['pre']} / {event['counts']['event']}",
                "VV-change threshold (dB)": round(event["thresholds"]["change_db"], 2),
                "Event-VV threshold (dB)": round(event["thresholds"]["event_vv_db"], 2),
            }
        )
    st.dataframe(
        pd.DataFrame(metadata.items(), columns=["Parameter", "Value"]),
        width="stretch",
        hide_index=True,
    )
    st.markdown(
        """
        #### Scientific safeguards

        - HAND and an explicit MERIT Hydro drainage distance replace the invalid NDWI/river-distance substitution.
        - CHIRPS wet-day P95 represents an extreme-rainfall climatology rather than mean annual rainfall.
        - Cloud Score+ and Dynamic World top-class confidence masks control optical input quality.
        - Fixed FSI boundaries support comparison between runs; they are not recalculated from local min/max.
        - Sentinel-1 uses pre/event composites from one pass and one relative orbit, adaptive Otsu thresholds,
          a slope constraint and a near-permanent-water mask.
        - The map reports one-at-a-time weight sensitivity and ±1 dB event-threshold sensitivity.

        #### Limits that interface design cannot remove

        This screening product does not replace a calibrated rainfall–runoff or hydraulic depth/velocity model.
        C-band SAR can miss inundation under dense vegetation or complex urban scattering. CHIRPS is approximately
        5.6 km, HAND approximately 90 m, and GHSL 2025 is a modeled population projection. Without an independent
        local flood inventory, the output is not validated for operational decision-making.
        """
    )
    st.caption("See METHODS.md for equations, thresholds, licensing and the full reproducibility protocol.")
