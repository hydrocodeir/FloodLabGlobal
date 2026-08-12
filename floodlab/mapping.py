"""Interactive Folium rendering for Earth Engine layers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import ee
import folium
from folium.plugins import Fullscreen

FLOOD_SUSCEPTIBILITY = "Flood susceptibility"
CONTINUOUS_FSI = "Continuous FSI"
WEIGHT_SENSITIVITY = "Weight-sensitivity class range"
HAND = "HAND (m)"
VV_CHANGE = "VV change (dB)"
EVENT_INUNDATION = "Event inundation"
POPULATION = "GHSL 2025 population (log10)"
ANALYSIS_BOUNDARY = "Analysis boundary"


def add_ee_layer(
    map_object: folium.Map,
    image: ee.Image,
    vis: dict[str, Any],
    name: str,
    shown: bool = True,
    opacity: float = 0.82,
) -> None:
    map_id = image.getMapId(vis)
    folium.TileLayer(
        tiles=map_id["tile_fetcher"].url_format,
        attr="Google Earth Engine",
        name=name,
        overlay=True,
        control=True,
        show=shown,
        opacity=opacity,
    ).add_to(map_object)


def add_categorical_legend(
    map_object: folium.Map, title: str, labels: Sequence[str], colors: Sequence[str]
) -> None:
    rows = "".join(
        f'<div style="display:flex;align-items:center;gap:7px;margin:4px 0">'
        f'<i style="width:14px;height:14px;background:{color};border-radius:3px;display:inline-block"></i>'
        f'<span>{label}</span></div>'
        for label, color in zip(labels, colors, strict=True)
    )
    html = f"""
    <div dir="ltr" style="position:fixed;z-index:9999;bottom:24px;left:18px;
      background:rgba(255,255,255,.94);padding:12px 14px;border:1px solid #dbe2e8;
      border-radius:10px;box-shadow:0 4px 16px rgba(0,0,0,.12);font:12px sans-serif">
      <div style="font-weight:700;margin-bottom:6px">{title}</div>{rows}
    </div>"""
    map_object.get_root().html.add_child(folium.Element(html))


def analysis_map(
    center: list[float],
    bounds: list[list[float]],
    boundary: ee.Image,
    susceptibility: dict[str, Any],
    inundation: dict[str, Any] | None,
    exposure: dict[str, Any] | None,
    class_labels: Sequence[str],
    class_colors: Sequence[str],
    layers: Sequence[str] = (FLOOD_SUSCEPTIBILITY,),
) -> folium.Map:
    selected_layers = set(layers)
    map_object = folium.Map(
        location=center,
        zoom_start=8,
        tiles="CartoDB positron",
        control_scale=True,
        prefer_canvas=True,
    )
    if FLOOD_SUSCEPTIBILITY in selected_layers:
        add_ee_layer(
            map_object,
            susceptibility["classes"],
            {"min": 1, "max": 5, "palette": [c.lstrip("#") for c in class_colors]},
            FLOOD_SUSCEPTIBILITY,
        )
    if CONTINUOUS_FSI in selected_layers:
        add_ee_layer(
            map_object,
            susceptibility["fsi"],
            {"min": 1, "max": 5, "palette": ["0b6e4f", "f2cf5b", "c73e1d"]},
            CONTINUOUS_FSI,
            shown=False,
        )
    if WEIGHT_SENSITIVITY in selected_layers and susceptibility["sensitivity_range"] is not None:
        add_ee_layer(
            map_object,
            susceptibility["sensitivity_range"],
            {"min": 0, "max": 2, "palette": ["f8fafc", "f59e0b", "b91c1c"]},
            WEIGHT_SENSITIVITY,
            shown=False,
            opacity=0.78,
        )
    if HAND in selected_layers:
        add_ee_layer(
            map_object,
            susceptibility["raw"]["hand"].clip(susceptibility["fsi"].geometry()),
            {"min": 0, "max": 30, "palette": ["172554", "38bdf8", "f8fafc"]},
            HAND,
            shown=False,
        )
    if inundation:
        if VV_CHANGE in selected_layers:
            add_ee_layer(
                map_object,
                inundation["change"],
                {"min": -3, "max": 8, "palette": ["7f1d1d", "f8fafc", "1d4ed8"]},
                VV_CHANGE,
                shown=False,
            )
        if EVENT_INUNDATION in selected_layers:
            add_ee_layer(
                map_object,
                inundation["flood"],
                {"min": 0, "max": 1, "palette": ["2563eb"]},
                EVENT_INUNDATION,
                shown=False,
                opacity=0.9,
            )
    if exposure and POPULATION in selected_layers:
        population = exposure["population_image"]
        add_ee_layer(
            map_object,
            population.updateMask(population.gt(0)).log10(),
            {"min": 0, "max": 3, "palette": ["fff7ed", "fb923c", "7c2d12"]},
            POPULATION,
            shown=False,
            opacity=0.75,
        )
    if ANALYSIS_BOUNDARY in selected_layers:
        add_ee_layer(
            map_object,
            boundary,
            {"palette": ["111827"]},
            ANALYSIS_BOUNDARY,
            shown=True,
            opacity=1.0,
        )
    map_object.fit_bounds(bounds)
    Fullscreen(
        position="topleft",
        title="Open full-screen map",
        title_cancel="Exit full-screen map",
        force_separate_button=True,
    ).add_to(map_object)
    if len(selected_layers) > 1:
        folium.LayerControl(collapsed=True).add_to(map_object)
    if FLOOD_SUSCEPTIBILITY in selected_layers:
        add_categorical_legend(map_object, FLOOD_SUSCEPTIBILITY, class_labels, class_colors)
    return map_object
