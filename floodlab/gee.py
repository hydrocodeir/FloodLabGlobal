"""Google Earth Engine processing pipeline.

All raster work remains server-side. Only summaries, validation samples, and
map tiles are transferred to the Streamlit process.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import ee
import requests

from .config import (
    ANALYSIS_SCALE_M,
    BUFFER_M,
    CLOUD_SCORE_THRESHOLD,
    CONTINUOUS_SCORE_BREAKS,
    DW_CONFIDENCE,
    FSI_CLASS_BREAKS,
    LULC_SCORES,
    MAX_FLOOD_SLOPE_DEG,
    MAX_PIXELS,
    MIN_CONNECTED_PIXELS,
    RIVER_UPSTREAM_AREA_KM2,
)
from .science import FACTOR_KEYS, clamp, otsu_threshold

DW_PROBABILITY_BANDS = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
]

CHIRPS_MIN_LATITUDE = -50.0
CHIRPS_MAX_LATITUDE = 50.0


def initialize_ee(
    secrets: Mapping[str, Any] | None = None,
    credential_path: str | Path | None = None,
) -> str:
    """Initialize EE using secrets, the requested JSON key, or ambient auth."""
    key_path = Path(credential_path) if credential_path else None
    if key_path and key_path.is_file():
        key_payload = json.loads(key_path.read_text(encoding="utf-8"))
        required = {"client_email", "project_id", "private_key"}
        if not required.issubset(key_payload):
            raise ValueError("The Earth Engine credential JSON is incomplete.")
        credentials = ee.ServiceAccountCredentials(
            key_payload["client_email"], key_file=str(key_path.resolve())
        )
        ee.Initialize(credentials, project=key_payload["project_id"])
        return "ee-hydrocodeir.json"

    section: Mapping[str, Any] = {}
    if secrets:
        try:
            section = secrets.get("earth_engine", {})
        except (AttributeError, KeyError):
            section = {}
    project = str(section.get("project") or os.getenv("GOOGLE_CLOUD_PROJECT") or "")
    account = section.get("service_account")
    key = section.get("private_key_json")
    if account and key:
        key_data = json.dumps(dict(key)) if isinstance(key, Mapping) else str(key)
        credentials = ee.ServiceAccountCredentials(str(account), key_data=key_data)
        ee.Initialize(credentials, project=project or None)
        return "service-account"
    ee.Initialize(project=project or None)
    return "ambient"


def _name_list(collection: ee.FeatureCollection, field: str) -> list[str]:
    values = collection.aggregate_array(field).distinct().sort().getInfo()
    return [str(value) for value in values if value]


def countries() -> list[str]:
    return _name_list(ee.FeatureCollection("FAO/GAUL/2015/level0"), "ADM0_NAME")


def admin1_units(country: str) -> list[str]:
    fc = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
        ee.Filter.eq("ADM0_NAME", country)
    )
    return _name_list(fc, "ADM1_NAME")


def admin2_units(country: str, admin1: str) -> list[str]:
    fc = (
        ee.FeatureCollection("FAO/GAUL/2015/level2")
        .filter(ee.Filter.eq("ADM0_NAME", country))
        .filter(ee.Filter.eq("ADM1_NAME", admin1))
    )
    return _name_list(fc, "ADM2_NAME")


def administrative_geometry(
    country: str, admin1: str | None = None, admin2: str | None = None
) -> tuple[ee.Geometry, ee.Geometry]:
    if admin2:
        fc = (
            ee.FeatureCollection("FAO/GAUL/2015/level2")
            .filter(ee.Filter.eq("ADM0_NAME", country))
            .filter(ee.Filter.eq("ADM1_NAME", admin1))
            .filter(ee.Filter.eq("ADM2_NAME", admin2))
        )
    elif admin1:
        fc = (
            ee.FeatureCollection("FAO/GAUL/2015/level1")
            .filter(ee.Filter.eq("ADM0_NAME", country))
            .filter(ee.Filter.eq("ADM1_NAME", admin1))
        )
    else:
        fc = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(
            ee.Filter.eq("ADM0_NAME", country)
        )
    if int(fc.size().getInfo()) == 0:
        raise ValueError("The selected administrative unit was not found in FAO GAUL.")
    geometry = fc.geometry(maxError=100)
    return geometry, geometry.buffer(BUFFER_M)


def map_view(geometry: ee.Geometry) -> tuple[list[float], list[list[float]]]:
    payload = ee.Dictionary(
        {
            "center": geometry.centroid(maxError=100).coordinates(),
            "bounds": geometry.bounds(maxError=100).coordinates(),
        }
    ).getInfo()
    center = payload["center"]
    bounds = payload["bounds"][0]
    lons = [point[0] for point in bounds]
    lats = [point[1] for point in bounds]
    return [center[1], center[0]], [[min(lats), min(lons)], [max(lats), max(lons)]]


def analysis_coverage_issues(bounds: Sequence[Sequence[float]]) -> list[str]:
    """Report model inputs that do not fully cover a selected WGS84 bounding box."""
    south, north = float(bounds[0][0]), float(bounds[1][0])
    issues = []
    if south < CHIRPS_MIN_LATITUDE or north > CHIRPS_MAX_LATITUDE:
        issues.append(
            "The selected boundary extends outside the CHIRPS rainfall coverage "
            "(50°S–50°N). Choose a supported subregion; running the susceptibility "
            "model here would produce incomplete statistics."
        )
    return issues


def _reclassify(image: ee.Image, breaks: Sequence[float], scores: Sequence[int], name: str) -> ee.Image:
    output = ee.Image(0).updateMask(image.mask())
    for lower, upper, score in zip(breaks[:-1], breaks[1:], scores, strict=True):
        output = output.where(image.gte(lower).And(image.lt(upper)), score)
    return output.rename(name).toFloat()


def _clear_sentinel2(start: str, end: str, area: ee.Geometry) -> ee.ImageCollection:
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(area)
        .filterDate(start, end)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 80))
    )
    cloud_score = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    linked = s2.linkCollection(cloud_score, ["cs_cdf"])

    def mask(image: ee.Image) -> ee.Image:
        clear = image.select("cs_cdf").gte(CLOUD_SCORE_THRESHOLD)
        return image.updateMask(clear).divide(10_000).copyProperties(
            image, ["system:time_start"]
        )

    return linked.map(mask)


def _confident_dynamic_world(start: str, end: str, area: ee.Geometry) -> ee.Image:
    collection = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(area)
        .filterDate(start, end)
    )

    def mask_confidence(image: ee.Image) -> ee.Image:
        top_probability = image.select(DW_PROBABILITY_BANDS).reduce(ee.Reducer.max())
        return image.select("label").updateMask(top_probability.gte(DW_CONFIDENCE))

    return collection.map(mask_confidence).mode().rename("lulc")


def build_susceptibility(
    area: ee.Geometry,
    processing_area: ee.Geometry,
    optical_start: date,
    optical_end: date,
    climate_start_year: int,
    climate_end_year: int,
    weights: Mapping[str, float],
    river_upstream_km2: float = RIVER_UPSTREAM_AREA_KM2,
    include_sensitivity: bool = False,
) -> dict[str, Any]:
    """Build a fixed-scale, land-only flood susceptibility index."""
    start, end = str(optical_start), str(optical_end)
    clear_s2 = _clear_sentinel2(start, end, processing_area)
    dw_raw = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(processing_area)
        .filterDate(start, end)
    )
    counts_payload = ee.Dictionary(
        {"sentinel2": clear_s2.size(), "dynamic_world": dw_raw.size()}
    ).getInfo()
    counts = {key: int(value) for key, value in counts_payload.items()}
    if min(counts.values()) == 0:
        raise ValueError("No Sentinel-2 or Dynamic World coverage exists for the selected period.")

    s2_composite = clear_s2.median().clip(processing_area)
    ndvi = s2_composite.normalizedDifference(["B8", "B4"]).rename("ndvi")
    lulc = _confident_dynamic_world(start, end, processing_area).clip(processing_area)

    merit = ee.Image("MERIT/Hydro/v1_0_1")
    hand = merit.select("hnd").rename("hand").clip(processing_area)
    river = merit.select("upa").gte(river_upstream_km2).clip(processing_area)
    river_distance = (
        river.unmask(0)
        .fastDistanceTransform(64, "pixels", "squared_euclidean")
        .sqrt()
        .multiply(merit.projection().nominalScale())
        .rename("river_distance")
        .clip(processing_area)
    )
    dem_collection = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem = dem_collection.mosaic().setDefaultProjection(dem_collection.first().projection())
    slope = ee.Terrain.slope(dem).rename("slope").clip(processing_area)

    rainfall_collection = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterBounds(processing_area)
        .filterDate(f"{climate_start_year}-01-01", f"{climate_end_year + 1}-01-01")
        .select("precipitation")
    )

    def wet_days(image: ee.Image) -> ee.Image:
        return image.updateMask(image.gte(1.0))

    rainfall_p95 = (
        rainfall_collection.map(wet_days)
        .reduce(ee.Reducer.percentile([95]))
        .rename("rainfall_p95")
        .setDefaultProjection(rainfall_collection.first().projection())
        .resample("bilinear")
        .clip(processing_area)
    )

    raw = {
        "hand": hand,
        "river_distance": river_distance,
        "slope": slope,
        "rainfall_p95": rainfall_p95,
        "lulc": lulc,
        "ndvi": ndvi,
    }
    scored: dict[str, ee.Image] = {}
    for key, (breaks, scores) in CONTINUOUS_SCORE_BREAKS.items():
        scored[key] = _reclassify(raw[key], breaks, scores, f"{key}_score")
    scored["lulc"] = lulc.remap(list(range(9)), LULC_SCORES).rename("lulc_score")

    valid_land = merit.select("wat").eq(0)
    fsi = ee.Image(0).toFloat()
    for key in FACTOR_KEYS:
        fsi = fsi.add(scored[key].multiply(float(weights[key])))
    fsi = fsi.rename("fsi").updateMask(valid_land).clip(area)
    classes = _reclassify(fsi, FSI_CLASS_BREAKS, [1, 2, 3, 4, 5], "class").clip(area)

    sensitivity_range = None
    if include_sensitivity:
        # One-at-a-time ±20% weight perturbation, renormalized to sum to one.
        # The resulting class range is a sensitivity diagnostic, not probability.
        scenario_classes: list[ee.Image] = [classes]
        for varied_key in FACTOR_KEYS:
            for multiplier in (0.8, 1.2):
                scenario_weights = dict(weights)
                scenario_weights[varied_key] *= multiplier
                weight_sum = sum(scenario_weights.values())
                scenario_fsi = ee.Image(0).toFloat()
                for key in FACTOR_KEYS:
                    scenario_fsi = scenario_fsi.add(
                        scored[key].multiply(float(scenario_weights[key] / weight_sum))
                    )
                scenario_fsi = scenario_fsi.updateMask(valid_land).clip(area)
                scenario_classes.append(
                    _reclassify(
                        scenario_fsi,
                        FSI_CLASS_BREAKS,
                        [1, 2, 3, 4, 5],
                        "class",
                    )
                )
        class_collection = ee.ImageCollection.fromImages(scenario_classes)
        sensitivity_range = class_collection.max().subtract(class_collection.min()).rename(
            "class_range"
        )
    return {
        "fsi": fsi,
        "classes": classes,
        "raw": raw,
        "scored": scored,
        "counts": counts,
        "lulc": lulc.clip(area),
        "slope": slope.clip(area),
        "sensitivity_range": sensitivity_range,
    }


def grouped_area_km2(
    class_image: ee.Image,
    area: ee.Geometry,
    scale: int = ANALYSIS_SCALE_M,
) -> dict[int, float]:
    grouped = (
        ee.Image.pixelArea()
        .divide(1e6)
        .rename("area")
        .addBands(class_image.rename("class"))
        .reduceRegion(
            reducer=ee.Reducer.sum().group(groupField=1, groupName="class"),
            geometry=area,
            scale=scale,
            maxPixels=MAX_PIXELS,
            tileScale=4,
        )
        .get("groups")
        .getInfo()
    )
    result = {index: 0.0 for index in range(1, 6)}
    for item in grouped or []:
        result[int(item["class"])] = float(item["sum"])
    return result


def mask_area_km2(mask: ee.Image, area: ee.Geometry, scale: int = ANALYSIS_SCALE_M) -> float:
    value = (
        mask.gt(0)
        .selfMask()
        .rename("mask")
        .multiply(ee.Image.pixelArea())
        .divide(1e6)
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=area,
            scale=scale,
            maxPixels=MAX_PIXELS,
            tileScale=4,
        )
        .get("mask")
        .getInfo()
    )
    return float(value or 0.0)


def _s1_base(area: ee.Geometry, start: date, end: date, pass_name: str) -> ee.ImageCollection:
    return (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(area)
        .filterDate(str(start), str(end))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", pass_name))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select(["VV", "angle"])
    )


def _normalize_orbit_histogram(histogram: Mapping[Any, Any] | None) -> dict[int, int]:
    """Normalize Earth Engine histogram keys such as ``"64.0"`` to orbit integers."""
    normalized: dict[int, int] = {}
    for raw_track, raw_count in (histogram or {}).items():
        try:
            track_value = float(raw_track)
            count_value = float(raw_count)
        except (TypeError, ValueError) as exc:
            raise ValueError("Sentinel-1 returned an invalid relative-orbit histogram.") from exc
        if not math.isfinite(track_value) or not track_value.is_integer() or track_value <= 0:
            raise ValueError(f"Sentinel-1 returned an invalid relative orbit: {raw_track!r}.")
        if not math.isfinite(count_value) or not count_value.is_integer() or count_value < 0:
            raise ValueError(f"Sentinel-1 returned an invalid image count: {raw_count!r}.")
        track = int(track_value)
        normalized[track] = normalized.get(track, 0) + int(count_value)
    return normalized


def choose_common_track(
    area: ee.Geometry,
    pre_start: date,
    pre_end: date,
    event_start: date,
    event_end: date,
    pass_name: str,
) -> tuple[int, dict[int, tuple[int, int]]]:
    payload = ee.Dictionary(
        {
            "pre": _s1_base(area, pre_start, pre_end, pass_name).aggregate_histogram(
                "relativeOrbitNumber_start"
            ),
            "event": _s1_base(area, event_start, event_end, pass_name).aggregate_histogram(
                "relativeOrbitNumber_start"
            ),
        }
    ).getInfo()
    pre_hist = _normalize_orbit_histogram(payload["pre"])
    event_hist = _normalize_orbit_histogram(payload["event"])
    common: dict[int, tuple[int, int]] = {}
    for track in set(pre_hist).intersection(event_hist):
        common[track] = (pre_hist[track], event_hist[track])
    if not common:
        raise ValueError("No common relative orbit was found; widen both Sentinel-1 periods.")
    best = max(common, key=lambda track: (min(common[track]), sum(common[track])))
    return best, common


def _histogram_thresholds(
    image: ee.Image, bands: Sequence[str], area: ee.Geometry, scale: int = 60
) -> dict[str, float]:
    result = image.select(list(bands)).reduceRegion(
        reducer=ee.Reducer.histogram(maxBuckets=128, minBucketWidth=0.1),
        geometry=area,
        scale=scale,
        bestEffort=True,
        maxPixels=MAX_PIXELS,
        tileScale=4,
    ).getInfo()
    thresholds = {}
    for band in bands:
        histogram = result.get(band)
        if not histogram or len(histogram.get("histogram", [])) < 2:
            raise ValueError("There are too few valid pixels to derive an adaptive threshold.")
        thresholds[band] = otsu_threshold(histogram["histogram"], histogram["bucketMeans"])
    return thresholds


def _clean_flood(candidate: ee.Image) -> ee.Image:
    candidate = candidate.selfMask()
    connected = candidate.connectedPixelCount(100, True)
    return candidate.updateMask(connected.gte(MIN_CONNECTED_PIXELS)).rename("flood")


def _binary_area_value(mask: ee.Image, area: ee.Geometry) -> ee.ComputedObject:
    return (
        mask.multiply(ee.Image.pixelArea())
        .divide(1e6)
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=area,
            scale=30,
            maxPixels=MAX_PIXELS,
            tileScale=4,
        )
        .get("flood")
    )


def build_inundation(
    area: ee.Geometry,
    processing_area: ee.Geometry,
    pre_start: date,
    pre_end: date,
    event_start: date,
    event_end: date,
    pass_name: str,
    smoothing_m: int = 30,
) -> dict[str, Any]:
    """Detect event inundation by same-track pre/event Sentinel-1 change."""
    track, track_counts = choose_common_track(
        processing_area, pre_start, pre_end, event_start, event_end, pass_name
    )
    orbit_filter = ee.Filter.eq("relativeOrbitNumber_start", track)
    pre_collection = _s1_base(processing_area, pre_start, pre_end, pass_name).filter(orbit_filter)
    event_collection = _s1_base(processing_area, event_start, event_end, pass_name).filter(orbit_filter)
    pre = pre_collection.select("VV").median().focalMedian(smoothing_m, "circle", "meters")
    post = event_collection.select("VV").median().focalMedian(smoothing_m, "circle", "meters")
    change = pre.subtract(post).rename("change_db")
    post = post.rename("event_vv")

    dem_collection = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem = dem_collection.mosaic().setDefaultProjection(dem_collection.first().projection())
    low_slope = ee.Terrain.slope(dem).lt(MAX_FLOOD_SLOPE_DEG)
    permanent_water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("seasonality").gte(10)
    valid = low_slope.And(permanent_water.unmask(0).Not())
    threshold_area_change = change.updateMask(valid)
    threshold_area_post = post.updateMask(valid)
    raw_thresholds = _histogram_thresholds(
        threshold_area_change.addBands(threshold_area_post),
        ["change_db", "event_vv"],
        area,
    )
    change_threshold_raw = raw_thresholds["change_db"]
    post_threshold_raw = raw_thresholds["event_vv"]
    # Plausibility guards stop pathological single-mode histograms from making
    # an obviously non-physical map; raw values remain visible in metadata.
    change_threshold = clamp(change_threshold_raw, 1.0, 8.0)
    post_threshold = clamp(post_threshold_raw, -22.0, -10.0)

    def classify(change_limit: float, post_limit: float) -> ee.Image:
        return _clean_flood(
            change.gt(change_limit)
            .And(post.lt(post_limit))
            .And(valid)
            .clip(area)
        )

    flood = classify(change_threshold, post_threshold)
    liberal = classify(change_threshold - 1.0, post_threshold + 1.0)
    conservative = classify(change_threshold + 1.0, post_threshold - 1.0)
    summary = ee.Dictionary(
        {
            "central": _binary_area_value(flood, area),
            "liberal": _binary_area_value(liberal, area),
            "conservative": _binary_area_value(conservative, area),
            "pre_count": pre_collection.size(),
            "event_count": event_collection.size(),
        }
    ).getInfo()
    areas = {key: float(summary.get(key) or 0.0) for key in ("central", "liberal", "conservative")}
    return {
        "flood": flood,
        "change": change.clip(area),
        "event_vv": post.clip(area),
        "track": track,
        "track_counts": track_counts[track],
        "pass": pass_name,
        "thresholds": {
            "change_db": change_threshold,
            "event_vv_db": post_threshold,
            "raw_change_db": change_threshold_raw,
            "raw_event_vv_db": post_threshold_raw,
        },
        "areas": areas,
        "counts": {
            "pre": int(summary["pre_count"]),
            "event": int(summary["event_count"]),
        },
    }


def exposure_summary(
    susceptibility_classes: ee.Image,
    flood_mask: ee.Image | None,
    area: ee.Geometry,
) -> dict[str, Any]:
    # FAO GAUL supplies the boundary geometry. It has no gridded population
    # band, so spatial exposure uses the 100 m GHSL 2025 projection.
    population = (
        ee.Image("JRC/GHSL/P2023A/GHS_POP/2025")
        .select("population_count")
        .rename("population")
        .clip(area)
    )

    def total_value(mask: ee.Image) -> ee.ComputedObject:
        return population.updateMask(mask).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=area,
            scale=100,
            maxPixels=MAX_PIXELS,
            tileScale=4,
        ).get("population")

    totals = {"high": total_value(susceptibility_classes.gte(4))}
    if flood_mask is not None:
        totals["event"] = total_value(flood_mask.unmask(0).gt(0))
    total_values = ee.Dictionary(totals).getInfo()
    result: dict[str, Any] = {
        "population_high_susceptibility": float(total_values.get("high") or 0.0),
        "population_image": population,
        "population_source": "GHSL P2023A",
        "population_year": 2025,
        "population_is_projection": True,
    }
    if flood_mask is not None:
        result["population_event_inundation"] = float(total_values.get("event") or 0.0)
    return result


def sample_validation_points(
    fsi: ee.Image, records: Iterable[Mapping[str, Any]], scale: int = ANALYSIS_SCALE_M
) -> list[dict[str, Any]]:
    features = []
    for index, record in enumerate(records):
        features.append(
            ee.Feature(
                ee.Geometry.Point([float(record["longitude"]), float(record["latitude"])]),
                {"observed": int(record["observed"]), "rowid": index},
            )
        )
    sampled = fsi.sampleRegions(
        collection=ee.FeatureCollection(features),
        properties=["observed", "rowid"],
        scale=scale,
        geometries=False,
        tileScale=4,
    ).getInfo()
    return [feature["properties"] for feature in sampled.get("features", [])]


def boundary_image(area: ee.Geometry) -> ee.Image:
    return ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(area)]), 1, 2)


def geotiff_download_url(
    image: ee.Image,
    area: ee.Geometry,
    name: str,
    scale: int,
) -> str:
    """Create a clipped GeoTIFF URL for an explicit user download action."""
    return image.clip(area).getDownloadURL(
        {
            "name": name,
            "region": area,
            "scale": scale,
            "format": "ZIPPED_GEO_TIFF",
            "filePerBand": False,
        }
    )


def geotiff_download(
    image: ee.Image,
    area: ee.Geometry,
    name: str,
    scale: int,
    max_bytes: int = 40 * 1024 * 1024,
) -> bytes:
    """Generate and retrieve a small Earth Engine GeoTIFF ZIP.

    Retrieving the signed URL on the server lets the app surface Earth Engine
    errors before presenting a native Streamlit download button to the user.
    """
    url = geotiff_download_url(image, area, name, scale)
    try:
        with requests.get(url, stream=True, timeout=(20, 300)) as response:
            response.raise_for_status()
            payload = bytearray()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                payload.extend(chunk)
                if len(payload) > max_bytes:
                    raise ValueError(
                        "The generated GeoTIFF exceeds the direct-download safety limit. "
                        "Increase the pixel size or select a smaller administrative unit."
                    )
    except requests.RequestException as exc:
        detail = ""
        response = getattr(exc, "response", None)
        if response is not None:
            detail = response.text.strip().replace("\n", " ")[:500]
        message = "Earth Engine could not generate the GeoTIFF"
        if detail:
            message = f"{message}: {detail}"
        raise RuntimeError(message) from exc

    data = bytes(payload)
    if not data.startswith(b"PK"):
        raise RuntimeError("Earth Engine returned an invalid GeoTIFF ZIP response.")
    return data
