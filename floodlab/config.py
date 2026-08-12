"""Shared, explicit scientific configuration."""

SUSCEPTIBILITY_COLORS = ["#0b6e4f", "#59a14f", "#f2cf5b", "#f28e2b", "#c73e1d"]
SUSCEPTIBILITY_LABELS = ["Very low", "Low", "Moderate", "High", "Very high"]

# Fixed scores keep the index comparable across places and runs. Values outside
# the listed ranges fall into the nearest end class.
CONTINUOUS_SCORE_BREAKS = {
    "hand": ([0, 2, 5, 10, 20, 10_000], [5, 4, 3, 2, 1]),
    "river_distance": ([0, 250, 500, 1_000, 2_500, 100_000], [5, 4, 3, 2, 1]),
    "slope": ([0, 2, 5, 10, 20, 90], [5, 4, 3, 2, 1]),
    "rainfall_p95": ([0, 10, 20, 30, 50, 2_000], [1, 2, 3, 4, 5]),
    "ndvi": ([-1, 0.10, 0.25, 0.40, 0.60, 1.01], [5, 4, 3, 2, 1]),
}

# Dynamic World: water, trees, grass, flooded vegetation, crops, shrub/scrub,
# built, bare, snow/ice. Permanent water is masked from land susceptibility.
LULC_SCORES = [5, 1, 2, 5, 3, 2, 4, 3, 1]

FSI_CLASS_BREAKS = [1.0, 1.8, 2.6, 3.4, 4.2, 5.01]
ANALYSIS_SCALE_M = 90
MAX_PIXELS = 1e13
BUFFER_M = 5_000
DW_CONFIDENCE = 0.60
CLOUD_SCORE_THRESHOLD = 0.60
RIVER_UPSTREAM_AREA_KM2 = 100
MIN_CONNECTED_PIXELS = 8
MAX_FLOOD_SLOPE_DEG = 5
