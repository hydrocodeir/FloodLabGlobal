# FloodLab Global

FloodLab Global is an English-language, evidence-aware Streamlit dashboard for flood screening across worldwide FAO GAUL country, first-level, and second-level administrative boundaries.

It keeps three concepts separate:

1. **Flood susceptibility** — a multicriteria spatial index, not event probability;
2. **Event inundation** — same-orbit Sentinel-1 pre/event change detection;
3. **Population exposure** — spatial overlap with GHSL, not complete flood risk.

The app does not label its output “risk” because it has no calibrated vulnerability component.

## Main features

- searchable worldwide country selector with cascading first- and second-level FAO GAUL 2015 units;
- preflight coverage validation that prevents incomplete rainfall statistics outside CHIRPS coverage;
- HAND and drainage distance from MERIT Hydro;
- terrain slope from Copernicus DEM GLO-30 2024_1 using its native projection;
- CHIRPS P95 wet-day precipitation climatology;
- Cloud Score+ masking and confidence-filtered Dynamic World land cover;
- equal-weight baseline or principal-eigenvector AHP with `CR < 0.10` enforcement;
- fixed FSI classes for repeatable comparisons;
- selectable 90/250/500 m summary resolution, with 250 m as the interactive default;
- automatic matching of Sentinel-1 pass and relative orbit;
- adaptive Otsu thresholds, slope/permanent-water filters, and connected-pixel filtering;
- ±1 dB inundation-threshold sensitivity and optional ±20% one-at-a-time weight sensitivity;
- GHSL P2023A 2025 population projection at 100 m;
- independent ROC–AUC validation with bootstrap CI, F1 and confusion matrix;
- interactive maps, provenance, summary CSV and validated, server-retrieved GeoTIFF ZIP downloads.

FAO GAUL is used for administrative geometry. It does **not** contain a gridded population-count band. GHSL is therefore used for spatial exposure rather than assigning non-spatial FAO national totals to pixels.

The boundary selector is global, but the current susceptibility model requires complete CHIRPS v2 rainfall coverage. Analyses whose selected boundary extends outside 50°S–50°N are stopped before expensive processing begins. Sentinel-2 and Dynamic World availability is checked for the selected place and period during each run. For large countries, begin with an administrative level-2 unit to validate parameters and control Earth Engine runtime.

The default run is optimized for exploration: regional summaries use 250 m, while Sentinel-1 event detection, population exposure, and the 12-scenario weight-sensitivity diagnostic are disabled until requested. Select 90 m for final MERIT-scale reporting or 500 m for rapid large-area screening. Results are rendered one view at a time, so the interactive Earth Engine map is created only when its view is opened and then cached for the current analysis. Available surfaces are controlled from the layer control inside the map. Its viewport-aware height fits the results workspace, and a full-screen control remains available.

## Authentication

The app automatically looks for this credential first:

```text
./ee-hydrocodeir.json
```

The file is excluded by `.gitignore`. Never commit or publish it. Its service account must be registered for Earth Engine and the associated Google Cloud project must have the Earth Engine API enabled.

If that file is absent, the app falls back to `.streamlit/secrets.toml`, then ambient Earth Engine credentials.

## Run locally

Python 3.11 or 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit, normally `http://localhost:8501`.

## Validation inventory

Upload a CSV with this schema:

```csv
longitude,latitude,observed
51.4000,35.7000,1
51.5500,35.6500,0
```

- `observed=1`: independently observed flood location;
- `observed=0`: independently sampled non-flood location;
- at least 20 valid records containing both classes are required;
- points used to tune weights or thresholds must not be reused for evaluation.

## Verification

```bash
pytest -q
ruff check app.py floodlab tests
python -m compileall -q app.py floodlab tests
```

## Important limitations

- FAO GAUL 2015 is a standardized non-commercial administrative dataset and may not reflect every recent boundary revision.
- Global selection does not imply uniform input coverage: CHIRPS v2 is quasi-global (50°S–50°N), and the app rejects boundaries that are not fully covered.
- GHSL 2025 is a modeled population projection, not a census headcount.
- CHIRPS is approximately 5.6 km; displaying it in a finer overlay does not create finer rainfall information.
- C-band SAR can miss flooding under dense vegetation and complex urban scattering.
- The workflow is not a replacement for a calibrated rainfall–runoff or hydraulic depth/velocity model.
- Without independent local validation, outputs must not be used as operational warnings or engineering design maps.

See [METHODS.md](METHODS.md) for the full scientific protocol.
