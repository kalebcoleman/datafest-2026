# DataFest 2026: Early Signals of High Healthcare Utilization

This repository contains my team's DataFest 2026 work on patient-journey modeling, utilization concentration analysis, social-risk exploration, and geography-based segmentation.

Our team received the **Best Visualization Award** at NAU's ASA DataFest 2026, including a one-year American Statistical Association membership. The challenge data and partner identity are not included in this repository.

## Project summary

We asked a simple question: can we identify high-utilization patients early enough to act before their care journeys become more expensive and fragmented?

The final project combined:

- encounter-level data preparation and QA
- a modeling-ready enriched encounter table
- utilization concentration analysis
- geography-level clustering and hotspot analysis
- early-risk prediction for future high utilizers
- slide-ready figures for the final presentation

The presentation explored these findings in the challenge dataset:

- healthcare utilization is highly concentrated in a small share of patients
- early encounter history showed predictive signal for later high utilization
- social risk domains were associated with future high-utilizer status

## What I built

- A reusable `src/health_journeys/` analysis package instead of a one-off notebook workflow.
- Data-prep utilities to standardize encounter grain, infer common column names, and generate QA reports.
- An enrichment pipeline that joins encounters with patient, provider, diagnosis, department, and social-risk context.
- EDA scripts for utilization patterns, correlation screening, and geographic burden.
- Geography clustering plus downstream modeling to explain high-burden segments.
- A random-forest workflow that predicts future top-share high utilizers from early encounters.
- Presentation-quality plotting utilities and exported figures for the final deck.

## Repository guide

- `src/health_journeys/`: reusable analysis scripts and plotting utilities
- `docs/analysis_ideas.md`: early framing, candidate questions, and story directions
- `presentation/final-presentation.pdf`: final presentation deck
- `assets/presentation/`: slide previews used in this README
- `outputs/`: default location for generated tables and figures (contents are git-ignored)
- `environment.yml`: reproducible conda environment definition

## Main analysis modules

- `prepare_encounters.py`: standardizes encounter-level data, sorts patient timelines, and creates gap-based labels.
- `build_encounter_enriched.py`: builds the joined modeling table with patient, provider, diagnosis, department, and SDOH context.
- `label_high_utilizers.py`: flags encounter rows whose patient falls in the top share of utilizers.
- `modeling_qa.py`: exports quick missingness, label-rate, and utilization QA tables.
- `utilization_eda.py`: quantifies concentration, trend patterns, and category mix among high utilizers.
- `plot_concentration_hero.py`: produces the lead figure used to communicate concentration visually. It has no command-line options and plots summary values hard-coded in the script.
- `plot_style.py`: shared presentation styling and figure-saving helpers used by the plotting modules.
- `geo_eda.py` and `geo_social_eda.py`: examine burden, stability, and social-risk variation across geographies.
- `geo_lookup_from_html.py`: extracts GEOID lookup fields from a Census block-group HTML table and joins them to a geography summary.
- `geo_clustering.py`: groups geographies into utilization archetypes and exports profiles and maps.
- `geo_cluster_modeling.py`: explains cluster membership and isolates drivers of high-burden geography segments.
- `future_high_utilizer_model.py`: predicts whether a patient becomes a future top-share high utilizer using only early encounters.
- `correlation_plots.py` and `inspect_variables.py`: quick-turn utilities for feature screening and dataset inspection.

## Reproducibility

The raw challenge data is not committed.

To recreate the local environment:

```bash
conda env create -f environment.yml
conda activate datafest-2026
export PYTHONPATH=src
```

From there, the analysis package can be run module-by-module against private local data. Example entry points:

```bash
python -m health_journeys.prepare_encounters --help
python -m health_journeys.build_encounter_enriched --help
python -m health_journeys.utilization_eda --help
python -m health_journeys.geo_clustering --help
python -m health_journeys.future_high_utilizer_model --help
```

Notes on inputs:

- Scripts read CSV or Parquet (Parquet uses `pyarrow`, included in `environment.yml`). `utilization_eda`, `geo_eda`, and `geo_clustering` can also read a DuckDB file via `--table`/`--sql`; that path needs `duckdb` installed separately.
- `build_encounter_enriched` writes `outputs/tables/encounter_enriched.csv`. Some scripts default to Parquet tables (`outputs/encounter_enriched.parquet`, `outputs/patient_summary.parquet`, `outputs/geo_summary.parquet`) that no script in this repository creates, so pass explicit input paths (for example `--input`, `--patient-summary`, `--geo-summary`) pointing at your local tables.
- Local data directories such as `data/raw/` and `config/data_paths.yml` are git-ignored.

## Data and limitations

The challenge data and derived private datasets are not included. The scripts require access to appropriate input data; the published figures summarize the competition analysis and should not be interpreted as clinical guidance or evidence of causation.

## Final presentation

[Open the final PDF deck](presentation/final-presentation.pdf)

| Title slide | Main concentration + modeling result | Social-risk insight |
| --- | --- | --- |
| ![Title slide](assets/presentation/slide-01.png) | ![Main result slide](assets/presentation/slide-02.png) | ![Social-risk slide](assets/presentation/slide-03.png) |

## License

The code is released under the [MIT License](LICENSE). The presentation and figures are my team's work and are shared for reference; the challenge data is not included.
