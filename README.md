# DataFest 2026: Early Signals of High Healthcare Utilization

This repository contains my team's DataFest 2026 work on patient-journey modeling, utilization concentration analysis, social-risk exploration, and geography-based segmentation.

The public version of this repo is intentionally anonymized. The partner organization, source data, and any identifying operational context are withheld until May 8, 2026.

## Project summary

We asked a simple question: can we identify high-utilization patients early enough to act before their care journeys become more expensive and fragmented?

The final project combined:

- encounter-level data preparation and QA
- a modeling-ready enriched encounter table
- utilization concentration analysis
- geography-level clustering and hotspot analysis
- early-risk prediction for future high utilizers
- slide-ready figures for the final presentation

The high-level takeaway from the final deck:

- healthcare utilization is highly concentrated in a small share of patients
- early encounter history is predictive of later high utilization
- social risk domains are strongly associated with future high-utilizer status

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
- `outputs/`: generated tables and figures placeholder directories
- `environment.yml`: reproducible conda environment definition

## Main analysis modules

- `prepare_encounters.py`: standardizes encounter-level data, sorts patient timelines, and creates gap-based labels.
- `build_encounter_enriched.py`: builds the joined modeling table with patient, provider, diagnosis, department, and SDOH context.
- `modeling_qa.py`: exports quick missingness, label-rate, and utilization QA tables.
- `utilization_eda.py`: quantifies concentration, trend patterns, and category mix among high utilizers.
- `plot_concentration_hero.py`: produces the lead figure used to communicate concentration visually.
- `geo_eda.py` and `geo_social_eda.py`: examine burden, stability, and social-risk variation across geographies.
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

## Public-sharing note

This repo is meant to be portfolio-safe before the sponsor embargo lifts. That means:

- no raw CSVs, derived private datasets, or organization-specific identifiers
- no sponsor name in the documentation
- no unpublished operational details beyond the generic problem framing

## Final presentation

[Open the final PDF deck](presentation/final-presentation.pdf)

| Title slide | Main concentration + modeling result | Social-risk insight |
| --- | --- | --- |
| ![Title slide](assets/presentation/slide-01.png) | ![Main result slide](assets/presentation/slide-02.png) | ![Social-risk slide](assets/presentation/slide-03.png) |

## Why this project is worth showing

- It moves beyond descriptive EDA into a full analysis pipeline.
- The repo shows both analytical thinking and packaging discipline.
- The code is organized so the core story can be rerun on similar encounter-level datasets.
- The README and presentation are now safe to share publicly without naming the partner organization early.
