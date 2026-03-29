from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_frame(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {suffix}. Use CSV or Parquet.")


def build_high_utilizer_labels(
    frame: pd.DataFrame,
    patient_col: str = "patient_id",
    encounter_col: str = "encounter_id",
    top_share: float = 0.10,
) -> tuple[pd.DataFrame, dict]:
    if patient_col not in frame.columns:
        raise KeyError(f"Expected patient column '{patient_col}' in input table.")

    if encounter_col in frame.columns:
        patient_counts = (
            frame.groupby(patient_col, dropna=False)[encounter_col]
            .nunique()
            .rename("patient_total_encounters")
            .reset_index()
        )
    else:
        patient_counts = (
            frame.groupby(patient_col, dropna=False)
            .size()
            .rename("patient_total_encounters")
            .reset_index()
        )

    patient_counts = patient_counts.sort_values(
        ["patient_total_encounters", patient_col],
        ascending=[False, True],
    ).reset_index(drop=True)

    n_patients = len(patient_counts)
    top_n = max(1, int(n_patients * top_share))
    threshold = int(patient_counts.iloc[top_n - 1]["patient_total_encounters"])

    patient_counts["high_utilizer_top_share"] = (
        patient_counts["patient_total_encounters"] >= threshold
    ).astype(int)
    patient_counts["patient_utilization_rank"] = patient_counts["patient_total_encounters"].rank(
        method="min", ascending=False
    ).astype(int)

    out = frame.merge(patient_counts, on=patient_col, how="left")

    labeled_patients = int(patient_counts["high_utilizer_top_share"].sum())
    report = {
        "input_rows": int(len(frame)),
        "unique_patients": int(n_patients),
        "top_share_requested": float(top_share),
        "nominal_top_n_patients": int(top_n),
        "encounter_threshold_for_high_utilizer": threshold,
        "actual_high_utilizer_patients": labeled_patients,
        "actual_high_utilizer_patient_share": float(labeled_patients / n_patients),
        "high_utilizer_encounter_rows": int(out["high_utilizer_top_share"].sum()),
        "high_utilizer_encounter_row_share": float(out["high_utilizer_top_share"].mean()),
    }
    return out, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Label encounter rows by whether the patient is a high utilizer."
    )
    parser.add_argument(
        "--input",
        default="outputs/tables/encounter_enriched.csv",
        help="Path to encounter-level CSV or Parquet.",
    )
    parser.add_argument(
        "--output",
        default="outputs/tables/encounter_enriched_labeled.csv",
        help="Output path for labeled encounter table.",
    )
    parser.add_argument(
        "--report",
        default="outputs/tables/encounter_enriched_high_utilizer_report.json",
        help="Output report path.",
    )
    parser.add_argument(
        "--patient-col",
        default="patient_id",
        help="Patient ID column in the encounter-level table.",
    )
    parser.add_argument(
        "--encounter-col",
        default="encounter_id",
        help="Encounter ID column in the encounter-level table.",
    )
    parser.add_argument(
        "--top-share",
        type=float,
        default=0.10,
        help="Top share of patients to label as high utilizers. Example: 0.10 for top 10%%.",
    )
    args = parser.parse_args()

    frame = load_frame(args.input)
    labeled, report = build_high_utilizer_labels(
        frame=frame,
        patient_col=args.patient_col,
        encounter_col=args.encounter_col,
        top_share=args.top_share,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(output_path, index=False)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
