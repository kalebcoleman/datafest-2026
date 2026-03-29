from __future__ import annotations

import argparse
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


def label_rates(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for label in ["return_30d", "long_gap"]:
        if label not in frame.columns:
            continue
        non_null = frame[label].notna().sum()
        positive = frame[label].fillna(0).sum()
        rows.append(
            {
                "label": label,
                "non_null_rows": int(non_null),
                "positive_rows": int(positive),
                "positive_rate": None if non_null == 0 else float(positive / non_null),
            }
        )
    return pd.DataFrame(rows)


def missingness_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "column": frame.columns,
            "dtype": [str(frame[col].dtype) for col in frame.columns],
            "non_null_rows": [int(frame[col].notna().sum()) for col in frame.columns],
            "missing_rows": [int(frame[col].isna().sum()) for col in frame.columns],
            "missing_rate": [float(frame[col].isna().mean()) for col in frame.columns],
            "n_unique": [int(frame[col].nunique(dropna=True)) for col in frame.columns],
        }
    )
    return out.sort_values(["missing_rate", "n_unique"], ascending=[False, True]).reset_index(drop=True)


def top_utilization_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if "patient_id" not in frame.columns:
        raise KeyError("Expected 'patient_id' in encounter_enriched table.")

    counts = (
        frame.groupby("patient_id", dropna=False)
        .size()
        .rename("encounter_count")
        .sort_values(ascending=False)
        .reset_index()
    )

    total_encounters = counts["encounter_count"].sum()
    total_patients = len(counts)
    thresholds = [0.01, 0.05, 0.10]

    rows: list[dict] = []
    for threshold in thresholds:
        top_n = max(1, int(total_patients * threshold))
        encounter_share = counts.head(top_n)["encounter_count"].sum() / total_encounters
        rows.append(
            {
                "top_patient_share": threshold,
                "top_n_patients": int(top_n),
                "encounter_share": float(encounter_share),
            }
        )

    rows.append(
        {
            "top_patient_share": "all",
            "top_n_patients": int(total_patients),
            "encounter_share": 1.0,
        }
    )
    return pd.DataFrame(rows)


def monthly_trend_table(frame: pd.DataFrame) -> pd.DataFrame:
    if "encounter_date" not in frame.columns:
        raise KeyError("Expected 'encounter_date' in encounter_enriched table.")

    working = frame.copy()
    working["encounter_date"] = pd.to_datetime(working["encounter_date"], errors="coerce")
    working = working.dropna(subset=["encounter_date"]).copy()
    working["month"] = working["encounter_date"].dt.to_period("M").astype(str)

    aggregations: dict[str, str | tuple[str, str]] = {
        "encounter_rows": ("encounter_date", "size"),
    }
    if "encounter_id" in working.columns:
        aggregations["unique_encounters"] = ("encounter_id", "nunique")
    if "patient_id" in working.columns:
        aggregations["unique_patients"] = ("patient_id", "nunique")
    if "return_30d" in working.columns:
        aggregations["return_30d_rate"] = ("return_30d", "mean")
    if "long_gap" in working.columns:
        aggregations["long_gap_rate"] = ("long_gap", "mean")

    return (
        working.groupby("month", dropna=False)
        .agg(**aggregations)
        .reset_index()
        .sort_values("month")
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QA tables for encounter_enriched modeling data.")
    parser.add_argument(
        "--input",
        default="outputs/tables/encounter_enriched.csv",
        help="Path to encounter_enriched CSV or Parquet.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/tables",
        help="Directory for QA outputs.",
    )
    args = parser.parse_args()

    frame = load_frame(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem

    label_rates(frame).to_csv(output_dir / f"{stem}_label_rates.csv", index=False)
    missingness_table(frame).to_csv(output_dir / f"{stem}_missingness.csv", index=False)
    top_utilization_summary(frame).to_csv(output_dir / f"{stem}_top_utilization.csv", index=False)
    monthly_trend_table(frame).to_csv(output_dir / f"{stem}_monthly_trend.csv", index=False)


if __name__ == "__main__":
    main()
