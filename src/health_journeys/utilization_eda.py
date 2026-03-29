from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from health_journeys.prepare_encounters import resolve_column


def log(message: str) -> None:
    print(f"[utilization_eda] {message}", flush=True)


def load_frame(path: str | Path, table: str | None = None, sql: str | None = None) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        log(f"Loading CSV from {path}")
        return pd.read_csv(path, low_memory=False)
    if suffix in {".parquet", ".pq"}:
        log(f"Loading Parquet from {path}")
        return pd.read_parquet(path)
    if suffix == ".duckdb":
        try:
            import duckdb
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "DuckDB input requested, but the `duckdb` Python package is not installed in this environment."
            ) from exc

        source_table = table or "encounter_enriched"
        con = duckdb.connect(str(path), read_only=True)
        try:
            if sql:
                query = sql
                log(f"Running custom SQL against {path}")
            else:
                available_cols = con.execute(f"DESCRIBE {source_table}").fetchdf()["column_name"].tolist()
                preferred_cols = [
                    "PatientDurableKey",
                    "EncounterKey",
                    "Date",
                    "VisitTypeDescription",
                    "VisitType",
                    "length_of_stay_minutes",
                    "IsEdVisit",
                    "IsHospitalAdmission",
                    "IsObservation",
                    "DepartmentName",
                    "DepartmentSpecialty",
                    "DiagnosisGroupName",
                    "ProviderPrimarySpecialty",
                ]
                selected_cols = [col for col in preferred_cols if col in available_cols]
                if not selected_cols:
                    query = f"SELECT * FROM {source_table}"
                else:
                    query = f"SELECT {', '.join(selected_cols)} FROM {source_table}"
                log(f"Reading DuckDB table {source_table} with {len(selected_cols) or len(available_cols)} columns")
            return con.execute(query).fetchdf()
        finally:
            con.close()
    raise ValueError(f"Unsupported file type: {suffix}. Use CSV, Parquet, or DuckDB.")


def standardize_columns(
    frame: pd.DataFrame,
    patient_col: str | None = None,
    encounter_col: str | None = None,
    encounter_date_col: str | None = None,
    encounter_type_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    inferred = {
        "patient_id": resolve_column(frame, patient_col, "patient_id"),
        "encounter_id": resolve_column(frame, encounter_col, "encounter_id"),
    }

    if encounter_date_col is not None:
        inferred["encounter_date"] = resolve_column(frame, encounter_date_col, "encounter_date")
    elif "Date" in frame.columns:
        inferred["encounter_date"] = "Date"
    else:
        try:
            inferred["encounter_date"] = resolve_column(frame, None, "encounter_date")
        except KeyError:
            pass

    if encounter_type_col is not None:
        inferred["encounter_type"] = resolve_column(frame, encounter_type_col, "encounter_type")
    elif "VisitTypeDescription" in frame.columns:
        inferred["encounter_type"] = "VisitTypeDescription"
    else:
        try:
            inferred["encounter_type"] = resolve_column(frame, None, "encounter_type")
        except KeyError:
            pass

    rename_map = {source: target for target, source in inferred.items()}
    standardized = frame.rename(columns=rename_map).copy()
    return standardized, inferred


def patient_utilization_table(frame: pd.DataFrame) -> pd.DataFrame:
    counts = (
        frame.groupby("patient_id", dropna=False)["encounter_id"]
        .nunique()
        .rename("patient_total_encounters")
        .reset_index()
        .sort_values(["patient_total_encounters", "patient_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    counts["patient_rank"] = range(1, len(counts) + 1)
    counts["encounter_share"] = counts["patient_total_encounters"] / counts["patient_total_encounters"].sum()
    counts["cumulative_encounter_share"] = counts["encounter_share"].cumsum()
    counts["cumulative_patient_share"] = counts["patient_rank"] / len(counts)
    return counts


def apply_high_utilizer_flag(counts: pd.DataFrame, top_share: float) -> tuple[pd.DataFrame, dict]:
    top_n = max(1, int(len(counts) * top_share))
    threshold = int(counts.iloc[top_n - 1]["patient_total_encounters"])
    counts = counts.copy()
    counts["high_utilizer"] = (counts["patient_total_encounters"] >= threshold).astype(int)

    summary = {
        "unique_patients": int(len(counts)),
        "top_share_requested": float(top_share),
        "nominal_top_n_patients": int(top_n),
        "encounter_threshold_for_high_utilizer": threshold,
        "actual_high_utilizer_patients": int(counts["high_utilizer"].sum()),
        "actual_high_utilizer_patient_share": float(counts["high_utilizer"].mean()),
        "encounter_share_from_high_utilizers": float(
            counts.loc[counts["high_utilizer"] == 1, "patient_total_encounters"].sum()
            / counts["patient_total_encounters"].sum()
        ),
        "median_encounters_per_patient": float(counts["patient_total_encounters"].median()),
        "p90_encounters_per_patient": float(counts["patient_total_encounters"].quantile(0.90)),
        "p99_encounters_per_patient": float(counts["patient_total_encounters"].quantile(0.99)),
        "max_encounters_per_patient": int(counts["patient_total_encounters"].max()),
    }
    return counts, summary


def utilization_cut_summary(counts: pd.DataFrame) -> pd.DataFrame:
    thresholds = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
    rows: list[dict] = []
    total_patients = len(counts)
    total_encounters = counts["patient_total_encounters"].sum()

    for threshold in thresholds:
        top_n = max(1, int(total_patients * threshold))
        subset = counts.head(top_n)
        rows.append(
            {
                "top_patient_share": threshold,
                "top_n_patients": int(top_n),
                "minimum_encounters_in_group": int(subset["patient_total_encounters"].min()),
                "encounter_share": float(subset["patient_total_encounters"].sum() / total_encounters),
            }
        )
    return pd.DataFrame(rows)


def patient_decile_table(counts: pd.DataFrame) -> pd.DataFrame:
    deciles = counts.copy()
    deciles["patient_decile"] = pd.qcut(
        deciles["patient_rank"].rank(method="first"),
        q=10,
        labels=[f"D{i}" for i in range(1, 11)],
    )
    summary = (
        deciles.groupby("patient_decile", observed=False)
        .agg(
            patient_count=("patient_id", "size"),
            encounter_count=("patient_total_encounters", "sum"),
            min_encounters=("patient_total_encounters", "min"),
            max_encounters=("patient_total_encounters", "max"),
            median_encounters=("patient_total_encounters", "median"),
        )
        .reset_index()
    )
    summary["patient_share"] = summary["patient_count"] / summary["patient_count"].sum()
    summary["encounter_share"] = summary["encounter_count"] / summary["encounter_count"].sum()
    return summary


def utilization_bucket_table(counts: pd.DataFrame, high_utilizer_threshold: int) -> pd.DataFrame:
    bucketed = counts.copy()

    def assign_bucket(value: int) -> str:
        if value == 1:
            return "1"
        if value <= 3:
            return "2-3"
        if value <= 9:
            return "4-9"
        if value <= 24:
            return "10-24"
        if high_utilizer_threshold <= 25:
            return "25+"
        if value < high_utilizer_threshold:
            return f"25-{high_utilizer_threshold - 1}"
        return f"{high_utilizer_threshold}+"

    bucket_order = ["1", "2-3", "4-9", "10-24"]
    if high_utilizer_threshold <= 25:
        bucket_order.append("25+")
    else:
        bucket_order.extend([f"25-{high_utilizer_threshold - 1}", f"{high_utilizer_threshold}+"])

    bucketed["utilization_bucket"] = bucketed["patient_total_encounters"].astype(int).map(assign_bucket)
    summary = (
        bucketed.groupby("utilization_bucket", observed=False)
        .agg(
            patient_count=("patient_id", "size"),
            encounter_count=("patient_total_encounters", "sum"),
        )
        .reset_index()
    )
    summary["utilization_bucket"] = pd.Categorical(
        summary["utilization_bucket"],
        categories=bucket_order,
        ordered=True,
    )
    summary = summary.sort_values("utilization_bucket").reset_index(drop=True)
    summary["patient_share"] = summary["patient_count"] / summary["patient_count"].sum()
    summary["encounter_share"] = summary["encounter_count"] / summary["encounter_count"].sum()
    return summary


def category_breakdown(frame: pd.DataFrame, column: str, top_n: int = 10) -> pd.DataFrame:
    if column not in frame.columns:
        return pd.DataFrame()

    working = frame.copy()
    working[column] = working[column].fillna("Missing").astype(str).str.strip().replace("", "Missing")
    top_categories = working[column].value_counts().head(top_n).index
    working[column] = working[column].where(working[column].isin(top_categories), "Other")

    summary = (
        working.groupby(column, dropna=False)
        .agg(
            encounter_rows=("encounter_id", "nunique"),
            patient_count=("patient_id", "nunique"),
            high_utilizer_encounter_share=("high_utilizer", "mean"),
        )
        .reset_index()
        .sort_values("encounter_rows", ascending=False)
        .reset_index(drop=True)
    )
    total_encounters = summary["encounter_rows"].sum()
    summary["overall_encounter_share"] = summary["encounter_rows"] / total_encounters
    summary["column_name"] = column
    return summary


def flag_breakdown(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in frame.columns:
        return pd.DataFrame()

    working = frame.copy()
    mapping = {1: "Yes", 0: "No", True: "Yes", False: "No"}
    working[column] = working[column].map(mapping).fillna("Missing")
    summary = (
        working.groupby(column, dropna=False)
        .agg(
            encounter_rows=("encounter_id", "nunique"),
            patient_count=("patient_id", "nunique"),
            high_utilizer_encounter_share=("high_utilizer", "mean"),
        )
        .reset_index()
        .sort_values("encounter_rows", ascending=False)
        .reset_index(drop=True)
    )
    total_encounters = summary["encounter_rows"].sum()
    summary["overall_encounter_share"] = summary["encounter_rows"] / total_encounters
    summary["column_name"] = column
    summary = summary.rename(columns={column: "category"})
    return summary


def monthly_utilization(frame: pd.DataFrame) -> pd.DataFrame:
    if "encounter_date" not in frame.columns:
        return pd.DataFrame()

    working = frame.copy()
    sample = working["encounter_date"].dropna().astype(str).head(100)
    if not sample.empty and sample.str.fullmatch(r"\d{2}/\d{2}/\d{2}").all():
        working["encounter_date"] = pd.to_datetime(
            working["encounter_date"],
            errors="coerce",
            format="%m/%d/%y",
        )
    else:
        working["encounter_date"] = pd.to_datetime(working["encounter_date"], errors="coerce")
    working = working.dropna(subset=["encounter_date"]).copy()
    if working.empty:
        return pd.DataFrame()

    working["month"] = working["encounter_date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        working.groupby(["month", "high_utilizer"], dropna=False)
        .agg(
            encounter_rows=("encounter_id", "nunique"),
            unique_patients=("patient_id", "nunique"),
        )
        .reset_index()
    )
    monthly["utilizer_group"] = monthly["high_utilizer"].map(
        {1: "High utilizers", 0: "Other patients"}
    )
    totals = monthly.groupby("month")["encounter_rows"].sum().rename("month_total_encounters")
    monthly = monthly.merge(totals, on="month", how="left")
    monthly["encounter_share"] = monthly["encounter_rows"] / monthly["month_total_encounters"]
    return monthly.sort_values(["month", "high_utilizer"]).reset_index(drop=True)


def encounter_type_mix(frame: pd.DataFrame, top_n: int) -> pd.DataFrame:
    if "encounter_type" not in frame.columns:
        return pd.DataFrame()

    working = frame.copy()
    working["encounter_type"] = (
        working["encounter_type"].fillna("Missing").astype(str).str.strip().replace("", "Missing")
    )

    top_types = working["encounter_type"].value_counts().head(top_n).index
    working["encounter_type_grouped"] = working["encounter_type"].where(
        working["encounter_type"].isin(top_types),
        "Other",
    )

    summary = (
        working.groupby(["high_utilizer", "encounter_type_grouped"], dropna=False)["encounter_id"]
        .nunique()
        .rename("encounter_rows")
        .reset_index()
    )
    summary["utilizer_group"] = summary["high_utilizer"].map(
        {1: "High utilizers", 0: "Other patients"}
    )
    totals = summary.groupby("utilizer_group")["encounter_rows"].sum().rename("group_total_encounters")
    summary = summary.merge(totals, on="utilizer_group", how="left")
    summary["within_group_share"] = summary["encounter_rows"] / summary["group_total_encounters"]
    return summary.sort_values(["utilizer_group", "encounter_rows"], ascending=[True, False]).reset_index(drop=True)


def top_encounter_types(frame: pd.DataFrame, top_n: int) -> pd.DataFrame:
    if "encounter_type" not in frame.columns:
        return pd.DataFrame()

    working = frame.copy()
    working["encounter_type"] = (
        working["encounter_type"].fillna("Missing").astype(str).str.strip().replace("", "Missing")
    )
    summary = (
        working.groupby("encounter_type", dropna=False)["encounter_id"]
        .nunique()
        .rename("encounter_rows")
        .reset_index()
        .sort_values("encounter_rows", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["encounter_share"] = summary["encounter_rows"] / summary["encounter_rows"].sum()
    return summary


def patient_scatter_table(frame: pd.DataFrame) -> pd.DataFrame:
    if "length_of_stay_minutes" not in frame.columns:
        return pd.DataFrame()

    working = frame.copy()
    working["length_of_stay_minutes"] = pd.to_numeric(working["length_of_stay_minutes"], errors="coerce")
    scatter = (
        working.groupby(["patient_id", "patient_total_encounters", "high_utilizer"], dropna=False)
        .agg(
            avg_length_of_stay_minutes=("length_of_stay_minutes", "mean"),
            median_length_of_stay_minutes=("length_of_stay_minutes", "median"),
            encounter_rows=("encounter_id", "nunique"),
        )
        .reset_index()
        .dropna(subset=["avg_length_of_stay_minutes"])
    )
    scatter["utilizer_group"] = scatter["high_utilizer"].map({1: "High utilizers", 0: "Other patients"})
    return scatter


def plot_utilization_histogram(counts: pd.DataFrame, output_path: Path, clip_quantile: float) -> None:
    clip_value = max(1, int(counts["patient_total_encounters"].quantile(clip_quantile)))
    plot_counts = counts.assign(
        patient_total_encounters_clipped=counts["patient_total_encounters"].clip(upper=clip_value)
    )

    plt.figure(figsize=(10, 6))
    sns.histplot(plot_counts["patient_total_encounters_clipped"], bins=40, color="#1f78b4")
    plt.title("Distribution of encounters per patient")
    plt.xlabel(f"Encounters per patient (capped at p{int(clip_quantile * 100)})")
    plt.ylabel("Patients")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_pareto(counts: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=counts, x="cumulative_patient_share", y="cumulative_encounter_share", linewidth=2.5)
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    plt.title("Concentration of encounter utilization")
    plt.xlabel("Cumulative share of patients")
    plt.ylabel("Cumulative share of encounters")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_concentration_points(cut_summary: pd.DataFrame, output_path: Path) -> None:
    if cut_summary.empty:
        return

    plot_data = cut_summary.copy()
    plot_data["top_patient_share_label"] = (plot_data["top_patient_share"] * 100).round(0).astype(int).astype(str) + "%"
    plt.figure(figsize=(9, 6))
    sns.barplot(data=plot_data, x="top_patient_share_label", y="encounter_share", color="#08519c")
    plt.axhline(0.5, color="black", linestyle="--", linewidth=1)
    plt.title("How much encounter volume is concentrated in the top patient groups")
    plt.xlabel("Top share of patients")
    plt.ylabel("Share of all encounters")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_patient_deciles(deciles: pd.DataFrame, output_path: Path) -> None:
    if deciles.empty:
        return

    plt.figure(figsize=(10, 6))
    sns.barplot(data=deciles, x="patient_decile", y="encounter_share", color="#3182bd")
    plt.title("Encounter share by patient decile")
    plt.xlabel("Patient decile by utilization rank")
    plt.ylabel("Share of all encounters")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_monthly_trend(monthly: pd.DataFrame, output_path: Path) -> None:
    if monthly.empty:
        return

    plt.figure(figsize=(12, 6))
    sns.lineplot(
        data=monthly,
        x="month",
        y="encounter_rows",
        hue="utilizer_group",
        marker="o",
        linewidth=2,
    )
    plt.title("Monthly encounters split by high-utilizer status")
    plt.xlabel("Month")
    plt.ylabel("Encounter rows")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_monthly_share_bars(monthly: pd.DataFrame, output_path: Path) -> None:
    if monthly.empty:
        return

    pivoted = (
        monthly.pivot(index="month", columns="utilizer_group", values="encounter_share")
        .fillna(0)
        .reset_index()
    )

    plt.figure(figsize=(12, 6))
    bottom = pd.Series(0, index=pivoted.index, dtype=float)
    for group, color in [("Other patients", "#9ecae1"), ("High utilizers", "#08519c")]:
        if group in pivoted.columns:
            plt.bar(
                pivoted["month"].astype(str),
                pivoted[group],
                bottom=bottom,
                label=group,
                color=color,
            )
            bottom = bottom + pivoted[group]
    plt.title("Monthly share of encounters from high utilizers")
    plt.xlabel("Month")
    plt.ylabel("Share of monthly encounters")
    plt.xticks(rotation=60, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_encounter_type_mix(mix: pd.DataFrame, output_path: Path) -> None:
    if mix.empty:
        return

    plt.figure(figsize=(12, 7))
    sns.barplot(
        data=mix,
        x="within_group_share",
        y="encounter_type_grouped",
        hue="utilizer_group",
        orient="h",
    )
    plt.title("Encounter type mix by high-utilizer status")
    plt.xlabel("Share of encounters within group")
    plt.ylabel("Encounter type")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_utilization_buckets(buckets: pd.DataFrame, output_path: Path) -> None:
    if buckets.empty:
        return

    plot_data = buckets.melt(
        id_vars=["utilization_bucket"],
        value_vars=["patient_share", "encounter_share"],
        var_name="metric",
        value_name="share",
    )
    plot_data["metric"] = plot_data["metric"].map(
        {"patient_share": "Share of patients", "encounter_share": "Share of encounters"}
    )

    plt.figure(figsize=(11, 6))
    sns.barplot(data=plot_data, x="utilization_bucket", y="share", hue="metric")
    plt.title("Utilization buckets: patients vs encounter volume")
    plt.xlabel("Encounters per patient")
    plt.ylabel("Share")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_top_encounter_types(types: pd.DataFrame, output_path: Path) -> None:
    if types.empty:
        return

    plt.figure(figsize=(12, 7))
    sns.barplot(data=types, x="encounter_rows", y="encounter_type", color="#2b8cbe")
    plt.title("Top encounter types by volume")
    plt.xlabel("Encounter rows")
    plt.ylabel("Encounter type")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_patient_scatter(scatter: pd.DataFrame, output_path: Path) -> None:
    if scatter.empty:
        return

    plot_data = scatter.copy()
    plot_data["encounters_log10"] = plot_data["patient_total_encounters"].clip(lower=1)
    plot_data["avg_los_hours"] = plot_data["avg_length_of_stay_minutes"] / 60.0
    plot_data = plot_data[
        (plot_data["avg_los_hours"].notna()) & (plot_data["avg_los_hours"] >= 0)
    ].copy()
    if plot_data.empty:
        return

    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=plot_data.sample(min(len(plot_data), 25000), random_state=42),
        x="patient_total_encounters",
        y="avg_los_hours",
        hue="utilizer_group",
        alpha=0.35,
        s=18,
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Patient utilization vs average length of stay")
    plt.xlabel("Total encounters per patient (log scale)")
    plt.ylabel("Average length of stay in hours (log scale)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_category_breakdown(summary: pd.DataFrame, category_col: str, title: str, output_path: Path) -> None:
    if summary.empty:
        return

    plt.figure(figsize=(12, 7))
    plot_data = summary.head(10).copy()
    sns.barplot(data=plot_data, x="high_utilizer_encounter_share", y=category_col, color="#2b8cbe")
    plt.title(title)
    plt.xlabel("Share of encounters coming from high utilizers")
    plt.ylabel("")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate EDA tables and graphs for encounter utilization and high-utilizer concentration."
    )
    parser.add_argument("--input", required=True, help="Path to encounter-level CSV or Parquet.")
    parser.add_argument(
        "--table",
        default=None,
        help="When --input points to a DuckDB file, read from this table. Defaults to encounter_enriched.",
    )
    parser.add_argument(
        "--sql",
        default=None,
        help="Optional SQL query to run when --input points to a DuckDB file. Overrides --table.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/figures/utilization",
        help="Directory for figure outputs.",
    )
    parser.add_argument(
        "--table-output-dir",
        default="outputs/tables",
        help="Directory for summary table outputs.",
    )
    parser.add_argument("--patient-col", default=None, help="Optional patient ID column name.")
    parser.add_argument("--encounter-col", default=None, help="Optional encounter ID column name.")
    parser.add_argument("--encounter-date-col", default=None, help="Optional encounter date column name.")
    parser.add_argument("--encounter-type-col", default=None, help="Optional encounter type column name.")
    parser.add_argument(
        "--top-share",
        type=float,
        default=0.10,
        help="Top share of patients to flag as high utilizers.",
    )
    parser.add_argument(
        "--clip-quantile",
        type=float,
        default=0.99,
        help="Upper quantile cap used in the histogram for readability.",
    )
    parser.add_argument(
        "--top-encounter-types",
        type=int,
        default=10,
        help="How many encounter types to keep before grouping the rest into Other.",
    )
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")

    frame = load_frame(args.input, table=args.table, sql=args.sql)
    log(f"Loaded {len(frame):,} rows and {len(frame.columns)} columns")
    standardized, inferred = standardize_columns(
        frame=frame,
        patient_col=args.patient_col,
        encounter_col=args.encounter_col,
        encounter_date_col=args.encounter_date_col,
        encounter_type_col=args.encounter_type_col,
    )
    standardized = standardized.dropna(subset=["patient_id", "encounter_id"]).copy()
    log(f"Using {len(standardized):,} rows after key filtering")

    log("Building patient utilization summaries")
    counts = patient_utilization_table(standardized)
    counts, summary = apply_high_utilizer_flag(counts, top_share=args.top_share)
    encounter_level = standardized.merge(
        counts[["patient_id", "patient_total_encounters", "patient_rank", "high_utilizer"]],
        on="patient_id",
        how="left",
    )

    cut_summary = utilization_cut_summary(counts)
    decile_summary = patient_decile_table(counts)
    bucket_summary = utilization_bucket_table(
        counts,
        high_utilizer_threshold=summary["encounter_threshold_for_high_utilizer"],
    )
    monthly = monthly_utilization(encounter_level)
    type_mix = encounter_type_mix(encounter_level, top_n=args.top_encounter_types)
    top_types = top_encounter_types(encounter_level, top_n=args.top_encounter_types)
    patient_scatter = patient_scatter_table(encounter_level)
    encounter_type_breakdown = category_breakdown(encounter_level, "encounter_type", top_n=args.top_encounter_types)
    diagnosis_breakdown = category_breakdown(encounter_level, "DiagnosisGroupName", top_n=args.top_encounter_types)
    department_breakdown = category_breakdown(encounter_level, "DepartmentSpecialty", top_n=args.top_encounter_types)
    provider_breakdown = category_breakdown(encounter_level, "ProviderPrimarySpecialty", top_n=args.top_encounter_types)
    ed_breakdown = flag_breakdown(encounter_level, "IsEdVisit")
    admission_breakdown = flag_breakdown(encounter_level, "IsHospitalAdmission")

    output_dir = Path(args.output_dir)
    table_output_dir = Path(args.table_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Writing tables to {table_output_dir}")

    input_stem = Path(args.input).stem
    counts.to_csv(table_output_dir / f"{input_stem}_patient_utilization.csv", index=False)
    cut_summary.to_csv(table_output_dir / f"{input_stem}_utilization_cut_summary.csv", index=False)
    decile_summary.to_csv(table_output_dir / f"{input_stem}_utilization_deciles.csv", index=False)
    bucket_summary.to_csv(table_output_dir / f"{input_stem}_utilization_buckets.csv", index=False)
    if not monthly.empty:
        monthly.to_csv(table_output_dir / f"{input_stem}_monthly_high_utilizer_trend.csv", index=False)
    if not type_mix.empty:
        type_mix.to_csv(table_output_dir / f"{input_stem}_encounter_type_mix.csv", index=False)
    if not top_types.empty:
        top_types.to_csv(table_output_dir / f"{input_stem}_top_encounter_types.csv", index=False)
    if not patient_scatter.empty:
        patient_scatter.to_csv(table_output_dir / f"{input_stem}_patient_scatter.csv", index=False)
    if not encounter_type_breakdown.empty:
        encounter_type_breakdown.to_csv(table_output_dir / f"{input_stem}_encounter_type_high_utilizer_share.csv", index=False)
    if not diagnosis_breakdown.empty:
        diagnosis_breakdown.to_csv(table_output_dir / f"{input_stem}_diagnosis_group_high_utilizer_share.csv", index=False)
    if not department_breakdown.empty:
        department_breakdown.to_csv(table_output_dir / f"{input_stem}_department_specialty_high_utilizer_share.csv", index=False)
    if not provider_breakdown.empty:
        provider_breakdown.to_csv(table_output_dir / f"{input_stem}_provider_specialty_high_utilizer_share.csv", index=False)
    if not ed_breakdown.empty:
        ed_breakdown.to_csv(table_output_dir / f"{input_stem}_ed_flag_high_utilizer_share.csv", index=False)
    if not admission_breakdown.empty:
        admission_breakdown.to_csv(table_output_dir / f"{input_stem}_admission_flag_high_utilizer_share.csv", index=False)

    summary["input_rows"] = int(len(frame))
    summary["rows_used_after_key_filter"] = int(len(standardized))
    summary["inferred_columns"] = inferred
    (table_output_dir / f"{input_stem}_utilization_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    log(f"Writing figures to {output_dir}")
    plot_utilization_histogram(counts, output_dir / f"{input_stem}_utilization_histogram.png", args.clip_quantile)
    plot_pareto(counts, output_dir / f"{input_stem}_utilization_pareto.png")
    plot_concentration_points(cut_summary, output_dir / f"{input_stem}_concentration_points.png")
    plot_patient_deciles(decile_summary, output_dir / f"{input_stem}_utilization_deciles.png")
    plot_monthly_trend(monthly, output_dir / f"{input_stem}_monthly_high_utilizer_trend.png")
    plot_monthly_share_bars(monthly, output_dir / f"{input_stem}_monthly_high_utilizer_share.png")
    plot_encounter_type_mix(type_mix, output_dir / f"{input_stem}_encounter_type_mix.png")
    plot_utilization_buckets(bucket_summary, output_dir / f"{input_stem}_utilization_buckets.png")
    plot_top_encounter_types(top_types, output_dir / f"{input_stem}_top_encounter_types.png")
    plot_patient_scatter(patient_scatter, output_dir / f"{input_stem}_patient_scatter.png")
    plot_category_breakdown(
        encounter_type_breakdown,
        "encounter_type",
        "Which encounter types are most concentrated in high utilizers",
        output_dir / f"{input_stem}_encounter_type_high_utilizer_share.png",
    )
    plot_category_breakdown(
        diagnosis_breakdown,
        "DiagnosisGroupName",
        "Diagnosis groups most concentrated in high utilizers",
        output_dir / f"{input_stem}_diagnosis_group_high_utilizer_share.png",
    )
    plot_category_breakdown(
        department_breakdown,
        "DepartmentSpecialty",
        "Department specialties most concentrated in high utilizers",
        output_dir / f"{input_stem}_department_specialty_high_utilizer_share.png",
    )
    plot_category_breakdown(
        provider_breakdown,
        "ProviderPrimarySpecialty",
        "Provider specialties most concentrated in high utilizers",
        output_dir / f"{input_stem}_provider_specialty_high_utilizer_share.png",
    )
    plot_category_breakdown(
        ed_breakdown,
        "category",
        "Are ED encounters concentrated in high utilizers?",
        output_dir / f"{input_stem}_ed_flag_high_utilizer_share.png",
    )
    plot_category_breakdown(
        admission_breakdown,
        "category",
        "Are hospital admissions concentrated in high utilizers?",
        output_dir / f"{input_stem}_admission_flag_high_utilizer_share.png",
    )
    log("Done")


if __name__ == "__main__":
    main()
