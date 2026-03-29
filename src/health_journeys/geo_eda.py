from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from health_journeys.plot_style import (
    ACCENT_PRIMARY,
    ACCENT_SECONDARY,
    ACCENT_TERTIARY,
    SEQ_PALETTE,
    add_title_subtitle,
    annotate_centroid,
    apply_presentation_style,
    save_figure,
    soft_grid,
)


def log(message: str) -> None:
    print(f"[geo_eda] {message}", flush=True)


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

        source_table = table or "geo_summary"
        con = duckdb.connect(str(path), read_only=True)
        try:
            if sql:
                query = sql
                log(f"Running custom SQL against {path}")
            else:
                query = f"SELECT * FROM {source_table}"
                log(f"Reading DuckDB table {source_table}")
            return con.execute(query).fetchdf()
        finally:
            con.close()
    raise ValueError(f"Unsupported file type: {suffix}. Use CSV, Parquet, or DuckDB.")


def prepare_geo(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["GEOID", "patient_count", "encounter_count", "PopulationValue", "CENTLAT", "CENTLON"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise KeyError(f"Missing required geo columns: {missing}")

    out = frame.copy()
    numeric_cols = [
        "patient_count",
        "encounter_count",
        "ed_visit_count",
        "inpatient_count",
        "outpatient_count",
        "PopulationValue",
        "CENTLAT",
        "CENTLON",
        "encounters_per_1000",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "encounters_per_1000" not in out.columns:
        out["encounters_per_1000"] = 1000.0 * out["encounter_count"] / out["PopulationValue"]

    if "ed_visit_count" in out.columns:
        out["ed_visits_per_1000"] = 1000.0 * out["ed_visit_count"] / out["PopulationValue"]
        out["ed_share_of_encounters"] = out["ed_visit_count"] / out["encounter_count"]
    if "inpatient_count" in out.columns:
        out["inpatient_per_1000"] = 1000.0 * out["inpatient_count"] / out["PopulationValue"]
    if "outpatient_count" in out.columns:
        out["outpatient_per_1000"] = 1000.0 * out["outpatient_count"] / out["PopulationValue"]

    out["encounters_per_patient"] = out["encounter_count"] / out["patient_count"]
    out["population_coverage"] = out["patient_count"] / out["PopulationValue"]
    return out


def filter_stable_geos(frame: pd.DataFrame, min_population: int, min_patients: int) -> pd.DataFrame:
    return frame[
        frame["PopulationValue"].ge(min_population)
        & frame["patient_count"].ge(min_patients)
        & frame["CENTLAT"].notna()
        & frame["CENTLON"].notna()
    ].copy()


def top_geo_table(frame: pd.DataFrame, metric: str, top_n: int) -> pd.DataFrame:
    cols = ["GEOID", metric, "patient_count", "encounter_count", "PopulationValue"]
    extra = [col for col in ["ed_visits_per_1000", "inpatient_per_1000", "encounters_per_patient"] if col in frame.columns]
    keep = [col for col in cols + extra if col in frame.columns]
    return frame.sort_values(metric, ascending=False)[keep].head(top_n).reset_index(drop=True)


def geo_summary_json(frame: pd.DataFrame, stable: pd.DataFrame) -> dict:
    summary = {
        "input_geo_rows": int(len(frame)),
        "stable_geo_rows": int(len(stable)),
        "median_encounters_per_1000": float(stable["encounters_per_1000"].median()),
        "p90_encounters_per_1000": float(stable["encounters_per_1000"].quantile(0.90)),
        "max_encounters_per_1000": float(stable["encounters_per_1000"].max()),
        "median_encounters_per_patient": float(stable["encounters_per_patient"].median()),
        "max_encounters_per_patient": float(stable["encounters_per_patient"].max()),
    }
    if "ed_visits_per_1000" in stable.columns:
        summary["median_ed_visits_per_1000"] = float(stable["ed_visits_per_1000"].median())
        summary["p90_ed_visits_per_1000"] = float(stable["ed_visits_per_1000"].quantile(0.90))
    return summary


# ---------------------------------------------------------------------------
# Plotting functions – presentation quality
# ---------------------------------------------------------------------------

def _gradient_colors(values: pd.Series, cmap_name: str = "Blues") -> list:
    """Return per-bar gradient colours based on value magnitude."""
    cmap = plt.colormaps.get_cmap(cmap_name)
    normed = (values - values.min()) / (values.max() - values.min() + 1e-9)
    return [cmap(0.35 + 0.55 * v) for v in normed]


def plot_top_bars(frame: pd.DataFrame, metric: str, title: str, output_path: Path, top_n: int) -> None:
    plot_data = frame.sort_values(metric, ascending=False).head(top_n).copy()
    plot_data = plot_data.sort_values(metric, ascending=True)  # ascending for horizontal bars
    plot_data["GEOID_short"] = plot_data["GEOID"].astype(str).str[-6:]

    colors = _gradient_colors(plot_data[metric], "YlGnBu")

    fig, ax = plt.subplots(figsize=(13, 8))
    bars = ax.barh(
        plot_data["GEOID_short"],
        plot_data[metric],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
        height=0.72,
    )

    # Value annotations
    max_val = plot_data[metric].max()
    for bar, val in zip(bars, plot_data[metric]):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.1f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#334155",
        )

    # Storytelling title + subtitle
    clean_metric = metric.replace("_", " ").title()
    subtitle_map = {
        "encounters_per_1000": "These census block groups show the highest healthcare encounter rates per 1,000 residents.",
        "ed_visits_per_1000": "Emergency department visits are disproportionately concentrated in these areas.",
    }
    subtitle = subtitle_map.get(metric, f"Ranked by {clean_metric} across all stable geographies.")

    add_title_subtitle(ax, title, subtitle)
    ax.set_xlabel(clean_metric, fontsize=12, fontweight="medium")
    ax.set_ylabel("Census Block Group (last 6 digits)", fontsize=12, fontweight="medium")
    ax.set_xlim(0, max_val * 1.18)
    soft_grid(ax, axis="x")
    sns.despine(left=True, bottom=False)
    save_figure(fig, output_path)


def plot_geo_scatter(frame: pd.DataFrame, metric: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 8.5))
    sampled = frame.sample(min(len(frame), 1500), random_state=42)
    scatter = sns.scatterplot(
        data=sampled,
        x="CENTLON",
        y="CENTLAT",
        size="patient_count",
        hue=metric,
        palette=SEQ_PALETTE,
        alpha=0.78,
        sizes=(25, 300),
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )

    add_title_subtitle(
        ax,
        title,
        "Each dot is a census block group. Size reflects patient count; color reflects encounter burden.",
    )
    ax.set_xlabel("Longitude", fontsize=12, fontweight="medium")
    ax.set_ylabel("Latitude", fontsize=12, fontweight="medium")

    # Move legend outside
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=True,
        framealpha=0.9,
        edgecolor="#E2E8F0",
    )
    save_figure(fig, output_path)


def plot_population_vs_rate(frame: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 8.5))
    sampled = frame.sample(min(len(frame), 1500), random_state=42)
    sns.scatterplot(
        data=sampled,
        x="PopulationValue",
        y="encounters_per_1000",
        size="patient_count",
        hue="encounters_per_patient",
        palette="flare",
        alpha=0.72,
        sizes=(25, 300),
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    add_title_subtitle(
        ax,
        "Smaller Communities Show Higher Encounter Rates",
        "Log-log view: areas with fewer residents tend to have elevated per-capita encounter burden.",
    )
    ax.set_xlabel("Area Population (log scale)", fontsize=12, fontweight="medium")
    ax.set_ylabel("Encounters per 1,000 Residents (log scale)", fontsize=12, fontweight="medium")

    # Format log ticks nicely
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=True,
        framealpha=0.9,
        edgecolor="#E2E8F0",
    )
    soft_grid(ax, color="#E2E8F0", lw=0.4)
    save_figure(fig, output_path)


def plot_ed_vs_inpatient(frame: pd.DataFrame, output_path: Path) -> None:
    if "ed_visits_per_1000" not in frame.columns or "inpatient_per_1000" not in frame.columns:
        return

    plot_data = frame.loc[
        frame["ed_visits_per_1000"].gt(0) & frame["inpatient_per_1000"].gt(0)
    ].copy()
    sampled = plot_data.sample(min(len(plot_data), 1500), random_state=42)

    fig, ax = plt.subplots(figsize=(13, 8.5))

    # Diagonal reference line (ED = Inpatient rate)
    lims = [
        min(sampled["ed_visits_per_1000"].min(), sampled["inpatient_per_1000"].min()) * 0.8,
        max(sampled["ed_visits_per_1000"].max(), sampled["inpatient_per_1000"].max()) * 1.2,
    ]
    ax.plot(lims, lims, ls="--", color="#CBD5E1", lw=1.2, zorder=0, label="ED = Inpatient rate")

    sns.scatterplot(
        data=sampled,
        x="ed_visits_per_1000",
        y="inpatient_per_1000",
        size="patient_count",
        hue="encounters_per_1000",
        palette=SEQ_PALETTE,
        alpha=0.72,
        sizes=(25, 300),
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Quadrant annotations
    x_mid = sampled["ed_visits_per_1000"].median()
    y_mid = sampled["inpatient_per_1000"].median()
    quad_style = dict(fontsize=9, color="#94A3B8", fontstyle="italic", alpha=0.8)
    ax.text(lims[0] * 1.3, lims[1] * 0.7, "Low ED · High Inpatient", ha="left", **quad_style)
    ax.text(lims[1] * 0.5, lims[1] * 0.7, "High ED · High Inpatient", ha="right", **quad_style)
    ax.text(lims[0] * 1.3, lims[0] * 1.5, "Low ED · Low Inpatient", ha="left", **quad_style)
    ax.text(lims[1] * 0.5, lims[0] * 1.5, "High ED · Low Inpatient", ha="right", **quad_style)

    add_title_subtitle(
        ax,
        "ED and Inpatient Burden Move Together Across Geographies",
        "Areas above the diagonal rely more on inpatient care; areas below rely more on ED visits.",
    )
    ax.set_xlabel("ED Visits per 1,000 Residents (log scale)", fontsize=12, fontweight="medium")
    ax.set_ylabel("Inpatient Visits per 1,000 Residents (log scale)", fontsize=12, fontweight="medium")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=True,
        framealpha=0.9,
        edgecolor="#E2E8F0",
    )
    soft_grid(ax, color="#E2E8F0", lw=0.4)
    save_figure(fig, output_path)


def plot_encounters_per_patient(frame: pd.DataFrame, output_path: Path, top_n: int) -> None:
    plot_data = frame.sort_values("encounters_per_patient", ascending=False).head(top_n).copy()
    plot_data = plot_data.sort_values("encounters_per_patient", ascending=True)
    plot_data["GEOID_short"] = plot_data["GEOID"].astype(str).str[-6:]

    colors = _gradient_colors(plot_data["encounters_per_patient"], "BuPu")

    fig, ax = plt.subplots(figsize=(13, 8))
    bars = ax.barh(
        plot_data["GEOID_short"],
        plot_data["encounters_per_patient"],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
        height=0.72,
    )

    max_val = plot_data["encounters_per_patient"].max()
    for bar, val in zip(bars, plot_data["encounters_per_patient"]):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#334155",
        )

    add_title_subtitle(
        ax,
        "Areas With the Highest Encounters per Patient",
        "These block groups have patients returning most frequently — a sign of repeat utilization.",
    )
    ax.set_xlabel("Encounters per Patient", fontsize=12, fontweight="medium")
    ax.set_ylabel("Census Block Group (last 6 digits)", fontsize=12, fontweight="medium")
    ax.set_xlim(0, max_val * 1.18)
    soft_grid(ax, axis="x")
    sns.despine(left=True, bottom=False)
    save_figure(fig, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate geographic EDA plots and tables from geo_summary data.")
    parser.add_argument("--input", required=True, help="Path to geo_summary parquet, CSV, or DuckDB.")
    parser.add_argument("--table", default="geo_summary", help="DuckDB table name when input is a DuckDB file.")
    parser.add_argument("--sql", default=None, help="Optional SQL query when input is a DuckDB file.")
    parser.add_argument("--output-dir", default="outputs/figures/geo", help="Directory for figure outputs.")
    parser.add_argument("--table-output-dir", default="outputs/tables", help="Directory for table outputs.")
    parser.add_argument("--min-population", type=int, default=500, help="Minimum area population for stable-rate plots.")
    parser.add_argument("--min-patients", type=int, default=10, help="Minimum patient count for stable-rate plots.")
    parser.add_argument("--top-n", type=int, default=20, help="Top N areas to show in bar charts.")
    args = parser.parse_args()

    apply_presentation_style()

    frame = load_frame(args.input, table=args.table, sql=args.sql)
    log(f"Loaded {len(frame):,} rows and {len(frame.columns)} columns")
    geo = prepare_geo(frame)
    stable = filter_stable_geos(geo, min_population=args.min_population, min_patients=args.min_patients)
    log(f"Using {len(stable):,} stable geographic rows after filters")

    output_dir = Path(args.output_dir)
    table_output_dir = Path(args.table_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_output_dir.mkdir(parents=True, exist_ok=True)

    input_stem = Path(args.input).stem
    log(f"Writing tables to {table_output_dir}")
    stable.to_csv(table_output_dir / f"{input_stem}_geo_summary_clean.csv", index=False)
    top_geo_table(stable, "encounters_per_1000", args.top_n).to_csv(
        table_output_dir / f"{input_stem}_top_geo_encounters_per_1000.csv", index=False
    )
    if "ed_visits_per_1000" in stable.columns:
        top_geo_table(stable, "ed_visits_per_1000", args.top_n).to_csv(
            table_output_dir / f"{input_stem}_top_geo_ed_visits_per_1000.csv", index=False
        )
    top_geo_table(stable, "encounters_per_patient", args.top_n).to_csv(
        table_output_dir / f"{input_stem}_top_geo_encounters_per_patient.csv", index=False
    )
    (table_output_dir / f"{input_stem}_geo_summary.json").write_text(
        json.dumps(geo_summary_json(geo, stable), indent=2),
        encoding="utf-8",
    )

    log(f"Writing figures to {output_dir}")
    plot_top_bars(
        stable,
        "encounters_per_1000",
        "Geographies With the Highest Encounter Burden",
        output_dir / f"{input_stem}_top_geo_encounters_per_1000.png",
        args.top_n,
    )
    if "ed_visits_per_1000" in stable.columns:
        plot_top_bars(
            stable,
            "ed_visits_per_1000",
            "Geographies With the Highest ED Visit Burden",
            output_dir / f"{input_stem}_top_geo_ed_visits_per_1000.png",
            args.top_n,
        )
    plot_encounters_per_patient(
        stable,
        output_dir / f"{input_stem}_top_geo_encounters_per_patient.png",
        args.top_n,
    )
    plot_geo_scatter(
        stable,
        "encounters_per_1000",
        "Encounter Burden by Geography",
        output_dir / f"{input_stem}_geo_encounter_burden_map.png",
    )
    plot_population_vs_rate(
        stable,
        output_dir / f"{input_stem}_geo_population_vs_encounter_rate.png",
    )
    plot_ed_vs_inpatient(
        stable,
        output_dir / f"{input_stem}_geo_ed_vs_inpatient.png",
    )
    log("Done")


if __name__ == "__main__":
    main()
