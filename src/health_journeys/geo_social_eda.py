from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns

from health_journeys.plot_style import (
    add_title_subtitle,
    apply_presentation_style,
    save_figure,
    soft_grid,
    SEQ_PALETTE,
)


def log(message: str) -> None:
    print(f"[geo_social_eda] {message}", flush=True)


def load_frame(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {suffix}")


def normalize_geoid(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace({"None": pd.NA, "nan": pd.NA, "": pd.NA})


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def build_gradient(values: pd.Series, colors: list[str]) -> list[tuple[float, float, float, float]]:
    cmap = LinearSegmentedColormap.from_list("geo_social_gradient", colors)
    if values.nunique(dropna=False) <= 1:
        return [cmap(0.7)] * len(values)
    scaled = (values - values.min()) / (values.max() - values.min())
    return [cmap(v) for v in scaled]


def make_patient_geo_social_frame(patient_summary: pd.DataFrame, top_share: float) -> tuple[pd.DataFrame, dict]:
    frame = patient_summary.copy()
    frame["GEOID"] = normalize_geoid(frame["CensusBlockGroupFipsCode"])
    frame = frame.dropna(subset=["PatientDurableKey", "GEOID"]).copy()
    log(f"Patients with non-missing GEOID: {len(frame):,}")

    numeric_cols = [
        "total_encounters",
        "ed_visits",
        "inpatient_admissions",
        "outpatient_face_to_face_visits",
        "sdoh_record_count",
        "sdoh_domain_count",
        "sdoh_answer_count",
    ]
    for col in numeric_cols:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0)

    n_patients = len(frame)
    top_n = max(1, int(n_patients * top_share))
    threshold = int(
        frame.sort_values("total_encounters", ascending=False)
        .iloc[top_n - 1]["total_encounters"]
    )
    frame["high_utilizer"] = (frame["total_encounters"] >= threshold).astype(int)

    mychart = frame["MyChartStatus"].astype("string").fillna("Missing")
    smoking = frame["SmokingStatus"].astype("string").fillna("Missing")
    race = frame["OmbRace"].astype("string").fillna("Missing")
    ethnicity = frame["OmbEthnicity"].astype("string").fillna("Missing")

    current_smoker_values = {"Every Day", "Some Days", "Light Smoker", "Heavy Smoker", "Smoker, Current Status Unknown"}

    frame["any_sdoh"] = (frame["sdoh_domain_count"] > 0).astype(float)
    frame["high_sdoh_3plus"] = (frame["sdoh_domain_count"] >= 3).astype(float)
    frame["mychart_not_activated"] = (mychart != "Activated").astype(float)
    frame["current_smoker"] = smoking.isin(current_smoker_values).astype(float)
    frame["former_smoker"] = (smoking == "Former").astype(float)
    frame["race_black"] = (race == "Black or African American").astype(float)
    frame["race_white"] = (race == "White").astype(float)
    frame["ethnicity_hispanic"] = (ethnicity == "Hispanic or Latino").astype(float)
    frame["high_utilizer_encounters"] = frame["total_encounters"] * frame["high_utilizer"]

    geo = (
        frame.groupby("GEOID", dropna=False)
        .agg(
            patient_count=("PatientDurableKey", "size"),
            patient_encounter_total=("total_encounters", "sum"),
            high_utilizer_patient_count=("high_utilizer", "sum"),
            high_utilizer_encounter_total=("high_utilizer_encounters", "sum"),
            mean_total_encounters=("total_encounters", "mean"),
            median_total_encounters=("total_encounters", "median"),
            mean_sdoh_record_count=("sdoh_record_count", "mean"),
            mean_sdoh_domain_count=("sdoh_domain_count", "mean"),
            mean_sdoh_answer_count=("sdoh_answer_count", "mean"),
            share_any_sdoh=("any_sdoh", "mean"),
            share_high_sdoh_3plus=("high_sdoh_3plus", "mean"),
            share_mychart_not_activated=("mychart_not_activated", "mean"),
            share_current_smoker=("current_smoker", "mean"),
            share_former_smoker=("former_smoker", "mean"),
            share_race_black=("race_black", "mean"),
            share_race_white=("race_white", "mean"),
            share_ethnicity_hispanic=("ethnicity_hispanic", "mean"),
        )
        .reset_index()
    )
    geo["high_utilizer_patient_share"] = geo["high_utilizer_patient_count"] / geo["patient_count"]
    geo["encounter_share_from_high_utilizers"] = geo["high_utilizer_encounter_total"] / geo["patient_encounter_total"].replace(0, np.nan)
    geo["concentration_gap"] = geo["encounter_share_from_high_utilizers"] - geo["high_utilizer_patient_share"]
    geo["social_risk_index"] = (
        zscore(geo["mean_sdoh_domain_count"])
        + zscore(geo["share_any_sdoh"])
        + zscore(geo["share_high_sdoh_3plus"])
        + zscore(geo["share_mychart_not_activated"])
        + zscore(geo["share_current_smoker"])
    )

    report = {
        "patients_with_geo": int(n_patients),
        "high_utilizer_total_encounter_threshold": threshold,
        "nominal_top_n_patients": int(top_n),
        "actual_high_utilizer_patients": int(frame["high_utilizer"].sum()),
        "actual_high_utilizer_share": float(frame["high_utilizer"].mean()),
        "geo_rows": int(len(geo)),
    }
    return geo, report


def plot_top_geographies(top_geo: pd.DataFrame, output_path: Path) -> None:
    plot_data = top_geo.copy().sort_values("encounter_share_from_high_utilizers", ascending=True)
    plot_data["label"] = plot_data["GEOID"].astype(str)
    colors = build_gradient(plot_data["encounter_share_from_high_utilizers"], ["#cfe8f3", "#4db6ac", "#0f4c5c"])

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(
        data=plot_data,
        x="encounter_share_from_high_utilizers",
        y="label",
        hue="label",
        palette=colors,
        dodge=False,
        legend=False,
        ax=ax,
    )
    add_title_subtitle(
        ax,
        "Top Geographies Where High Utilizers Dominate Local Demand",
        "In these block groups, a relatively small patient segment drives the majority of encounters.",
    )
    for patch, value in zip(ax.patches, plot_data["encounter_share_from_high_utilizers"]):
        ax.text(
            value + 0.012,
            patch.get_y() + patch.get_height() / 2,
            f"{value:.0%}",
            va="center",
            ha="left",
            fontsize=9.5,
            color="#16323f",
            weight="bold",
        )
    soft_grid(ax, axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of Local Encounters From Top-10% Utilizers", fontsize=12, fontweight="medium")
    ax.set_ylabel("Census Block Group", fontsize=12, fontweight="medium")
    ax.set_xlim(0, min(1.0, plot_data["encounter_share_from_high_utilizers"].max() * 1.08))
    sns.despine(left=True, bottom=False)
    save_figure(fig, output_path)


def plot_concentration_gap(top_geo: pd.DataFrame, output_path: Path) -> None:
    plot_data = top_geo.copy()
    plot_data = plot_data.sort_values("encounter_share_from_high_utilizers", ascending=True).reset_index(drop=True)
    plot_data["label"] = plot_data["GEOID"].astype(str)
    plot_data["gap"] = plot_data["encounter_share_from_high_utilizers"] - plot_data["high_utilizer_patient_share"]
    gap_colors = build_gradient(plot_data["gap"], ["#ffd9c7", "#ff9f68", "#c7511f"])

    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(plot_data))
    ax.hlines(
        y=y,
        xmin=plot_data["high_utilizer_patient_share"],
        xmax=plot_data["encounter_share_from_high_utilizers"],
        color="#c6d7df",
        linewidth=3,
        zorder=1,
    )
    sns.scatterplot(
        x=plot_data["high_utilizer_patient_share"],
        y=y,
        color="#2f6690",
        s=90,
        edgecolor="white",
        linewidth=0.6,
        label="Share of patients who are high utilizers",
        zorder=3,
        ax=ax,
    )
    sns.scatterplot(
        x=plot_data["encounter_share_from_high_utilizers"],
        y=y,
        palette=gap_colors,
        hue=plot_data["gap"],
        sizes=[95] * len(plot_data),
        size=plot_data["gap"],
        edgecolor="white",
        linewidth=0.6,
        legend=False,
        zorder=4,
        ax=ax,
    )
    for _, row in plot_data.iterrows():
        ax.text(
            row["encounter_share_from_high_utilizers"] + 0.012,
            row.name,
            f"{row['high_utilizer_patient_share']:.0%} -> {row['encounter_share_from_high_utilizers']:.0%}",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#3b3b3b",
        )
    ax.set_yticks(y, plot_data["label"])
    ax.set_xlim(0, min(1.0, plot_data["encounter_share_from_high_utilizers"].max() * 1.12))
    ax.set_xlabel("Share")
    ax.set_ylabel("Census block group")
    add_title_subtitle(
        ax,
        "Local Concentration Gap: Patient Share vs. Encounter Share",
        "The longer the span, the more a small high-utilizer subgroup drives local utilization.",
        subtitle_color="#6d4c41",
    )
    soft_grid(ax, axis="x")
    ax.grid(axis="y", visible=False)
    sns.despine(left=True, bottom=False)
    save_figure(fig, output_path)


def plot_stacked_encounter_share(top_geo: pd.DataFrame, output_path: Path) -> None:
    plot_data = top_geo.copy()
    plot_data = plot_data.sort_values("encounter_share_from_high_utilizers", ascending=True).reset_index(drop=True)
    plot_data["label"] = plot_data["GEOID"].astype(str)
    plot_data["other_encounter_share"] = 1 - plot_data["encounter_share_from_high_utilizers"]
    high_colors = build_gradient(plot_data["encounter_share_from_high_utilizers"], ["#ffd7ba", "#f28c52", "#b43c18"])

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(
        plot_data["label"],
        plot_data["encounter_share_from_high_utilizers"],
        color=high_colors,
        label="Encounters from high utilizers",
    )
    ax.barh(
        plot_data["label"],
        plot_data["other_encounter_share"],
        left=plot_data["encounter_share_from_high_utilizers"],
        color="#dceff5",
        label="Encounters from everyone else",
    )
    for patch, high_share in zip(ax.patches[: len(plot_data)], plot_data["encounter_share_from_high_utilizers"]):
        ax.text(
            min(high_share / 2, 0.94),
            patch.get_y() + patch.get_height() / 2,
            f"{high_share:.0%}",
            va="center",
            ha="center",
            fontsize=9,
            color="white" if high_share > 0.18 else "#7a2f0b",
            weight="bold",
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of local encounters")
    ax.set_ylabel("Census block group")
    add_title_subtitle(
        ax,
        "100% Stacked View: Who Generates Local Encounters?",
        "Warm colors show encounter volume from high utilizers; cool tones show everyone else.",
        subtitle_color="#5a4a42",
    )
    soft_grid(ax, axis="x")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    sns.despine(left=True, bottom=False)
    save_figure(fig, output_path)


def plot_social_vs_concentration(frame: pd.DataFrame, output_path: Path) -> None:
    plot_data = frame.copy()
    x_med = plot_data["mean_sdoh_domain_count"].median()
    y_med = plot_data["encounter_share_from_high_utilizers"].median()
    fig, ax = plt.subplots(figsize=(11.5, 8.5))
    sns.scatterplot(
        data=frame,
        x="mean_sdoh_domain_count",
        y="encounter_share_from_high_utilizers",
        size="patient_count",
        hue="social_risk_index",
        palette=sns.color_palette("mako", as_cmap=True),
        alpha=0.82,
        edgecolor="white",
        linewidth=0.4,
        sizes=(35, 290),
        ax=ax,
    )
    sns.regplot(
        data=plot_data,
        x="mean_sdoh_domain_count",
        y="encounter_share_from_high_utilizers",
        scatter=False,
        line_kws={"color": "#173f5f", "linewidth": 2.2, "alpha": 0.9},
        ax=ax,
    )
    ax.axvline(x_med, color="#8aa1b1", linestyle="--", linewidth=1.2)
    ax.axhline(y_med, color="#8aa1b1", linestyle="--", linewidth=1.2)
    ax.text(x_med + 0.03, 0.02, "Median social burden", color="#5c7485", fontsize=9)
    ax.text(0.53, y_med + 0.015, "Median concentration", color="#5c7485", fontsize=9)
    add_title_subtitle(
        ax,
        "Social Burden Rises With Encounter Concentration",
        "Upper-right geographies combine elevated social burden with unusually concentrated utilization.",
        subtitle_color="#274c5e",
    )
    ax.set_xlabel("Mean SDOH Domains per Patient in Geography", fontsize=12, fontweight="medium")
    ax.set_ylabel("Share of Local Encounters From Top-10% Utilizers", fontsize=12, fontweight="medium")
    soft_grid(ax)
    sns.despine(left=False, bottom=False)
    save_figure(fig, output_path)


def plot_geo_map(frame: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=frame,
        x="CENTLON",
        y="CENTLAT",
        size="patient_count",
        hue="encounter_share_from_high_utilizers",
        palette="magma",
        alpha=0.85,
        edgecolor="white",
        linewidth=0.3,
        sizes=(20, 220),
    )
    ax = plt.gca()
    add_title_subtitle(
        ax,
        "Where Concentrated High-Utilizer Burden Shows Up Geographically",
        "Brighter dots indicate higher encounter concentration from top-10% utilizers.",
    )
    ax.set_xlabel("Longitude", fontsize=12, fontweight="medium")
    ax.set_ylabel("Latitude", fontsize=12, fontweight="medium")
    save_figure(plt.gcf(), output_path)


def plot_profile_heatmap(frame: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    working = frame.copy()
    top_cut = working["encounter_share_from_high_utilizers"].quantile(0.9)
    bottom_cut = working["encounter_share_from_high_utilizers"].quantile(0.1)
    working["concentration_group"] = np.select(
        [
            working["encounter_share_from_high_utilizers"] >= top_cut,
            working["encounter_share_from_high_utilizers"] <= bottom_cut,
        ],
        ["Highest concentration decile", "Lowest concentration decile"],
        default="Middle 80%",
    )
    profile_cols = [
        "encounters_per_1000",
        "high_utilizer_patient_share",
        "encounter_share_from_high_utilizers",
        "mean_sdoh_domain_count",
        "share_any_sdoh",
        "share_high_sdoh_3plus",
        "share_mychart_not_activated",
        "share_current_smoker",
        "share_ethnicity_hispanic",
        "share_race_black",
    ]
    profile = working.groupby("concentration_group", dropna=False)[profile_cols].mean()
    profile = profile.loc[["Lowest concentration decile", "Middle 80%", "Highest concentration decile"]]
    scaled = profile.apply(zscore, axis=0)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        scaled,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Z-Score", "shrink": 0.8},
        ax=ax,
    )
    add_title_subtitle(
        ax,
        "How Social Context Differs Across Concentration Tiers",
        "Red = above-average; blue = below-average relative to group means.",
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", rotation=0)
    save_figure(fig, output_path)
    return profile.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore how geographic burden overlaps with social dynamics and high-utilizer concentration.")
    parser.add_argument("--patient-summary", default="outputs/patient_summary.parquet", help="Path to patient_summary parquet or CSV.")
    parser.add_argument("--geo-summary", default="outputs/geo_summary.parquet", help="Path to geo_summary parquet or CSV.")
    parser.add_argument("--output-dir", default="outputs/figures/geo_social", help="Directory for figure outputs.")
    parser.add_argument("--table-output-dir", default="outputs/tables", help="Directory for table outputs.")
    parser.add_argument("--top-share", type=float, default=0.10, help="Top share of patients to define as high utilizers.")
    parser.add_argument("--min-patients", type=int, default=50, help="Minimum patients per geography to keep.")
    parser.add_argument("--top-n", type=int, default=20, help="Number of geographies to show in the top bar chart.")
    args = parser.parse_args()

    apply_presentation_style()

    log(f"Loading patient summary from {args.patient_summary}")
    patient_summary = load_frame(args.patient_summary)
    log(f"Loading geo summary from {args.geo_summary}")
    geo_summary = load_frame(args.geo_summary)

    output_dir = Path(args.output_dir)
    table_output_dir = Path(args.table_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_output_dir.mkdir(parents=True, exist_ok=True)

    geo_social, report = make_patient_geo_social_frame(patient_summary, top_share=args.top_share)
    geo_summary["GEOID"] = normalize_geoid(geo_summary["GEOID"])
    geo_social = geo_social.merge(geo_summary, on="GEOID", how="inner", suffixes=("", "_geo"))
    log(f"Rows after joining geo summary: {len(geo_social):,}")

    if "patient_count_geo" in geo_social.columns:
        geo_social = geo_social.rename(columns={"patient_count_geo": "geo_patient_count"})
    geo_social = geo_social.loc[geo_social["patient_count"] >= args.min_patients].copy()
    log(f"Rows after minimum patient filter ({args.min_patients}): {len(geo_social):,}")

    top_geo = (
        geo_social.sort_values("encounter_share_from_high_utilizers", ascending=False)
        .head(args.top_n)
        .copy()
    )
    profile = plot_profile_heatmap(geo_social, output_dir / "geo_social_concentration_profile_heatmap.png")

    log(f"Writing tables to {table_output_dir}")
    geo_social.sort_values("encounter_share_from_high_utilizers", ascending=False).to_csv(
        table_output_dir / "geo_social_summary.csv",
        index=False,
    )
    top_geo.to_csv(table_output_dir / "geo_social_top_concentrated_geographies.csv", index=False)
    profile.to_csv(table_output_dir / "geo_social_concentration_profile.csv", index=False)
    report["rows_after_min_patient_filter"] = int(len(geo_social))
    report["mean_local_encounter_share_from_high_utilizers"] = float(geo_social["encounter_share_from_high_utilizers"].mean())
    report["max_local_encounter_share_from_high_utilizers"] = float(geo_social["encounter_share_from_high_utilizers"].max())
    (table_output_dir / "geo_social_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    log(f"Writing figures to {output_dir}")
    plot_top_geographies(top_geo, output_dir / "geo_social_top_concentrated_geographies.png")
    plot_concentration_gap(top_geo, output_dir / "geo_social_high_utilizer_gap.png")
    plot_stacked_encounter_share(top_geo, output_dir / "geo_social_high_utilizer_stacked_encounters.png")
    plot_social_vs_concentration(geo_social, output_dir / "geo_social_sdoh_vs_concentration.png")
    plot_geo_map(geo_social, output_dir / "geo_social_concentration_map.png")

    log("Done")


if __name__ == "__main__":
    main()
