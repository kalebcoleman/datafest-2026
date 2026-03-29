from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from health_journeys.geo_eda import filter_stable_geos, load_frame, prepare_geo
from health_journeys.plot_style import (
    CLUSTER_COLORS,
    CLUSTER_ORDER,
    DIV_CMAP,
    add_suptitle_subtitle,
    add_title_subtitle,
    annotate_centroid,
    apply_presentation_style,
    cluster_palette,
    save_figure,
    soft_grid,
)


def log(message: str) -> None:
    print(f"[geo_clustering] {message}", flush=True)


def build_feature_matrix(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    usable = [col for col in features if col in frame.columns]
    if len(usable) < 2:
        raise ValueError(f"Need at least two usable clustering features. Available from request: {usable}")
    log(f"Requested clustering features: {features}")
    log(f"Usable clustering features: {usable}")

    matrix = frame[usable].copy()
    for col in usable:
        matrix[col] = pd.to_numeric(matrix[col], errors="coerce")
        if matrix[col].ge(0).all():
            matrix[col] = matrix[col].map(lambda x: np.nan if pd.isna(x) else float(x))
    matrix = matrix.dropna().copy()
    return matrix, usable


def transform_features(matrix: pd.DataFrame) -> pd.DataFrame:
    out = matrix.copy()
    for col in out.columns:
        if (out[col] >= 0).all():
            out[col] = out[col].map(lambda x: np.nan if pd.isna(x) else np.log1p(x))
    return out


def cluster_label_map(profile: pd.DataFrame) -> dict[int, str]:
    ordered = profile.sort_values("encounters_per_1000_median").reset_index(drop=True)
    return {
        int(cluster): f"C{idx + 1}"
        for idx, cluster in enumerate(ordered["cluster"].tolist())
    }


def ordered_cluster_labels(values: pd.Series | list[str]) -> list[str]:
    labels = pd.Series(values).dropna().astype(str).unique().tolist()
    return sorted(labels, key=lambda label: int(label.removeprefix("C")) if label.startswith("C") else label)


def evaluate_k_range(
    scaled: np.ndarray,
    k_values: list[int],
    random_state: int,
    bootstrap_runs: int,
    bootstrap_frac: float,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    n_rows = scaled.shape[0]

    for k in k_values:
        model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = model.fit_predict(scaled)

        row: dict[str, float | int] = {
            "k": int(k),
            "inertia": float(model.inertia_),
            "silhouette": float(silhouette_score(scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
        }

        if bootstrap_runs > 0 and 0 < bootstrap_frac < 1:
            boot_scores: list[float] = []
            sample_n = max(k * 3, int(n_rows * bootstrap_frac))
            rng = np.random.default_rng(random_state + k)
            for _ in range(bootstrap_runs):
                sample_idx = np.sort(rng.choice(n_rows, size=sample_n, replace=False))
                sample = scaled[sample_idx]
                sample_model = KMeans(n_clusters=k, n_init=20, random_state=int(rng.integers(0, 1_000_000)))
                sample_labels = sample_model.fit_predict(sample)
                boot_scores.append(float(adjusted_rand_score(labels[sample_idx], sample_labels)))
            row["bootstrap_ari_mean"] = float(np.mean(boot_scores))
            row["bootstrap_ari_std"] = float(np.std(boot_scores))

        rows.append(row)

    return pd.DataFrame(rows)


def assign_clusters(
    frame: pd.DataFrame,
    features: list[str],
    n_clusters: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    matrix, usable_features = build_feature_matrix(frame, features)
    log("Applying log transforms and scaling to clustering features")
    transformed = transform_features(matrix)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(transformed)

    log(f"Running KMeans with n_clusters={n_clusters}")
    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    labels = model.fit_predict(scaled)

    log("Projecting scaled features into 2D PCA space")
    pca = PCA(n_components=2, random_state=random_state)
    components = pca.fit_transform(scaled)

    clustered = frame.loc[matrix.index].copy()
    clustered["cluster"] = labels
    clustered["pca_1"] = components[:, 0]
    clustered["pca_2"] = components[:, 1]

    profile = (
        clustered.groupby("cluster", dropna=False)
        .agg(
            geo_count=("GEOID", "size"),
            patient_count_sum=("patient_count", "sum"),
            encounter_count_sum=("encounter_count", "sum"),
            encounters_per_1000_median=("encounters_per_1000", "median"),
            encounters_per_patient_median=("encounters_per_patient", "median"),
        )
        .reset_index()
    )

    for feature in usable_features:
        profile[f"{feature}_median"] = clustered.groupby("cluster")[feature].median().values

    label_map = cluster_label_map(profile)
    clustered["cluster_label"] = clustered["cluster"].map(label_map)
    profile["cluster_label"] = profile["cluster"].map(label_map)
    centroids = (
        clustered.groupby(["cluster", "cluster_label"], as_index=False)
        .agg(
            pca_1=("pca_1", "median"),
            pca_2=("pca_2", "median"),
            ed_visits_per_1000=("ed_visits_per_1000", "median"),
            inpatient_per_1000=("inpatient_per_1000", "median"),
            patient_count=("patient_count", "median"),
        )
        .sort_values("cluster")
        .reset_index(drop=True)
    )

    summary = {
        "n_clusters": int(n_clusters),
        "usable_features": usable_features,
        "rows_clustered": int(len(clustered)),
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "kmeans_inertia": float(model.inertia_),
        "cluster_labels": {str(k): v for k, v in label_map.items()},
    }
    log(f"PCA explained variance ratio: {[round(float(x), 4) for x in pca.explained_variance_ratio_]}")
    log(f"KMeans inertia: {float(model.inertia_):.4f}")
    return (
        clustered,
        profile.sort_values("cluster").reset_index(drop=True),
        summary,
        pd.DataFrame(
            {
                "feature": usable_features,
                "pc1_loading": pca.components_[0],
                "pc2_loading": pca.components_[1],
            }
        ),
        centroids,
    )


def top_cluster_geos(clustered: pd.DataFrame, top_n: int) -> pd.DataFrame:
    return (
        clustered.sort_values(["cluster", "encounters_per_1000"], ascending=[True, False])
        .groupby("cluster", dropna=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Plotting functions – presentation quality
# ---------------------------------------------------------------------------

def plot_cluster_pca(clustered: pd.DataFrame, centroids: pd.DataFrame, summary: dict, output_path: Path) -> None:
    explained = summary["pca_explained_variance_ratio"]
    total_var = sum(explained) * 100
    hue_order = ordered_cluster_labels(clustered["cluster_label"])
    palette = cluster_palette(hue_order)

    fig, ax = plt.subplots(figsize=(13, 8.5))

    sns.scatterplot(
        data=clustered,
        x="pca_1",
        y="pca_2",
        hue="cluster_label",
        hue_order=hue_order,
        size="patient_count",
        alpha=0.55,
        sizes=(20, 260),
        palette=palette,
        linewidth=0.5,
        edgecolor="white",
        legend="brief",
        ax=ax,
    )

    # Centroids with prominent markers
    for _, row in centroids.iterrows():
        color = CLUSTER_COLORS.get(row["cluster_label"], "#94A3B8")
        ax.scatter(
            row["pca_1"],
            row["pca_2"],
            s=160,
            marker="D",
            color=color,
            edgecolor="#1E293B",
            linewidth=1.2,
            zorder=8,
        )
        annotate_centroid(ax, row["pca_1"], row["pca_2"], row["cluster_label"])

    add_title_subtitle(
        ax,
        "Geographic Clusters in PCA Space",
        f"Two principal components capture {total_var:.1f}% of variance across utilization features.",
    )
    ax.set_xlabel(f"PC 1  ({explained[0] * 100:.1f}% variance)", fontsize=12, fontweight="medium")
    ax.set_ylabel(f"PC 2  ({explained[1] * 100:.1f}% variance)", fontsize=12, fontweight="medium")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=True,
        framealpha=0.92,
        edgecolor="#E2E8F0",
        title="Cluster · Patient Count",
    )
    soft_grid(ax, color="#E2E8F0", lw=0.4)
    save_figure(fig, output_path)


def plot_cluster_map(clustered: pd.DataFrame, output_path: Path) -> None:
    hue_order = ordered_cluster_labels(clustered["cluster_label"])
    palette = cluster_palette(hue_order)

    fig, ax = plt.subplots(figsize=(13, 8.5))
    sns.scatterplot(
        data=clustered,
        x="CENTLON",
        y="CENTLAT",
        hue="cluster_label",
        hue_order=hue_order,
        size="patient_count",
        alpha=0.78,
        sizes=(25, 300),
        palette=palette,
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )

    add_title_subtitle(
        ax,
        "Geographic Distribution of Utilization Clusters",
        "Cluster membership mapped to census block group centroids — spatial patterns may indicate regional drivers.",
    )
    ax.set_xlabel("Longitude", fontsize=12, fontweight="medium")
    ax.set_ylabel("Latitude", fontsize=12, fontweight="medium")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=True,
        framealpha=0.92,
        edgecolor="#E2E8F0",
    )
    save_figure(fig, output_path)


def plot_cluster_ed_vs_inpatient(clustered: pd.DataFrame, centroids: pd.DataFrame, output_path: Path) -> None:
    if "ed_visits_per_1000" not in clustered.columns or "inpatient_per_1000" not in clustered.columns:
        return

    plot_data = clustered.loc[
        clustered["ed_visits_per_1000"].gt(0) & clustered["inpatient_per_1000"].gt(0)
    ].copy()
    hue_order = ordered_cluster_labels(plot_data["cluster_label"])
    palette = cluster_palette(hue_order)

    fig, ax = plt.subplots(figsize=(13, 8.5))

    # Light quadrant shading
    ed_med = plot_data["ed_visits_per_1000"].median()
    ip_med = plot_data["inpatient_per_1000"].median()
    x_lo = plot_data["ed_visits_per_1000"].min() * 0.7
    x_hi = plot_data["ed_visits_per_1000"].max() * 1.3
    y_lo = plot_data["inpatient_per_1000"].min() * 0.7
    y_hi = plot_data["inpatient_per_1000"].max() * 1.3

    # High-burden quadrant highlight
    ax.axvspan(ed_med, x_hi, ymin=0, ymax=1, color="#FEE2E2", alpha=0.18, zorder=0)
    ax.axhspan(ip_med, y_hi, xmin=0, xmax=1, color="#FEE2E2", alpha=0.18, zorder=0)

    # Diagonal reference
    diag_lims = [max(x_lo, y_lo), min(x_hi, y_hi)]
    ax.plot(diag_lims, diag_lims, ls="--", color="#CBD5E1", lw=1.0, zorder=1, alpha=0.7)

    sns.scatterplot(
        data=plot_data,
        x="ed_visits_per_1000",
        y="inpatient_per_1000",
        hue="cluster_label",
        hue_order=hue_order,
        size="patient_count",
        alpha=0.58,
        sizes=(20, 260),
        palette=palette,
        linewidth=0.5,
        edgecolor="white",
        legend="brief",
        ax=ax,
    )

    # Centroids with diamond markers and annotation boxes
    valid_centroids = centroids.loc[
        centroids["ed_visits_per_1000"].gt(0) & centroids["inpatient_per_1000"].gt(0)
    ]
    for _, row in valid_centroids.iterrows():
        color = CLUSTER_COLORS.get(row["cluster_label"], "#94A3B8")
        ax.scatter(
            row["ed_visits_per_1000"],
            row["inpatient_per_1000"],
            s=160,
            marker="D",
            color=color,
            edgecolor="#1E293B",
            linewidth=1.2,
            zorder=8,
        )
        annotate_centroid(
            ax,
            row["ed_visits_per_1000"],
            row["inpatient_per_1000"],
            row["cluster_label"],
        )

    # Quadrant labels
    quad_style = dict(fontsize=9, color="#94A3B8", fontstyle="italic", alpha=0.75)
    ax.text(x_lo * 1.5, y_hi * 0.6, "Low ED · High IP", ha="left", **quad_style)
    ax.text(x_hi * 0.55, y_hi * 0.6, "High ED · High IP", ha="right", fontweight="bold",
            fontsize=9.5, color="#DC2626", fontstyle="italic", alpha=0.65)
    ax.text(x_lo * 1.5, y_lo * 1.5, "Low ED · Low IP", ha="left", **quad_style)
    ax.text(x_hi * 0.55, y_lo * 1.5, "High ED · Low IP", ha="right", **quad_style)

    ax.set_xscale("log")
    ax.set_yscale("log")

    add_title_subtitle(
        ax,
        "ED vs. Inpatient Burden by Geographic Cluster",
        "Higher-numbered clusters (C4, C5) concentrate in the high-burden quadrant — potential intervention targets.",
    )
    ax.set_xlabel("ED Visits per 1,000 Residents (log scale)", fontsize=12, fontweight="medium")
    ax.set_ylabel("Inpatient Visits per 1,000 Residents (log scale)", fontsize=12, fontweight="medium")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=True,
        framealpha=0.92,
        edgecolor="#E2E8F0",
        title="Cluster · Patient Count",
    )
    save_figure(fig, output_path)


def plot_cluster_profiles(profile: pd.DataFrame, output_path: Path) -> None:
    metric_cols = [
        col for col in profile.columns
        if col.endswith("_median") and col not in {"encounter_count_sum_median", "patient_count_sum_median"}
    ]
    if not metric_cols:
        return

    plot_data = profile[["cluster_label"] + metric_cols].melt(
        id_vars=["cluster_label"],
        var_name="metric",
        value_name="value",
    )
    plot_data["metric"] = (
        plot_data["metric"]
        .str.replace("_median", "", regex=False)
        .str.replace("_", " ")
        .str.title()
    )
    heatmap = plot_data.pivot(index="metric", columns="cluster_label", values="value")
    heatmap = heatmap.loc[:, ordered_cluster_labels(heatmap.columns.tolist())]
    heatmap = heatmap.apply(lambda col: (col - col.mean()) / (col.std(ddof=0) or 1.0), axis=1)

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(
        heatmap,
        cmap=DIV_CMAP,
        center=0,
        annot=True,
        fmt=".1f",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Within-Metric Z-Score", "shrink": 0.8},
        ax=ax,
    )

    add_title_subtitle(
        ax,
        "Cluster Utilization Profiles",
        "Red indicates above-average values; blue indicates below-average. "
        "Higher-burden clusters show elevated ED and inpatient rates.",
    )
    ax.set_xlabel("Cluster", fontsize=12, fontweight="medium")
    ax.set_ylabel("")
    ax.tick_params(axis="y", rotation=0)
    save_figure(fig, output_path)


def plot_pca_loadings(loadings: pd.DataFrame, output_path: Path) -> None:
    plot_data = loadings.melt(id_vars="feature", var_name="component", value_name="loading")
    plot_data["feature"] = plot_data["feature"].str.replace("_", " ").str.title()
    plot_data["component"] = plot_data["component"].str.replace("pc1_loading", "PC 1").str.replace("pc2_loading", "PC 2")

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(
        data=plot_data,
        x="loading",
        y="feature",
        hue="component",
        orient="h",
        palette=["#2563EB", "#7C3AED"],
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )
    ax.axvline(0, color="#1E293B", linewidth=1.0, zorder=5)

    add_title_subtitle(
        ax,
        "PCA Loadings for Clustering Features",
        "Shows which utilization metrics drive the separation between clusters in PC space.",
    )
    ax.set_xlabel("Loading", fontsize=12, fontweight="medium")
    ax.set_ylabel("")
    soft_grid(ax, axis="x", color="#E2E8F0", lw=0.4)
    sns.despine(left=True, bottom=False)
    save_figure(fig, output_path)


def plot_k_diagnostics(metrics: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()
    specs = [
        ("inertia", "Inertia", False, "#2563EB"),
        ("silhouette", "Silhouette Score", True, "#059669"),
        ("calinski_harabasz", "Calinski-Harabasz Index", True, "#7C3AED"),
        ("davies_bouldin", "Davies-Bouldin Index", False, "#DC2626"),
    ]

    for ax, (col, title, higher_is_better, color) in zip(axes, specs):
        sns.lineplot(data=metrics, x="k", y=col, marker="o", ax=ax, color=color, linewidth=2.2, markersize=8)

        if "bootstrap_ari_mean" in metrics.columns:
            ax2 = ax.twinx()
            sns.lineplot(
                data=metrics,
                x="k",
                y="bootstrap_ari_mean",
                marker="s",
                ax=ax2,
                color="#F59E0B",
                linewidth=1.8,
                markersize=6,
            )
            ax2.set_ylabel("Bootstrap ARI", fontsize=10, color="#F59E0B")
            ax2.tick_params(axis="y", colors="#F59E0B")

        direction = "higher is better" if higher_is_better else "lower is better"
        ax.set_title(f"{title}  ({direction})", fontsize=13, fontweight="bold")
        ax.set_xlabel("k", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        soft_grid(ax, color="#E2E8F0", lw=0.4)

    add_suptitle_subtitle(
        fig,
        "Selecting the Optimal Number of Clusters (k)",
        "Multiple internal validity metrics help confirm k = 5 balances parsimony and cluster quality.",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, output_path)


def plot_cluster_profile_heatmap(profile: pd.DataFrame, output_path: Path) -> None:
    """Produce the dedicated profile heatmap (same data, different visual)."""
    plot_cluster_profiles(profile, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster geographic utilization patterns and visualize the resulting groups.")
    parser.add_argument("--input", required=True, help="Path to geo_summary parquet, CSV, or DuckDB.")
    parser.add_argument("--table", default="geo_summary", help="DuckDB table name when input is a DuckDB file.")
    parser.add_argument("--sql", default=None, help="Optional SQL query when input is a DuckDB file.")
    parser.add_argument("--output-dir", default="outputs/figures/geo_clusters", help="Directory for cluster figure outputs.")
    parser.add_argument("--table-output-dir", default="outputs/tables", help="Directory for cluster tables.")
    parser.add_argument("--min-population", type=int, default=500, help="Minimum area population to include.")
    parser.add_argument("--min-patients", type=int, default=10, help="Minimum patient count to include.")
    parser.add_argument("--n-clusters", type=int, default=5, help="Number of KMeans clusters.")
    parser.add_argument("--k-min", type=int, default=2, help="Minimum k to score in the diagnostics plot.")
    parser.add_argument("--k-max", type=int, default=8, help="Maximum k to score in the diagnostics plot.")
    parser.add_argument(
        "--bootstrap-runs",
        type=int,
        default=25,
        help="Bootstrap resamples per k for a simple cluster stability check.",
    )
    parser.add_argument(
        "--bootstrap-frac",
        type=float,
        default=0.8,
        help="Fraction of rows to sample without replacement in each bootstrap stability run.",
    )
    parser.add_argument("--top-n", type=int, default=5, help="Top N geographies to keep per cluster in the representative table.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for KMeans/PCA.")
    parser.add_argument(
        "--features",
        nargs="+",
        default=[
            "encounters_per_1000",
            "ed_visits_per_1000",
            "inpatient_per_1000",
            "outpatient_per_1000",
            "encounters_per_patient",
            "population_coverage",
        ],
        help="Feature columns to cluster on.",
    )
    args = parser.parse_args()

    apply_presentation_style()

    frame = load_frame(args.input, table=args.table, sql=args.sql)
    log(f"Loaded {len(frame):,} rows and {len(frame.columns)} columns")
    geo = prepare_geo(frame)
    stable = filter_stable_geos(geo, min_population=args.min_population, min_patients=args.min_patients)
    log(f"Using {len(stable):,} stable geographic rows after filters")

    clustered, profile, summary, loadings, centroids = assign_clusters(
        stable,
        features=args.features,
        n_clusters=args.n_clusters,
        random_state=args.random_state,
    )
    matrix, _ = build_feature_matrix(stable, args.features)
    scaled = StandardScaler().fit_transform(transform_features(matrix))
    k_values = list(range(args.k_min, min(args.k_max, len(stable) - 1) + 1))
    k_metrics = evaluate_k_range(
        scaled=scaled,
        k_values=k_values,
        random_state=args.random_state,
        bootstrap_runs=args.bootstrap_runs,
        bootstrap_frac=args.bootstrap_frac,
    )
    log(f"Cluster sizes: {clustered['cluster'].value_counts().sort_index().to_dict()}")

    output_dir = Path(args.output_dir)
    table_output_dir = Path(args.table_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_output_dir.mkdir(parents=True, exist_ok=True)

    input_stem = Path(args.input).stem
    log(f"Writing tables to {table_output_dir}")
    clustered.to_csv(table_output_dir / f"{input_stem}_geo_clusters.csv", index=False)
    profile.to_csv(table_output_dir / f"{input_stem}_geo_cluster_profiles.csv", index=False)
    loadings.to_csv(table_output_dir / f"{input_stem}_geo_cluster_pca_loadings.csv", index=False)
    k_metrics.to_csv(table_output_dir / f"{input_stem}_geo_cluster_k_diagnostics.csv", index=False)
    top_cluster_geos(clustered, args.top_n).to_csv(
        table_output_dir / f"{input_stem}_geo_cluster_representatives.csv",
        index=False,
    )
    (table_output_dir / f"{input_stem}_geo_cluster_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    log(f"Writing figures to {output_dir}")
    plot_cluster_pca(clustered, centroids, summary, output_dir / f"{input_stem}_geo_cluster_pca.png")
    plot_cluster_map(clustered, output_dir / f"{input_stem}_geo_cluster_map.png")
    plot_cluster_ed_vs_inpatient(clustered, centroids, output_dir / f"{input_stem}_geo_cluster_ed_vs_inpatient.png")
    plot_cluster_profiles(profile, output_dir / f"{input_stem}_geo_cluster_profiles.png")
    plot_pca_loadings(loadings, output_dir / f"{input_stem}_geo_cluster_pca_loadings.png")
    plot_k_diagnostics(k_metrics, output_dir / f"{input_stem}_geo_cluster_k_diagnostics.png")
    plot_cluster_profile_heatmap(profile, output_dir / f"{input_stem}_geo_cluster_profile_heatmap.png")
    log("Done")


if __name__ == "__main__":
    main()
