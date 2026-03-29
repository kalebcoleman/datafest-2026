from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def log(message: str) -> None:
    print(f"[geo_cluster_modeling] {message}", flush=True)


def load_frame(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {suffix}")


def normalize_geoid(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().replace({"None": pd.NA, "nan": pd.NA})


def aggregate_categorical_shares(frame: pd.DataFrame, group_col: str, cat_col: str, top_n: int) -> pd.DataFrame:
    working = frame[[group_col, cat_col]].copy()
    working[cat_col] = working[cat_col].fillna("Missing").astype(str).str.strip().replace("", "Missing")
    top_categories = working[cat_col].value_counts().head(top_n).index
    working[cat_col] = working[cat_col].where(working[cat_col].isin(top_categories), "Other")
    dummies = pd.get_dummies(working[cat_col], prefix=cat_col.lower(), dtype=float)
    grouped = pd.concat([working[[group_col]], dummies], axis=1).groupby(group_col, dropna=False).mean().reset_index()
    return grouped


def build_geo_model_features(patient_summary: pd.DataFrame, top_n_categories: int) -> pd.DataFrame:
    log("Aggregating patient-level features to geography")
    frame = patient_summary.copy()
    frame["GEOID"] = normalize_geoid(frame["CensusBlockGroupFipsCode"])
    frame = frame.dropna(subset=["GEOID"]).copy()
    log(f"Patients with non-missing GEOID: {len(frame):,}")

    numeric_cols = [
        "total_encounters",
        "ed_visits",
        "hospital_admissions",
        "hospital_outpatient_visits",
        "inpatient_admissions",
        "observation_visits",
        "outpatient_face_to_face_visits",
        "avg_los_minutes",
        "max_los_minutes",
        "distinct_departments",
        "distinct_providers",
        "distinct_primary_diagnoses",
        "sdoh_record_count",
        "sdoh_domain_count",
        "sdoh_answer_count",
    ]
    for col in numeric_cols:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

    frame["any_ed_visit"] = (frame["ed_visits"].fillna(0) > 0).astype(float)
    frame["any_inpatient_admission"] = (frame["inpatient_admissions"].fillna(0) > 0).astype(float)
    frame["heavy_patient_20plus"] = (frame["total_encounters"].fillna(0) >= 20).astype(float)
    frame["heavy_patient_50plus"] = (frame["total_encounters"].fillna(0) >= 50).astype(float)

    agg = (
        frame.groupby("GEOID", dropna=False)
        .agg(
            geo_patient_count=("PatientDurableKey", "size"),
            mean_total_encounters=("total_encounters", "mean"),
            median_total_encounters=("total_encounters", "median"),
            mean_ed_visits=("ed_visits", "mean"),
            mean_inpatient_admissions=("inpatient_admissions", "mean"),
            mean_outpatient_face_to_face_visits=("outpatient_face_to_face_visits", "mean"),
            mean_avg_los_minutes=("avg_los_minutes", "mean"),
            mean_distinct_departments=("distinct_departments", "mean"),
            mean_distinct_providers=("distinct_providers", "mean"),
            mean_distinct_primary_diagnoses=("distinct_primary_diagnoses", "mean"),
            mean_sdoh_record_count=("sdoh_record_count", "mean"),
            mean_sdoh_domain_count=("sdoh_domain_count", "mean"),
            mean_sdoh_answer_count=("sdoh_answer_count", "mean"),
            share_any_ed_visit=("any_ed_visit", "mean"),
            share_any_inpatient_admission=("any_inpatient_admission", "mean"),
            share_heavy_patient_20plus=("heavy_patient_20plus", "mean"),
            share_heavy_patient_50plus=("heavy_patient_50plus", "mean"),
        )
        .reset_index()
    )
    log(f"Base geography feature rows: {len(agg):,}")

    categorical_cols = [
        "PatientBirthYearBin",
        "FirstRace",
        "MaritalStatus",
        "MyChartStatus",
        "OmbEthnicity",
        "OmbRace",
        "SmokingStatus",
        "VitalStatus",
    ]
    for cat_col in categorical_cols:
        if cat_col in frame.columns:
            log(f"Adding categorical shares for {cat_col}")
            agg = agg.merge(
                aggregate_categorical_shares(frame, "GEOID", cat_col, top_n=top_n_categories),
                on="GEOID",
                how="left",
            )

    return agg


def plot_feature_importance(importance: pd.DataFrame, output_path: Path, title: str, top_n: int = 20) -> None:
    plot_data = importance.head(top_n).copy()
    plt.figure(figsize=(12, 7))
    sns.barplot(data=plot_data, x="importance", y="feature", color="#2b8cbe")
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_logistic_coefficients(coefficients: pd.DataFrame, output_path: Path, top_n: int = 12) -> None:
    positive = coefficients.sort_values("coefficient", ascending=False).head(top_n)
    negative = coefficients.sort_values("coefficient", ascending=True).head(top_n)
    plot_data = pd.concat([negative, positive], axis=0).reset_index(drop=True)
    plot_data["direction"] = np.where(plot_data["coefficient"] >= 0, "Positive", "Negative")

    plt.figure(figsize=(12, 8))
    sns.barplot(data=plot_data, x="coefficient", y="feature", hue="direction", dodge=False, palette={"Positive": "#d6604d", "Negative": "#4393c3"})
    plt.axvline(0, color="black", linewidth=1)
    plt.title("High-burden cluster drivers")
    plt.xlabel("Logistic coefficient")
    plt.ylabel("")
    plt.legend(title="")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_confusion(cm: np.ndarray, labels: list[str], output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Cluster prediction confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Model geography cluster membership and identify high-burden predictors.")
    parser.add_argument("--patient-summary", default="outputs/patient_summary.parquet", help="Path to patient_summary parquet or CSV.")
    parser.add_argument("--geo-clusters", default="outputs/tables/geo_summary_geo_clusters.csv", help="Path to geo cluster assignments CSV.")
    parser.add_argument("--output-dir", default="outputs/figures/geo_clusters", help="Directory for model figure outputs.")
    parser.add_argument("--table-output-dir", default="outputs/tables", help="Directory for model tables.")
    parser.add_argument("--top-n-categories", type=int, default=6, help="Top categories to keep per categorical predictor before grouping others.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Holdout fraction for evaluation.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")

    log(f"Loading patient summary from {args.patient_summary}")
    patient_summary = load_frame(args.patient_summary)
    log(f"Loading geo clusters from {args.geo_clusters}")
    geo_clusters = load_frame(args.geo_clusters)

    features = build_geo_model_features(patient_summary, top_n_categories=args.top_n_categories)
    geo_clusters["GEOID"] = normalize_geoid(geo_clusters["GEOID"])
    log("Joining geography features to cluster labels")
    modeling = features.merge(
        geo_clusters[["GEOID", "cluster"]],
        on="GEOID",
        how="inner",
    )
    if modeling.empty:
        raise ValueError("No overlapping GEOIDs between patient_summary aggregates and geo cluster assignments.")
    log(f"Rows available for cluster modeling: {len(modeling):,}")

    feature_cols = [col for col in modeling.columns if col not in {"GEOID", "cluster"}]
    X = modeling[feature_cols].copy()
    y = modeling["cluster"].astype(int)
    log(f"Feature count: {len(feature_cols)}")
    log(f"Cluster distribution: {y.value_counts().sort_index().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )
    log(f"Train rows: {len(X_train):,}, test rows: {len(X_test):,}")

    numeric_features = X.columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ]
    )

    rf = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", RandomForestClassifier(n_estimators=500, random_state=args.random_state, class_weight="balanced")),
        ]
    )
    log("Fitting random forest cluster classifier")
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    log(f"Random forest accuracy: {float(accuracy_score(y_test, rf_pred)):.4f}")
    log(f"Random forest macro F1: {float(f1_score(y_test, rf_pred, average='macro')):.4f}")

    log("Computing permutation feature importance")
    perm = permutation_importance(
        rf,
        X_test,
        y_test,
        n_repeats=20,
        random_state=args.random_state,
        scoring="f1_macro",
    )
    importance = pd.DataFrame(
        {
            "feature": numeric_features,
            "importance": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    log("Top random forest feature importance preview:")
    for _, row in importance.head(5).iterrows():
        log(f"  {row['feature']}: {row['importance']:.4f}")

    cluster_burden = modeling.groupby("cluster")["mean_total_encounters"].median().sort_values(ascending=False)
    high_burden_cluster = int(cluster_burden.index[0])
    y_binary = (y == high_burden_cluster).astype(int)
    log(f"High-burden reference cluster: {high_burden_cluster}")
    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X,
        y_binary,
        test_size=args.test_size,
        stratify=y_binary,
        random_state=args.random_state,
    )
    logit = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    )
    log("Fitting binary logistic model for high-burden cluster")
    logit.fit(X_train_b, y_train_b)
    logit_pred = logit.predict(X_test_b)
    log(f"High-burden logistic accuracy: {float(accuracy_score(y_test_b, logit_pred)):.4f}")
    log(f"High-burden logistic F1: {float(f1_score(y_test_b, logit_pred)):.4f}")
    coefficients = pd.DataFrame(
        {
            "feature": numeric_features,
            "coefficient": logit.named_steps["model"].coef_[0],
        }
    ).sort_values("coefficient", ascending=False).reset_index(drop=True)

    output_dir = Path(args.output_dir)
    table_output_dir = Path(args.table_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_output_dir.mkdir(parents=True, exist_ok=True)

    log(f"Writing tables to {table_output_dir}")
    modeling.to_csv(table_output_dir / "geo_cluster_model_features.csv", index=False)
    importance.to_csv(table_output_dir / "geo_cluster_rf_feature_importance.csv", index=False)
    coefficients.to_csv(table_output_dir / "geo_cluster_high_burden_logit_coefficients.csv", index=False)

    summary = {
        "rows_modeled": int(len(modeling)),
        "n_features": int(len(feature_cols)),
        "rf_accuracy": float(accuracy_score(y_test, rf_pred)),
        "rf_macro_f1": float(f1_score(y_test, rf_pred, average="macro")),
        "rf_classification_report": classification_report(y_test, rf_pred, output_dict=True),
        "high_burden_cluster": high_burden_cluster,
        "high_burden_logit_accuracy": float(accuracy_score(y_test_b, logit_pred)),
        "high_burden_logit_f1": float(f1_score(y_test_b, logit_pred)),
    }
    (table_output_dir / "geo_cluster_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log(f"Writing figures to {output_dir}")
    plot_feature_importance(
        importance,
        output_dir / "geo_cluster_rf_feature_importance.png",
        title="Top predictors of geography cluster membership",
    )
    plot_logistic_coefficients(
        coefficients,
        output_dir / "geo_cluster_high_burden_coefficients.png",
    )
    labels = [str(label) for label in sorted(y.unique())]
    cm = confusion_matrix(y_test, rf_pred, labels=sorted(y.unique()))
    plot_confusion(cm, labels, output_dir / "geo_cluster_confusion_matrix.png")
    log("Done")


if __name__ == "__main__":
    main()
