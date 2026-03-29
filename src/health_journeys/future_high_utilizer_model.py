from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RUN_START = perf_counter()


def log(message: str) -> None:
    wall = datetime.now().strftime("%H:%M:%S")
    elapsed = perf_counter() - RUN_START
    print(f"[{wall} +{elapsed:7.1f}s] [future_high_utilizer_model] {message}", flush=True)


def load_frame(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    log(f"Reading input file {path} ({suffix})")
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False, usecols=columns)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path, columns=columns)
    raise ValueError(f"Unsupported input format: {suffix}")


def first_non_null(series: pd.Series):
    non_null = series.dropna()
    return None if non_null.empty else non_null.iloc[0]


def build_model_frame(frame: pd.DataFrame, top_share: float, max_encounters: int) -> tuple[pd.DataFrame, dict]:
    log("Preparing dates and sorting encounters within patient")
    frame = frame.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce", format="%m/%d/%y")
    frame = frame.dropna(subset=["PatientDurableKey", "Date"]).copy()
    frame = frame.sort_values(["PatientDurableKey", "Date"]).reset_index(drop=True)
    frame["encounter_rank"] = frame.groupby("PatientDurableKey").cumcount() + 1
    log(f"Rows after dropping missing patient/date: {len(frame):,}")

    log("Computing patient total utilization labels")
    patient_totals = (
        frame.groupby("PatientDurableKey", dropna=False)
        .agg(
            patient_total_encounters=("PatientDurableKey", "size"),
            first_encounter_date=("Date", "min"),
            last_encounter_date=("Date", "max"),
        )
        .reset_index()
    )
    patient_totals["followup_days_after_first"] = (
        patient_totals["last_encounter_date"] - patient_totals["first_encounter_date"]
    ).dt.days

    n_patients = len(patient_totals)
    top_n = max(1, int(n_patients * top_share))
    threshold = int(
        patient_totals.sort_values("patient_total_encounters", ascending=False)
        .iloc[top_n - 1]["patient_total_encounters"]
    )
    patient_totals["high_utilizer_top_share"] = (
        patient_totals["patient_total_encounters"] >= threshold
    ).astype(int)
    log(f"Total patients: {n_patients:,}")
    log(f"Top-share threshold: {threshold} total encounters")
    log(f"Labeled high utilizers: {int(patient_totals['high_utilizer_top_share'].sum()):,}")

    log(f"Extracting first-{max_encounters}-encounter features")
    prefix = frame.loc[frame["encounter_rank"] <= max_encounters].copy()
    log(f"Rows retained in first-{max_encounters}-encounter window: {len(prefix):,}")

    encounter_fields = [
        "Date",
        "IsEdVisit",
        "IsHospitalAdmission",
        "IsHospitalOutpatientVisit",
        "IsInpatientAdmission",
        "IsObservation",
        "IsOutpatientFaceToFaceVisit",
        "length_of_stay_minutes",
        "DepartmentKey",
        "ProviderDurableKey",
        "PrimaryDiagnosisKey",
        "DiagnosisName",
        "DiagnosisGroupName",
        "DiagnosisValue",
    ]
    prefix_wide = (
        prefix[["PatientDurableKey", "encounter_rank", *encounter_fields]]
        .set_index(["PatientDurableKey", "encounter_rank"])
        .unstack("encounter_rank")
    )
    prefix_wide.columns = [f"enc{enc_idx}_{field}" for field, enc_idx in prefix_wide.columns]
    prefix_wide = prefix_wide.reset_index()

    demographics = (
        prefix.loc[prefix["encounter_rank"] == 1, [
            "PatientDurableKey",
            "PatientBirthYearBin",
            "FirstRace",
            "MaritalStatus",
            "MyChartStatus",
            "OmbEthnicity",
            "OmbRace",
            "SmokingStatus",
            "VitalStatus",
            "CensusBlockGroupFipsCode",
        ]]
        .rename(
            columns={
                "PatientBirthYearBin": "first_birth_year_bin",
                "FirstRace": "first_race",
                "MaritalStatus": "first_marital_status",
                "MyChartStatus": "first_mychart_status",
                "OmbEthnicity": "first_ethnicity",
                "OmbRace": "first_omb_race",
                "SmokingStatus": "first_smoking_status",
                "VitalStatus": "first_vital_status",
                "CensusBlockGroupFipsCode": "first_census_block_group",
            }
        )
        .reset_index(drop=True)
    )

    prefix_summary = (
        prefix.groupby("PatientDurableKey", dropna=False)
        .agg(
            observed_prefix_encounters=("encounter_rank", "max"),
            prefix_first_date=("Date", "min"),
            prefix_last_date=("Date", "max"),
            prefix_ed_visit_count=("IsEdVisit", "sum"),
            prefix_hospital_admission_count=("IsHospitalAdmission", "sum"),
            prefix_outpatient_visit_count=("IsHospitalOutpatientVisit", "sum"),
            prefix_inpatient_admission_count=("IsInpatientAdmission", "sum"),
            prefix_observation_count=("IsObservation", "sum"),
            prefix_face_to_face_count=("IsOutpatientFaceToFaceVisit", "sum"),
            prefix_total_length_of_stay_minutes=("length_of_stay_minutes", "sum"),
            prefix_distinct_departments=("DepartmentKey", lambda s: s.dropna().nunique()),
            prefix_distinct_providers=("ProviderDurableKey", lambda s: s.dropna().nunique()),
            prefix_distinct_diagnoses=("PrimaryDiagnosisKey", lambda s: s.dropna().nunique()),
        )
        .reset_index()
    )
    prefix_summary["prefix_days_span"] = (
        prefix_summary["prefix_last_date"] - prefix_summary["prefix_first_date"]
    ).dt.days

    model_df = prefix_wide.merge(demographics, on="PatientDurableKey", how="left")
    model_df = model_df.merge(prefix_summary, on="PatientDurableKey", how="left")
    model_df = model_df.merge(patient_totals, on="PatientDurableKey", how="inner")

    for encounter_idx in range(1, max_encounters + 1):
        date_col = f"enc{encounter_idx}_Date"
        if date_col in model_df.columns:
            model_df[f"enc{encounter_idx}_year"] = model_df[date_col].dt.year
            model_df[f"enc{encounter_idx}_month"] = model_df[date_col].dt.month
            model_df[f"enc{encounter_idx}_weekday"] = model_df[date_col].dt.weekday

    if {"enc1_Date", "enc2_Date"}.issubset(model_df.columns):
        model_df["days_between_enc1_enc2"] = (model_df["enc2_Date"] - model_df["enc1_Date"]).dt.days
    if {"enc2_Date", "enc3_Date"}.issubset(model_df.columns):
        model_df["days_between_enc2_enc3"] = (model_df["enc3_Date"] - model_df["enc2_Date"]).dt.days
    if {"enc1_Date", "enc3_Date"}.issubset(model_df.columns):
        model_df["days_between_enc1_enc3"] = (model_df["enc3_Date"] - model_df["enc1_Date"]).dt.days

    log(f"Patient model frame rows: {len(model_df):,}")

    report = {
        "patients_modeled": int(n_patients),
        "max_encounters_used_as_predictors": int(max_encounters),
        "patients_with_at_least_max_encounters": int((patient_totals["patient_total_encounters"] >= max_encounters).sum()),
        "top_share_requested": float(top_share),
        "nominal_top_n_patients": int(top_n),
        "high_utilizer_total_encounter_threshold": threshold,
        "actual_high_utilizer_patients": int(model_df["high_utilizer_top_share"].sum()),
        "actual_high_utilizer_share": float(model_df["high_utilizer_top_share"].mean()),
        "leakage_guardrail": "Only fields from encounters up to the configured max encounter count are used as predictors; total utilization is used only for the label.",
    }
    return model_df, report


def plot_feature_importance(importance: pd.DataFrame, output_path: Path, max_encounters: int, top_n: int = 20) -> None:
    plot_data = importance.head(top_n).copy()
    plt.figure(figsize=(12, 7))
    sns.barplot(data=plot_data, x="importance", y="feature", color="#2b8cbe")
    plt.title(f"Top predictors of high-utilizer status using first {max_encounters} encounters")
    plt.xlabel("Random forest feature importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict whether patients become top-share high utilizers using only their first k encounters."
    )
    parser.add_argument("--input", default="outputs/encounter_enriched.parquet", help="Path to encounter_enriched parquet or CSV.")
    parser.add_argument("--output-dir", default="outputs/figures/utilization", help="Directory for figure outputs.")
    parser.add_argument("--table-output-dir", default="outputs/tables", help="Directory for table outputs.")
    parser.add_argument("--top-share", type=float, default=0.10, help="Top share of patients to label as high utilizers.")
    parser.add_argument("--max-encounters", type=int, default=3, help="Maximum number of earliest encounters to use as predictors.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of folds for stratified cross-validation.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")

    columns = [
        "PatientDurableKey",
        "Date",
        "IsEdVisit",
        "IsHospitalAdmission",
        "IsHospitalOutpatientVisit",
        "IsInpatientAdmission",
        "IsObservation",
        "IsOutpatientFaceToFaceVisit",
        "length_of_stay_minutes",
        "DepartmentKey",
        "ProviderDurableKey",
        "PrimaryDiagnosisKey",
        "DiagnosisName",
        "DiagnosisGroupName",
        "DiagnosisValue",
        "PatientBirthYearBin",
        "FirstRace",
        "MaritalStatus",
        "MyChartStatus",
        "OmbEthnicity",
        "OmbRace",
        "SmokingStatus",
        "VitalStatus",
        "CensusBlockGroupFipsCode",
    ]
    log(f"Loading encounter data from {args.input}")
    frame = load_frame(args.input, columns=columns)
    log(f"Loaded encounter rows: {len(frame):,}")
    log(f"Columns loaded: {len(frame.columns)}")
    model_df, report = build_model_frame(frame, top_share=args.top_share, max_encounters=args.max_encounters)

    feature_cols = [
        col for col in model_df.columns
        if col not in {
            "PatientDurableKey",
            "prefix_first_date",
            "prefix_last_date",
            "first_encounter_date",
            "last_encounter_date",
            "followup_days_after_first",
            "patient_total_encounters",
            "high_utilizer_top_share",
        }
    ]
    X = model_df[feature_cols].copy()
    y = model_df["high_utilizer_top_share"].astype(int)
    log(f"Feature columns before encoding: {len(feature_cols)}")
    log(f"Positive class rate: {float(y.mean()):.3f}")

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]
    log(f"Numeric features: {len(numeric_features)}")
    log(f"Categorical features: {len(categorical_features)}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    log("Building preprocessing pipeline and random forest")
    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("rf", RandomForestClassifier(n_estimators=300, random_state=args.random_state, class_weight="balanced", n_jobs=-1, verbose=1)),
        ]
    )

    cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_state)
    log(f"Starting {args.n_splits}-fold stratified cross-validation")
    fold_rows: list[dict] = []
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]
        log(
            f"Fold {fold_idx}/{args.n_splits}: "
            f"train_rows={len(train_idx):,}, test_rows={len(test_idx):,}, "
            f"train_pos_rate={float(y_train.mean()):.3f}, test_pos_rate={float(y_test.mean()):.3f}"
        )
        log(f"Fold {fold_idx}: fitting preprocessing + random forest")
        model.fit(X_train, y_train)
        log(f"Fold {fold_idx}: scoring holdout set")
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        fold_metrics = {
            "fold": fold_idx,
            "accuracy": float((pred == y_test).mean()),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "average_precision": float(average_precision_score(y_test, proba)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
        }
        fold_rows.append(fold_metrics)
        log(
            f"Fold {fold_idx} metrics: "
            f"accuracy={fold_metrics['accuracy']:.4f}, "
            f"roc_auc={fold_metrics['roc_auc']:.4f}, "
            f"avg_precision={fold_metrics['average_precision']:.4f}, "
            f"recall={fold_metrics['recall']:.4f}, "
            f"precision={fold_metrics['precision']:.4f}, "
            f"f1={fold_metrics['f1']:.4f}"
        )
    cv_results = pd.DataFrame(fold_rows)
    for metric in ["accuracy", "roc_auc", "average_precision", "recall", "precision", "f1"]:
        log(f"{metric}: mean={float(cv_results[metric].mean()):.4f}, std={float(cv_results[metric].std(ddof=0)):.4f}")

    log("Fitting final random forest on all patients")
    model.fit(X, y)
    log("Final model fit complete")
    feature_names = model.named_steps["prep"].get_feature_names_out()
    log(f"Encoded feature count: {len(feature_names)}")

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.named_steps["rf"].feature_importances_,
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    log("Top feature importance preview:")
    for _, row in importance.head(5).iterrows():
        log(f"  {row['feature']}: {row['importance']:.4f}")

    output_dir = Path(args.output_dir)
    table_output_dir = Path(args.table_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_output_dir.mkdir(parents=True, exist_ok=True)

    log(f"Writing tables to {table_output_dir}")
    model_df.to_csv(table_output_dir / "future_high_utilizer_model_frame.csv", index=False)
    importance.to_csv(table_output_dir / "future_high_utilizer_rf_feature_importance.csv", index=False)
    cv_results.to_csv(table_output_dir / "future_high_utilizer_cv_folds.csv", index=False)

    cv_summary = {
        metric: {
            "mean": float(cv_results[metric].mean()),
            "std": float(cv_results[metric].std(ddof=0)),
            "fold_values": [float(v) for v in cv_results[metric].tolist()],
        }
        for metric in ["accuracy", "roc_auc", "average_precision", "recall", "precision", "f1"]
    }
    report["cv_metrics"] = cv_summary
    report["n_features_after_encoding"] = int(len(feature_names))
    (table_output_dir / "future_high_utilizer_model_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    log("Model summary JSON written")

    log(f"Writing figures to {output_dir}")
    plot_feature_importance(
        importance,
        output_dir / "future_high_utilizer_rf_feature_importance.png",
        max_encounters=args.max_encounters,
    )
    log("Done")


if __name__ == "__main__":
    main()
