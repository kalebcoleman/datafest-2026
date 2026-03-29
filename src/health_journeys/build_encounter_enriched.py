from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from health_journeys.prepare_encounters import prepare_encounters


def _safe_read_csv(path: str | Path, usecols: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, usecols=usecols, low_memory=False)


def dedupe_dimension(frame: pd.DataFrame, key: str) -> tuple[pd.DataFrame, int]:
    duplicate_key_rows = int(frame.duplicated(subset=[key], keep=False).sum())
    deduped = frame.drop_duplicates(subset=[key], keep="first").copy()
    return deduped, duplicate_key_rows


def summarize_diagnosis(diagnosis_path: str | Path) -> tuple[pd.DataFrame, dict]:
    diagnosis = _safe_read_csv(
        diagnosis_path,
        ["DiagnosisKey", "GroupName", "GroupCode", "DiagnosisName", "DiagnosisValue"],
    ).rename(columns={"DiagnosisKey": "diagnosis"})

    summary = (
        diagnosis.groupby("diagnosis", dropna=False)
        .agg(
            diagnosis_row_count=("diagnosis", "size"),
            diagnosis_group_name_nunique=("GroupName", lambda s: s.nunique(dropna=True)),
            diagnosis_group_code_nunique=("GroupCode", lambda s: s.nunique(dropna=True)),
            diagnosis_name_nunique=("DiagnosisName", lambda s: s.nunique(dropna=True)),
            diagnosis_value_nunique=("DiagnosisValue", lambda s: s.nunique(dropna=True)),
        )
        .reset_index()
    )
    summary["diagnosis_metadata_conflict_flag"] = (
        (summary["diagnosis_group_name_nunique"] > 1)
        | (summary["diagnosis_group_code_nunique"] > 1)
        | (summary["diagnosis_name_nunique"] > 1)
        | (summary["diagnosis_value_nunique"] > 1)
    ).astype(int)

    report = {
        "diagnosis_key_count": int(summary["diagnosis"].nunique(dropna=True)),
        "diagnosis_duplicate_key_rows_in_source": int(summary["diagnosis_row_count"].sub(1).clip(lower=0).sum()),
        "diagnosis_conflicting_metadata_keys": int(summary["diagnosis_metadata_conflict_flag"].sum()),
    }
    return summary, report


def summarize_sdoh(sdoh_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sdoh = _safe_read_csv(
        sdoh_path,
        ["EncounterKey", "PatientDurableKey", "Domain", "DisplayName", "AnswerText"],
    )

    sdoh["has_sdoh_answer"] = sdoh["AnswerText"].notna() & (sdoh["AnswerText"].astype(str).str.strip() != "")

    encounter_summary = (
        sdoh.groupby("EncounterKey", dropna=False)
        .agg(
            sdoh_question_count=("DisplayName", "size"),
            sdoh_answered_count=("has_sdoh_answer", "sum"),
            sdoh_domain_count=("Domain", lambda s: s.nunique(dropna=True)),
        )
        .reset_index()
        .rename(columns={"EncounterKey": "encounter_id"})
    )

    domain_counts = (
        sdoh.dropna(subset=["Domain"])
        .assign(domain_clean=lambda df: df["Domain"].astype(str).str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))
        .groupby(["EncounterKey", "domain_clean"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .rename(columns={"EncounterKey": "encounter_id"})
    )
    if "encounter_id" in domain_counts.columns:
        rename_map = {
            col: f"sdoh_domain_{col}_count"
            for col in domain_counts.columns
            if col != "encounter_id"
        }
        domain_counts = domain_counts.rename(columns=rename_map)

    patient_summary = (
        sdoh.groupby("PatientDurableKey", dropna=False)
        .agg(
            patient_sdoh_question_count=("DisplayName", "size"),
            patient_sdoh_answered_count=("has_sdoh_answer", "sum"),
            patient_sdoh_domain_count=("Domain", lambda s: s.nunique(dropna=True)),
        )
        .reset_index()
        .rename(columns={"PatientDurableKey": "patient_id"})
    )

    encounter_summary = encounter_summary.merge(domain_counts, on="encounter_id", how="left")
    return encounter_summary, patient_summary


def build_encounter_enriched(
    encounters_path: str | Path,
    patients_path: str | Path,
    providers_path: str | Path,
    diagnosis_path: str | Path,
    departments_path: str | Path,
    sdoh_path: str | Path | None = None,
    date_format: str | None = None,
    long_gap_days: int = 90,
) -> tuple[pd.DataFrame, dict]:
    encounters, encounter_report = prepare_encounters(
        input_path=encounters_path,
        patient_id="PatientDurableKey",
        encounter_id="EncounterKey",
        encounter_date="Date",
        date_format=date_format,
        provider_id="AttendingProviderDurableKey",
        department="DepartmentKey",
        encounter_type="VisitTypeDescription",
        diagnosis="PrimaryDiagnosisKey",
        long_gap_days=long_gap_days,
    )

    patient_cols = [
        "DurableKey",
        "PatientBirthYearBin",
        "SexAssignedAtBirth",
        "OmbRace",
        "OmbEthnicity",
        "MaritalStatus",
        "SmokingStatus",
        "MyChartStatus",
        "CensusBlockGroupFipsCode",
    ]
    patients = _safe_read_csv(patients_path, patient_cols).rename(
        columns={
            "DurableKey": "patient_id",
            "PatientBirthYearBin": "patient_birth_year_bin",
            "SexAssignedAtBirth": "sex_assigned_at_birth",
            "OmbRace": "race",
            "OmbEthnicity": "ethnicity",
            "MaritalStatus": "marital_status",
            "SmokingStatus": "smoking_status",
            "MyChartStatus": "mychart_status",
            "CensusBlockGroupFipsCode": "census_block_group_fips",
        }
    )
    patients, patient_duplicate_key_rows = dedupe_dimension(patients, "patient_id")

    provider_cols = ["DurableKey", "ClinicianTitle", "PrimaryDepartment", "PrimarySpecialty", "Type"]
    providers = _safe_read_csv(providers_path, provider_cols).rename(
        columns={
            "DurableKey": "provider_id",
            "ClinicianTitle": "provider_title",
            "PrimaryDepartment": "provider_primary_department",
            "PrimarySpecialty": "provider_primary_specialty",
            "Type": "provider_type",
        }
    )
    providers, provider_duplicate_key_rows = dedupe_dimension(providers, "provider_id")

    diagnosis_summary, diagnosis_report = summarize_diagnosis(diagnosis_path)

    department_cols = [
        "DepartmentKey",
        "DepartmentName",
        "DepartmentSpecialty",
        "DepartmentType",
        "County",
        "PostalCode",
    ]
    departments = _safe_read_csv(departments_path, department_cols).rename(
        columns={
            "DepartmentKey": "department",
            "DepartmentName": "department_name",
            "DepartmentSpecialty": "department_specialty",
            "DepartmentType": "department_type",
            "County": "department_county",
            "PostalCode": "department_postal_code",
        }
    )
    departments, department_duplicate_key_rows = dedupe_dimension(departments, "department")

    enriched = encounters.merge(
        patients.assign(patient_match_missing=0),
        on="patient_id",
        how="left",
    )
    enriched["patient_match_missing"] = enriched["patient_match_missing"].fillna(1).astype(int)

    enriched = enriched.merge(
        providers.assign(provider_match_missing=0),
        on="provider_id",
        how="left",
    )
    enriched["provider_match_missing"] = enriched["provider_match_missing"].fillna(1).astype(int)

    enriched = enriched.merge(
        diagnosis_summary.assign(diagnosis_match_missing=0),
        on="diagnosis",
        how="left",
    )
    enriched["diagnosis_match_missing"] = enriched["diagnosis_match_missing"].fillna(1).astype(int)

    enriched = enriched.merge(
        departments.assign(department_match_missing=0),
        on="department",
        how="left",
    )
    enriched["department_match_missing"] = enriched["department_match_missing"].fillna(1).astype(int)

    if sdoh_path:
        encounter_sdoh, patient_sdoh = summarize_sdoh(sdoh_path)

        encounter_sdoh_cols = [
            col for col in encounter_sdoh.columns if col == "encounter_id" or col.startswith("sdoh_")
        ]
        patient_sdoh_cols = [
            col for col in patient_sdoh.columns if col == "patient_id" or col.startswith("patient_sdoh_")
        ]

        enriched = enriched.merge(encounter_sdoh[encounter_sdoh_cols], on="encounter_id", how="left")
        enriched = enriched.merge(
            patient_sdoh[patient_sdoh_cols].drop_duplicates(subset=["patient_id"]),
            on="patient_id",
            how="left",
        )

    report = {
        "row_count": int(len(enriched)),
        "unique_encounters": int(enriched["encounter_id"].nunique(dropna=True)),
        "unique_patients": int(enriched["patient_id"].nunique(dropna=True)),
        "patient_duplicate_key_rows_in_source": patient_duplicate_key_rows,
        "provider_duplicate_key_rows_in_source": provider_duplicate_key_rows,
        "diagnosis_duplicate_key_rows_in_source": diagnosis_report["diagnosis_duplicate_key_rows_in_source"],
        "diagnosis_conflicting_metadata_keys": diagnosis_report["diagnosis_conflicting_metadata_keys"],
        "department_duplicate_key_rows_in_source": department_duplicate_key_rows,
        "patient_match_missing_rows": int(enriched["patient_match_missing"].sum()),
        "provider_match_missing_rows": int(enriched["provider_match_missing"].sum()),
        "diagnosis_match_missing_rows": int(enriched["diagnosis_match_missing"].sum()),
        "department_match_missing_rows": int(enriched["department_match_missing"].sum()),
        "return_30d_non_null_rows": int(enriched["return_30d"].notna().sum()),
        "long_gap_non_null_rows": int(enriched["long_gap"].notna().sum()),
        "return_30d_positive_rows": int(enriched["return_30d"].fillna(0).sum()),
        "long_gap_positive_rows": int(enriched["long_gap"].fillna(0).sum()),
        "encounter_report": encounter_report,
    }

    return enriched, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a modeling-focused encounter_enriched table from local CSV files."
    )
    parser.add_argument("--encounters", required=True, help="Path to encounters.csv")
    parser.add_argument("--patients", required=True, help="Path to patients.csv")
    parser.add_argument("--providers", required=True, help="Path to providers.csv")
    parser.add_argument("--diagnosis", required=True, help="Path to diagnosis.csv")
    parser.add_argument("--departments", required=True, help="Path to departments.csv")
    parser.add_argument("--sdoh", default=None, help="Optional path to social_determinants.csv")
    parser.add_argument(
        "--date-format",
        default=None,
        help="Optional datetime format string for encounters.Date, for example %%Y-%%m-%%d.",
    )
    parser.add_argument(
        "--output",
        default="outputs/tables/encounter_enriched.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--report",
        default="outputs/tables/encounter_enriched_report.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--long-gap-days",
        type=int,
        default=90,
        help="Threshold in days for the long-gap label.",
    )
    args = parser.parse_args()

    enriched, report = build_encounter_enriched(
        encounters_path=args.encounters,
        patients_path=args.patients,
        providers_path=args.providers,
        diagnosis_path=args.diagnosis,
        departments_path=args.departments,
        sdoh_path=args.sdoh,
        date_format=args.date_format,
        long_gap_days=args.long_gap_days,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
