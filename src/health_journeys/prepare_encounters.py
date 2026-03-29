from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


CANDIDATE_COLUMNS = {
    "patient_id": [
        "PatientDurableKey",
        "PatientKey",
        "PATIENT_DURABLE_KEY",
        "patient_id",
        "patient_key",
        "PatientID",
    ],
    "encounter_id": [
        "EncounterDurableKey",
        "EncounterKey",
        "EncounterEpicCsn",
        "PATIENT_ENC_CSN_ID",
        "encounter_id",
        "EncounterID",
    ],
    "encounter_date": [
        "EncounterDate",
        "EncounterDateTime",
        "ContactDate",
        "VisitDate",
        "visit_date",
        "encounter_date",
    ],
    "provider_id": [
        "AttendingProviderDurableKey",
        "ProviderDurableKey",
        "provider_id",
        "ProviderID",
    ],
    "department": [
        "DepartmentName",
        "DEPARTMENT_NAME",
        "department_name",
        "department",
    ],
    "encounter_type": [
        "EncounterType",
        "VisitType",
        "visit_type",
        "encounter_type",
    ],
    "diagnosis": [
        "PrimaryDiagnosisName",
        "PrimaryDiagnosisCode",
        "DiagnosisName",
        "diagnosis_name",
        "diagnosis_code",
    ],
}


def resolve_column(frame: pd.DataFrame, explicit: str | None, logical_name: str) -> str:
    if explicit:
        if explicit not in frame.columns:
            raise KeyError(f"Column '{explicit}' was requested for {logical_name} but is not present.")
        return explicit

    for candidate in CANDIDATE_COLUMNS[logical_name]:
        if candidate in frame.columns:
            return candidate

    raise KeyError(
        f"Could not infer {logical_name}. Pass --{logical_name.replace('_', '-')} explicitly. "
        f"Available columns start with: {list(frame.columns[:15])}"
    )


def build_report(frame: pd.DataFrame, inferred_columns: dict[str, str], max_date: pd.Timestamp) -> dict:
    patient_col = "patient_id"
    encounter_col = "encounter_id"
    date_col = "encounter_date"

    duplicate_encounter_rows = int(frame.duplicated(subset=[encounter_col]).sum())
    exact_duplicate_rows = int(frame.duplicated().sum())
    parsed_dates = int(frame[date_col].notna().sum())

    report = {
        "row_count": int(len(frame)),
        "unique_patients": int(frame[patient_col].nunique(dropna=True)),
        "unique_encounters": int(frame[encounter_col].nunique(dropna=True)),
        "duplicate_encounter_id_rows": duplicate_encounter_rows,
        "exact_duplicate_rows": exact_duplicate_rows,
        "parsed_encounter_dates": parsed_dates,
        "min_encounter_date": None if frame[date_col].dropna().empty else str(frame[date_col].min()),
        "max_encounter_date": None if frame[date_col].dropna().empty else str(max_date),
    }

    for logical_name, column_name in inferred_columns.items():
        report[f"column_{logical_name}"] = column_name

    return report


def prepare_encounters(
    input_path: str | Path,
    patient_id: str | None = None,
    encounter_id: str | None = None,
    encounter_date: str | None = None,
    date_format: str | None = None,
    provider_id: str | None = None,
    department: str | None = None,
    encounter_type: str | None = None,
    diagnosis: str | None = None,
    long_gap_days: int = 90,
    dedupe_exact_rows: bool = False,
) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(input_path, low_memory=False)

    inferred_columns = {
        "patient_id": resolve_column(frame, patient_id, "patient_id"),
        "encounter_id": resolve_column(frame, encounter_id, "encounter_id"),
        "encounter_date": resolve_column(frame, encounter_date, "encounter_date"),
    }

    optional_args = {
        "provider_id": provider_id,
        "department": department,
        "encounter_type": encounter_type,
        "diagnosis": diagnosis,
    }
    for logical_name, explicit_value in optional_args.items():
        try:
            inferred_columns[logical_name] = resolve_column(frame, explicit_value, logical_name)
        except KeyError:
            continue

    rename_map = {source: target for target, source in inferred_columns.items()}
    prepared = frame.rename(columns=rename_map).copy()

    prepared["encounter_date"] = pd.to_datetime(
        prepared["encounter_date"],
        errors="coerce",
        format=date_format,
    )
    prepared = prepared.dropna(subset=["patient_id", "encounter_id", "encounter_date"]).copy()

    if dedupe_exact_rows:
        prepared = prepared.drop_duplicates()

    prepared = prepared.sort_values(["patient_id", "encounter_date", "encounter_id"]).reset_index(drop=True)
    prepared["encounter_sequence"] = prepared.groupby("patient_id").cumcount() + 1
    prepared["prev_encounter_date"] = prepared.groupby("patient_id")["encounter_date"].shift(1)
    prepared["next_encounter_date"] = prepared.groupby("patient_id")["encounter_date"].shift(-1)
    prepared["days_since_prev"] = (prepared["encounter_date"] - prepared["prev_encounter_date"]).dt.days
    prepared["days_to_next"] = (prepared["next_encounter_date"] - prepared["encounter_date"]).dt.days

    max_date = prepared["encounter_date"].max()
    prepared["days_until_dataset_end"] = (max_date - prepared["encounter_date"]).dt.days
    prepared["censored_30d"] = prepared["days_until_dataset_end"] < 30
    prepared["censored_long_gap"] = prepared["days_until_dataset_end"] < long_gap_days

    prepared["return_30d"] = (
        prepared["days_to_next"].notna()
        & (prepared["days_to_next"] >= 0)
        & (prepared["days_to_next"] <= 30)
    )
    prepared["long_gap"] = prepared["days_to_next"].notna() & (prepared["days_to_next"] > long_gap_days)

    prepared["return_30d"] = prepared["return_30d"].astype("Int64")
    prepared.loc[prepared["censored_30d"], "return_30d"] = pd.NA
    prepared["long_gap"] = prepared["long_gap"].astype("Int64")
    prepared.loc[prepared["censored_long_gap"], "long_gap"] = pd.NA

    prepared["encounter_id_duplicate_flag"] = prepared.duplicated(
        subset=["encounter_id"], keep=False
    )
    prepared["same_day_patient_flag"] = prepared.duplicated(
        subset=["patient_id", "encounter_date"], keep=False
    )

    report = build_report(prepared, inferred_columns, max_date)
    report["rows_after_dropna"] = int(len(prepared))
    report["patients_with_multiple_encounters"] = int(
        (prepared.groupby("patient_id")["encounter_id"].size() > 1).sum()
    )
    report["return_30d_positive_rows"] = int(prepared["return_30d"].fillna(0).sum())
    report["long_gap_positive_rows"] = int(prepared["long_gap"].fillna(0).sum())
    report["censored_30d_rows"] = int(prepared["censored_30d"].sum())
    report["censored_long_gap_rows"] = int(prepared["censored_long_gap"].sum())

    return prepared, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean encounters, verify keys, sort within patient, and create return/gap labels."
    )
    parser.add_argument("--input", required=True, help="Path to encounters.csv")
    parser.add_argument(
        "--output",
        default="outputs/tables/encounters_prepared.csv",
        help="Output CSV path for the cleaned encounter table.",
    )
    parser.add_argument(
        "--report",
        default="outputs/tables/encounters_prepared_report.json",
        help="Output JSON path for QA summary.",
    )
    parser.add_argument("--patient-id", default=None, help="Patient ID column name.")
    parser.add_argument("--encounter-id", default=None, help="Encounter ID column name.")
    parser.add_argument("--encounter-date", default=None, help="Encounter date column name.")
    parser.add_argument(
        "--date-format",
        default=None,
        help="Optional datetime format string for the encounter date column, for example %%Y-%%m-%%d.",
    )
    parser.add_argument("--provider-id", default=None, help="Optional provider ID column name.")
    parser.add_argument("--department", default=None, help="Optional department column name.")
    parser.add_argument("--encounter-type", default=None, help="Optional encounter type column name.")
    parser.add_argument("--diagnosis", default=None, help="Optional diagnosis column name.")
    parser.add_argument(
        "--long-gap-days",
        type=int,
        default=90,
        help="Threshold in days for the long-gap label.",
    )
    parser.add_argument(
        "--dedupe-exact-rows",
        action="store_true",
        help="Drop exact duplicate rows before feature creation.",
    )
    args = parser.parse_args()

    prepared, report = prepare_encounters(
        input_path=args.input,
        patient_id=args.patient_id,
        encounter_id=args.encounter_id,
        encounter_date=args.encounter_date,
        date_format=args.date_format,
        provider_id=args.provider_id,
        department=args.department,
        encounter_type=args.encounter_type,
        diagnosis=args.diagnosis,
        long_gap_days=args.long_gap_days,
        dedupe_exact_rows=args.dedupe_exact_rows,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
