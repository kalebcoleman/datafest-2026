from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


SUPPORTED_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".parquet",
    ".xlsx",
    ".xls",
    ".json",
    ".jsonl",
}


def discover_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]

    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    return sorted(
        file_path
        for file_path in path.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def read_preview(path: Path, sample_rows: int) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path, nrows=sample_rows, low_memory=False)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t", nrows=sample_rows, low_memory=False)
    if suffix == ".parquet":
        return pd.read_parquet(path).head(sample_rows)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, nrows=sample_rows)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, nrows=sample_rows)

    raise ValueError(f"Unsupported file type: {suffix}")


def summarize_file(path: Path, sample_rows: int) -> dict:
    frame = read_preview(path, sample_rows=sample_rows)

    columns = []
    for column in frame.columns:
        series = frame[column]
        columns.append(
            {
                "name": str(column),
                "dtype": str(series.dtype),
                "non_null_in_sample": int(series.notna().sum()),
                "sample_unique_values": int(series.nunique(dropna=True)),
            }
        )

    return {
        "file": str(path),
        "rows_sampled": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns": columns,
    }


def format_report(report: list[dict]) -> str:
    lines: list[str] = []

    for file_report in report:
        lines.append(f"\n=== {file_report['file']} ===")
        lines.append(
            f"sampled_rows={file_report['rows_sampled']} columns={file_report['column_count']}"
        )

        for column in file_report["columns"]:
            lines.append(
                f"- {column['name']} | dtype={column['dtype']} | "
                f"non_null_in_sample={column['non_null_in_sample']} | "
                f"sample_unique_values={column['sample_unique_values']}"
            )

    return "\n".join(lines).lstrip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect variable names and a small schema preview for one file or an entire data folder."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default="data",
        help="File or directory to inspect. Defaults to ./data",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=50,
        help="How many rows to sample per file when estimating dtypes and completeness.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to save the full report as JSON.",
    )
    args = parser.parse_args()

    input_path = Path(args.path).expanduser()
    if not input_path.exists() and args.path == "data":
        input_path = Path(".")

    files = discover_files(input_path)
    if not files:
        raise FileNotFoundError(
            f"No supported data files were found under: {input_path.resolve()}"
        )

    report: list[dict] = []
    failures: list[dict] = []

    for file_path in files:
        try:
            report.append(summarize_file(file_path, sample_rows=args.sample_rows))
        except Exception as exc:  # pragma: no cover - defensive CLI behavior
            failures.append({"file": str(file_path), "error": str(exc)})

    print(format_report(report))

    if failures:
        print("\n=== skipped_files ===")
        for failure in failures:
            print(f"- {failure['file']} | error={failure['error']}")

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"files": report, "skipped_files": failures}
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
