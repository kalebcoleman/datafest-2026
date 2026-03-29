from __future__ import annotations

import argparse
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd


def log(message: str) -> None:
    print(f"[geo_lookup] {message}", flush=True)


class CensusTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_th = False
        self.in_td = False
        self.current_cell: list[str] = []
        self.headers: list[str] = []
        self.current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "th":
            self.in_th = True
            self.current_cell = []
        elif tag == "td":
            self.in_td = True
            self.current_cell = []
        elif tag == "tr":
            self.current_row = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "th" and self.in_th:
            self.headers.append(unescape("".join(self.current_cell)).strip())
            self.in_th = False
        elif tag == "td" and self.in_td:
            self.current_row.append(unescape("".join(self.current_cell)).strip())
            self.in_td = False
        elif tag == "tr" and self.current_row:
            self.rows.append(self.current_row)

    def handle_data(self, data: str) -> None:
        if self.in_th or self.in_td:
            self.current_cell.append(data)


def parse_block_group_html(html_path: str | Path) -> pd.DataFrame:
    parser = CensusTableParser()
    parser.feed(Path(html_path).read_text(encoding="utf-8", errors="ignore"))
    if not parser.headers or not parser.rows:
        raise ValueError(f"No parseable table found in {html_path}")

    frame = pd.DataFrame(parser.rows, columns=parser.headers).copy()
    required = ["GEOID", "COUNTY", "TRACT", "BLKGRP", "NAME", "CENTLAT", "CENTLON"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise KeyError(f"HTML table is missing required columns: {missing}")

    out = frame[required + ["BASENAME"]].copy() if "BASENAME" in frame.columns else frame[required].copy()
    out["GEOID"] = out["GEOID"].astype(str).str.strip()
    out["STATEFP"] = out["GEOID"].str[:2]
    out["COUNTYFP"] = out["GEOID"].str[2:5]
    out["TRACTCE"] = out["GEOID"].str[5:11]
    out["BLKGRPCE"] = out["GEOID"].str[11:]
    out["CENTLAT"] = pd.to_numeric(out["CENTLAT"], errors="coerce")
    out["CENTLON"] = pd.to_numeric(out["CENTLON"], errors="coerce")
    return out


def load_geo_summary(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported geo summary format: {suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract GEOID lookup fields from Census block-group HTML and join to geo summary.")
    parser.add_argument("--html", required=True, help="Path to Census block-group HTML table.")
    parser.add_argument("--geo-summary", required=True, help="Path to geo_summary parquet or CSV.")
    parser.add_argument(
        "--lookup-output",
        default="outputs/tables/kansas_block_group_lookup.csv",
        help="Output CSV for parsed block-group lookup fields.",
    )
    parser.add_argument(
        "--joined-output",
        default="outputs/tables/geo_summary_with_lookup.csv",
        help="Output CSV for geo summary joined with the parsed lookup.",
    )
    args = parser.parse_args()

    log(f"Parsing lookup table from {args.html}")
    lookup = parse_block_group_html(args.html)
    lookup_output = Path(args.lookup_output)
    lookup_output.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_csv(lookup_output, index=False)

    log(f"Loading geo summary from {args.geo_summary}")
    geo = load_geo_summary(args.geo_summary)
    if "GEOID" not in geo.columns:
        raise KeyError("Expected GEOID column in geo summary.")
    geo["GEOID"] = geo["GEOID"].astype(str).str.strip()

    joined = geo.merge(lookup, on="GEOID", how="left", suffixes=("", "_lookup"))
    joined_output = Path(args.joined_output)
    joined_output.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(joined_output, index=False)
    log(f"Wrote {lookup_output}")
    log(f"Wrote {joined_output}")


if __name__ == "__main__":
    main()
