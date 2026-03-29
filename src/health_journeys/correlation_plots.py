from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_frame(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {suffix}. Use CSV or Parquet.")


def numeric_frame(frame: pd.DataFrame, min_non_null: int = 25) -> pd.DataFrame:
    numeric = frame.select_dtypes(include=["number"]).copy()
    keep_cols = [
        col for col in numeric.columns if numeric[col].notna().sum() >= min_non_null and numeric[col].nunique(dropna=True) > 1
    ]
    return numeric[keep_cols]


def correlation_long_table(corr: pd.DataFrame) -> pd.DataFrame:
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=0)
    pairs = corr.mask(mask).stack().reset_index()
    pairs.columns = ["feature_1", "feature_2", "correlation"]
    pairs["abs_correlation"] = pairs["correlation"].abs()
    return pairs.sort_values("abs_correlation", ascending=False).reset_index(drop=True)


def plot_heatmap(corr: pd.DataFrame, title: str, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(max(10, len(corr.columns) * 0.6), max(8, len(corr.columns) * 0.5)))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=False,
        square=False,
        cbar_kws={"shrink": 0.8, "label": "Correlation"},
    )
    plt.title(title)
    plt.xticks(rotation=60, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_target_correlations(
    corr: pd.Series,
    target: str,
    output_path: str | Path,
    top_n: int = 20,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ranked = corr.drop(labels=[target], errors="ignore").dropna().sort_values()
    ranked = pd.concat([ranked.head(top_n // 2), ranked.tail(top_n // 2)])

    plt.figure(figsize=(10, max(6, len(ranked) * 0.35)))
    sns.barplot(x=ranked.values, y=ranked.index, orient="h", palette="coolwarm")
    plt.axvline(0, color="black", linewidth=1)
    plt.title(f"Correlations with {target}")
    plt.xlabel("Correlation")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate correlation plots from a local table.")
    parser.add_argument("--input", required=True, help="Path to local CSV or Parquet file.")
    parser.add_argument(
        "--output-dir",
        default="outputs/figures/correlations",
        help="Directory for plot outputs.",
    )
    parser.add_argument(
        "--table-output-dir",
        default="outputs/tables",
        help="Directory for ranked correlation CSV outputs.",
    )
    parser.add_argument(
        "--method",
        default="spearman",
        choices=["pearson", "spearman", "kendall"],
        help="Correlation method.",
    )
    parser.add_argument(
        "--max-columns",
        type=int,
        default=25,
        help="Maximum numeric columns in the full heatmap, ranked by variance.",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Optional target column for a ranked target-correlation bar chart.",
    )
    parser.add_argument(
        "--min-non-null",
        type=int,
        default=25,
        help="Minimum non-null count for a numeric column to be included.",
    )
    args = parser.parse_args()

    frame = load_frame(args.input)
    numeric = numeric_frame(frame, min_non_null=args.min_non_null)
    if numeric.shape[1] < 2:
        raise ValueError("Need at least two usable numeric columns for a correlation plot.")

    ranked_columns = numeric.var(numeric_only=True).sort_values(ascending=False).head(args.max_columns).index
    numeric_subset = numeric[ranked_columns].copy()
    corr = numeric_subset.corr(method=args.method)

    output_dir = Path(args.output_dir)
    table_output_dir = Path(args.table_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_output_dir.mkdir(parents=True, exist_ok=True)

    input_stem = Path(args.input).stem
    heatmap_path = output_dir / f"{input_stem}_{args.method}_heatmap.png"
    plot_heatmap(corr, f"{args.method.title()} correlations: {input_stem}", heatmap_path)

    ranked_pairs = correlation_long_table(corr)
    ranked_pairs.to_csv(
        table_output_dir / f"{input_stem}_{args.method}_correlation_pairs.csv",
        index=False,
    )

    if args.target:
        if args.target not in numeric.columns:
            raise KeyError(f"Target '{args.target}' is not available as a usable numeric column.")
        target_corr = numeric.corr(method=args.method)[args.target].sort_values()
        target_corr.to_csv(
            table_output_dir / f"{input_stem}_{args.method}_{args.target}_correlations.csv",
            header=["correlation"],
        )
        plot_target_correlations(
            target_corr,
            target=args.target,
            output_path=output_dir / f"{input_stem}_{args.method}_{args.target}_bars.png",
        )


if __name__ == "__main__":
    main()
