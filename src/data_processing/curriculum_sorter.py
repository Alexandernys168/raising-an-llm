"""Curriculum sorting and stage assignment based on perplexity scores."""

import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Sort curriculum from CSV by difficulty metric"
    )
    parser.add_argument(
        "--in",
        dest="input_path",
        required=True,
        help="Input CSV (from scoring script)"
    )
    parser.add_argument(
        "--outbase",
        default="baby10m",
        help="Output base name (prefix for generated files)"
    )
    parser.add_argument(
        "--metric",
        default="ppl_ensemble",
        help="Column to sort by (default: ppl_ensemble)"
    )
    parser.add_argument(
        "--stages",
        type=int,
        default=3,
        help="Number of curriculum stages (default: 3)"
    )
    parser.add_argument(
        "--per_source",
        action="store_true",
        help="Bin per source to maintain domain balance"
    )
    return parser.parse_args()


def ensure_numeric(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Convert specified columns to numeric type, coercing errors.

    Args:
        df: Input dataframe
        columns: List of column names to convert

    Returns:
        DataFrame with numeric columns
    """
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def rank_based_bins(series: pd.Series, num_bins: int) -> pd.Series:
    """
    Assign bins based on rank (hardest → easiest).

    Args:
        series: Pandas series with scores
        num_bins: Number of bins to create

    Returns:
        Series with bin assignments (0 to num_bins-1)
    """
    # Rank: hardest (highest value) gets rank 1
    ranks = series.rank(method="first", ascending=False)
    num_samples = int(ranks.max()) if len(ranks) else 1

    # Map ranks to bins (0 to num_bins-1)
    bin_assignments = ((ranks - 1) * num_bins // max(1, num_samples)).astype("Int64")
    return bin_assignments


def assign_stages(
    df: pd.DataFrame,
    score_column: str,
    num_stages: int,
    per_source: bool = False
) -> pd.DataFrame:
    """
    Assign curriculum stages to samples based on difficulty scores.

    Args:
        df: DataFrame with scores
        score_column: Column name containing difficulty scores
        num_stages: Number of curriculum stages
        per_source: Whether to bin within each source separately

    Returns:
        DataFrame with added 'stage_idx' and 'stage' columns
    """
    num_stages = max(1, int(num_stages))

    if per_source and "source" in df.columns:
        # Assign stages per source to maintain domain balance
        df["stage_idx"] = (
            df.groupby(df["source"].fillna(""), group_keys=False)[score_column]
            .transform(lambda s: rank_based_bins(s, num_stages))
        )
    else:
        # Global stage assignment
        df["stage_idx"] = rank_based_bins(df[score_column], num_stages)

    # Create alphabetic stage labels (A, B, C, ...)
    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    stage_map = {
        i: (labels[i] if i < len(labels) else f"S{i}")
        for i in range(num_stages)
    }
    df["stage"] = df["stage_idx"].map(stage_map)

    return df


def save_outputs(df: pd.DataFrame, base_name: str, score_column: str):
    """
    Save sorted curriculum to multiple output formats.

    Args:
        df: Sorted dataframe with stage assignments
        base_name: Base name for output files
        score_column: Name of the score column
    """
    # Output paths
    sorted_csv = f"{base_name}_sorted.csv"
    order_file = f"{base_name}_order.txt"
    stages_csv = f"{base_name}_stages.csv"

    # Reorder columns: put key columns first
    priority_cols = ["idx"]
    if "source" in df.columns:
        priority_cols.append("source")
    if "text" in df.columns:
        priority_cols.append("text")
    priority_cols.extend([score_column, "stage", "stage_idx"])

    remaining_cols = [c for c in df.columns if c not in priority_cols]
    ordered_cols = priority_cols + remaining_cols

    # Save complete sorted CSV
    df[ordered_cols].to_csv(sorted_csv, index=False)

    # Save order file (just indices)
    df[["idx"]].to_csv(order_file, index=False, header=False)

    # Save compact stages CSV
    stage_cols = ["idx", score_column, "stage", "stage_idx"]
    if "source" in df.columns:
        stage_cols.append("source")
    df[stage_cols].to_csv(stages_csv, index=False)

    return sorted_csv, order_file, stages_csv


def print_summary(df: pd.DataFrame, score_column: str):
    """
    Print summary statistics.

    Args:
        df: Sorted dataframe
        score_column: Name of the score column
    """
    print("\nTop 5 hardest samples:")
    print(df[["idx", score_column]].head(5).to_string(index=False))

    print("\nStage counts (hardest → easiest):")
    print(df["stage"].value_counts().sort_index().to_string())


def main():
    """Main execution function."""
    args = parse_args()

    # Load CSV
    print(f"Reading: {args.input_path}")
    df = pd.read_csv(
        args.input_path,
        dtype={"idx": "Int64"},
        quoting=1  # QUOTE_MINIMAL
    )

    # Validate metric column
    if args.metric not in df.columns:
        print(
            f"Error: Metric '{args.metric}' not found. "
            f"Available columns: {list(df.columns)[:12]}...",
            file=sys.stderr
        )
        sys.exit(1)

    # Ensure numeric and finite scores
    df[args.metric] = pd.to_numeric(df[args.metric], errors="coerce")
    df = df[np.isfinite(df[args.metric])].copy()

    # Sort by difficulty (hardest → easiest, higher PPL = harder)
    df_sorted = df.sort_values(
        by=args.metric,
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    # Assign curriculum stages
    df_sorted = assign_stages(
        df_sorted,
        args.metric,
        args.stages,
        args.per_source
    )

    # Save outputs
    sorted_csv, order_file, stages_csv = save_outputs(
        df_sorted,
        args.outbase,
        args.metric
    )

    # Print summary
    print(f"\nWrote:\n  {sorted_csv}\n  {order_file}\n  {stages_csv}")
    print_summary(df_sorted, args.metric)


if __name__ == "__main__":
    main()
