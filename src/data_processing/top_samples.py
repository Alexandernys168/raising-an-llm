"""Extract top-K hardest and easiest samples from scored dataset."""

import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract top-K hardest and easiest samples from scored CSV"
    )
    parser.add_argument(
        "--in",
        dest="input_path",
        default="data/Babylm10m_ppl.csv",
        help="Input CSV from scoring script"
    )
    parser.add_argument(
        "--metric",
        default="ppl_ensemble",
        help="Column to sort by (default: ppl_ensemble)"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=100,
        help="Number of samples to show/save for each side (default: 100)"
    )
    parser.add_argument(
        "--outbase",
        default="baby10m",
        help="Prefix for output files"
    )
    return parser.parse_args()


def preview_text(text, max_length: int = 120) -> str:
    """
    Create a compact preview of text for display.

    Args:
        text: Input text
        max_length: Maximum preview length

    Returns:
        Truncated text with ellipsis if needed
    """
    if not isinstance(text, str):
        return ""
    compact = text.replace("\n", " ")
    return compact if len(compact) <= max_length else compact[:max_length] + "…"


def print_samples(df: pd.DataFrame, metric: str, is_hardest: bool = True):
    """
    Print sample details in a readable format.

    Args:
        df: DataFrame with samples
        metric: Metric column name
        is_hardest: Whether these are hardest (True) or easiest (False) samples
    """
    label = "hardest" if is_hardest else "easiest"
    direction = "hardest → less hard" if is_hardest else "easiest → less easy"

    print(f"\n=== Top {len(df)} {label} by {metric} ({direction}) ===\n")

    for rank, (idx, row) in enumerate(df.iterrows(), 1):
        sample_id = row.get("idx", idx)
        source = row.get("source", "")
        text = preview_text(row.get("text", ""))

        source_str = f"[{source}] " if isinstance(source, str) and source else ""
        print(f"{rank:3d}. id={sample_id}  {metric}={row[metric]:.6f}  {source_str}{text}")


def save_outputs(hardest: pd.DataFrame, easiest: pd.DataFrame, base_name: str, metric: str):
    """
    Save hardest and easiest samples to CSV and ID list files.

    Args:
        hardest: DataFrame with hardest samples
        easiest: DataFrame with easiest samples
        base_name: Base name for output files
        metric: Metric column name
    """
    k_hard = len(hardest)
    k_easy = len(easiest)

    # Define output paths
    hard_csv = f"{base_name}_top{k_hard}_hardest.csv"
    easy_csv = f"{base_name}_top{k_easy}_easiest.csv"
    hard_ids = f"{base_name}_top{k_hard}_hardest_ids.txt"
    easy_ids = f"{base_name}_top{k_easy}_easiest_ids.txt"

    # Determine which columns to keep
    keep_cols = [
        c for c in ["idx", "source", "text", metric, "ppl_ensemble"]
        if c in hardest.columns
    ]

    # Save CSVs
    hardest[keep_cols].to_csv(hard_csv, index=False)
    easiest[keep_cols].to_csv(easy_csv, index=False)

    # Save ID lists
    hardest["idx"].to_csv(hard_ids, index=False, header=False)
    easiest["idx"].to_csv(easy_ids, index=False, header=False)

    print(f"\nWrote:\n  {hard_csv}\n  {easy_csv}\n  {hard_ids}\n  {easy_ids}")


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
            f"Available columns: {list(df.columns)[:12]}…",
            file=sys.stderr
        )
        sys.exit(1)

    # Ensure numeric and finite scores
    df[args.metric] = pd.to_numeric(df[args.metric], errors="coerce")
    df = df[np.isfinite(df[args.metric])].copy()

    # Sort by difficulty (hardest → easiest, higher metric = harder for PPL)
    df_sorted = df.sort_values(
        by=args.metric,
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    # Extract top-K samples
    k = max(1, min(int(args.k), len(df_sorted)))
    hardest = df_sorted.head(k).copy()
    easiest = df_sorted.tail(k).iloc[::-1].copy()  # Reverse for ascending order

    # Print samples
    print_samples(hardest, args.metric, is_hardest=True)
    print_samples(easiest, args.metric, is_hardest=False)

    # Save outputs
    save_outputs(hardest, easiest, args.outbase, args.metric)


if __name__ == "__main__":
    main()
