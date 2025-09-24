# sort_curriculum_from_csv_fixed.py
# Usage:
#   python3 sort_curriculum_from_csv_fixed.py --in Babylm10m_ppl.csv --outbase baby10m --metric ppl_ensemble --stages 3
import argparse, sys
import pandas as pd
import numpy as np

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV (from your scoring script)")
    ap.add_argument("--outbase", default="baby10m", help="Output base name (prefix)")
    ap.add_argument("--metric", default="ppl_ensemble", help="Column to sort by (default: ppl_ensemble)")
    ap.add_argument("--stages", type=int, default=3, help="Number of curriculum stages (default 3)")
    ap.add_argument("--per_source", action="store_true", help="Bin per source (keeps domain balance)")
    return ap.parse_args()

def coerce_numeric(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def rank_bins(series: pd.Series, k: int) -> pd.Series:
    # hardest → easiest; never NaN
    r = series.rank(method="first", ascending=False)  # hardest = 1
    N = int(r.max()) if len(r) else 1
    return ((r - 1) * k // max(1, N)).astype("Int64")  # 0..k-1

def main():
    args = parse_args()

    print(f"Reading: {args.inp}")
    df = pd.read_csv(args.inp, dtype={"idx": "Int64"}, quoting=1)  # QUOTE_MINIMAL

    score_col = args.metric
    if score_col not in df.columns:
        print(f"Metric '{score_col}' not found. Columns include: {list(df.columns)[:12]} ...", file=sys.stderr)
        sys.exit(1)

    # Numeric + finite score
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df[np.isfinite(df[score_col])].copy()

    # Sort hardest → easiest (higher PPL = harder)
    df_sorted = df.sort_values(by=score_col, ascending=False, kind="mergesort").reset_index(drop=True)

    # Stage bins (rank-based; robust)
    k = max(1, int(args.stages))
    if args.per_source and "source" in df_sorted.columns:
        df_sorted["stage_idx"] = (
            df_sorted.groupby(df_sorted["source"].fillna(""), group_keys=False)[score_col]
                     .transform(lambda s: rank_bins(s, k))
        )
    else:
        df_sorted["stage_idx"] = rank_bins(df_sorted[score_col], k)

    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    stage_map = {i: (labels[i] if i < len(labels) else f"S{i}") for i in range(k)}
    df_sorted["stage"] = df_sorted["stage_idx"].map(stage_map)

    # Outputs
    out_csv   = f"{args.outbase}_sorted.csv"
    out_order = f"{args.outbase}_order.txt"
    out_stage = f"{args.outbase}_stages.csv"

    # Put key columns first if present
    front = ["idx"]
    if "source" in df_sorted.columns: front.append("source")
    if "text"   in df_sorted.columns: front.append("text")
    front += [score_col, "stage", "stage_idx"]
    cols = front + [c for c in df_sorted.columns if c not in front]

    df_sorted.to_csv(out_csv, index=False)
    df_sorted[["idx"]].to_csv(out_order, index=False, header=False)
    keep = ["idx", score_col, "stage", "stage_idx"]
    if "source" in df_sorted.columns: keep.append("source")
    df_sorted[keep].to_csv(out_stage, index=False)

    # Summary
    print(f"\nWrote:\n  {out_csv}\n  {out_order}\n  {out_stage}")
    print("\nTop 5 hardest:")
    print(df_sorted[["idx", score_col]].head(5).to_string(index=False))
    print("\nStage counts (hardest→easiest):")
    print(df_sorted["stage"].value_counts().sort_index().to_string())

if __name__ == "__main__":
    main()
