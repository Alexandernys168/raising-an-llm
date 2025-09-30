# top100_hard_easy.py
# Usage:
#   python3 top100_hard_easy.py --in Babylm10m_ppl.csv --metric ppl_ensemble --k 100 --outbase baby10m
import argparse, sys
import pandas as pd
import numpy as np

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV (from your scoring run)")
    ap.add_argument("--metric", default="ppl_ensemble", help="Column to sort by (default: ppl_ensemble)")
    ap.add_argument("--k", type=int, default=1000, help="How many to show/save for each side (default: 100)")
    ap.add_argument("--outbase", default="baby10m", help="Prefix for output files")
    return ap.parse_args()

def preview(text, n=120):
    if not isinstance(text, str):
        return ""
    t = text.replace("\n", " ")
    return t if len(t) <= n else t[:n] + "…"

def main():
    args = parse_args()
    print(f"Reading: {args.inp}")
    df = pd.read_csv(args.inp, dtype={"idx":"Int64"}, quoting=1)  # QUOTE_MINIMAL

    metric = args.metric
    if metric not in df.columns:
        print(f"Metric '{metric}' not found. Columns include: {list(df.columns)[:12]} …", file=sys.stderr)
        sys.exit(1)

    # Make sure metric is numeric & finite
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df[np.isfinite(df[metric])].copy()

    # Sort hardest → easiest (higher metric = harder for PPL)
    df_sorted = df.sort_values(by=metric, ascending=False, kind="mergesort").reset_index(drop=True)

    k = max(1, min(int(args.k), len(df_sorted)))
    hardest = df_sorted.head(k).copy()
    easiest = df_sorted.tail(k).iloc[::-1].copy()  # easiest in ascending order

    # Print Top-K hardest
    #print(f"\n=== Top {k} hardest by {metric} (hardest → less hard) ===\n")
    #for i, row in hardest.iterrows():
    #    pid = row.get("idx", i)
    #    src = row.get("source", "")
    #    txt = preview(row.get("text", ""))
    #    print(f"{len(hardest)- (len(hardest)-hardest.index.get_loc(i)) + 1:3d}. id={pid}  {metric}={row[metric]:.6f}  {('['+src+'] ') if isinstance(src, str) and src else ''}{txt}")

    # Print Top-K easiest
    print(f"\n=== Top {k} easiest by {metric} (easiest → less easy) ===\n")
    for rank, (_, row) in enumerate(easiest.iterrows(), 1):
        pid = row.get("idx", row.name)
        src = row.get("source", "")
        txt = preview(row.get("text", ""))
        print(f"{rank:3d}. id={pid}  {metric}={row[metric]:.6f}  {('['+src+'] ') if isinstance(src, str) and src else ''}{txt}")

    # Save CSVs and ID lists
    base = args.outbase
    hard_csv = f"{base}_top{K(hardest)}_hardest.csv"
    easy_csv = f"{base}_top{K(easiest)}_easiest.csv"
    hard_ids = f"{base}_top{K(hardest)}_hardest_ids.txt"
    easy_ids = f"{base}_top{K(easiest)}_easiest_ids.txt"

    # Keep helpful columns if they exist
    keep_cols = [c for c in ["idx","source","text",metric,"ppl_ensemble"] if c in df_sorted.columns]
    hardest[keep_cols].to_csv(hard_csv, index=False)
    easiest[keep_cols].to_csv(easy_csv, index=False)
    hardest["idx"].to_csv(hard_ids, index=False, header=False)
    easiest["idx"].to_csv(easy_ids, index=False, header=False)

    print(f"\nWrote:\n  {hard_csv}\n  {easy_csv}\n  {hard_ids}\n  {easy_ids}")

def K(df):
    return len(df)

if __name__ == "__main__":
    main()
