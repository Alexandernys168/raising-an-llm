#!/usr/bin/env python3
import csv, sys, argparse, math, gzip, unicodedata, re

def bump_csv_field_limit():
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int); break
        except OverflowError:
            max_int //= 10

def open_maybe_gzip(path):
    return gzip.open(path, "rt", encoding="utf-8", newline="") if path.endswith(".gz") \
           else open(path, "r", encoding="utf-8", newline="")

def is_na(value: str) -> bool:
    if value is None: return True
    v = str(value).strip()
    if v == "" or v.lower() in {"na", "none", "null"}: return True
    try:
        f = float(v)
        return not math.isfinite(f)
    except Exception:
        return True  # non-numeric where a number is expected

def shorten(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip()
    return s if len(s) <= n else (s[: n - 1] + "…")

def main():
    ap = argparse.ArgumentParser(description="Print rows with parity_intra = NA from a scored CSV.")
    ap.add_argument("--csv_path", default="babylm10m_ppl_parity_meta.csv",
                    help="Input CSV (or .gz) with columns including 'parity_intra' and 'text'")
    ap.add_argument("--preview", type=int, default=160, help="Chars to preview from text")
    ap.add_argument("--out_csv", default=None, help="Optional: write NA rows to this CSV")
    ap.add_argument("--out_jsonl", default=None, help="Optional: write NA rows to this JSONL")
    ap.add_argument("--idx_col", default="idx", help="Column name used for row index (default: idx)")
    ap.add_argument("--text_col", default="text", help="Column name for text (default: text)")
    ap.add_argument("--src_col", default="source", help="Column name for source (default: source)")
    args = ap.parse_args()

    bump_csv_field_limit()

    n_total = n_na = 0
    na_rows = []

    with open_maybe_gzip(args.csv_path) as f:
        r = csv.DictReader(f)
        if r.fieldnames is None:
            sys.exit("Error: empty CSV or bad header.")
        have_parity = "parity_intra" in r.fieldnames
        if not have_parity:
            sys.exit("Error: CSV must contain a 'parity_intra' column.")
        for row in r:
            n_total += 1
            if is_na(row.get("parity_intra", None)):
                n_na += 1
                na_rows.append(row)
                idx = row.get(args.idx_col, "")
                src = row.get(args.src_col, "") or "-"
                txt = row.get(args.text_col, "")
                print(f"[idx {idx}] src={src}  text=\"{shorten(txt, args.preview)}\"")

    # optional dumps
    if args.out_csv:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=na_rows[0].keys() if na_rows else [])
            if na_rows: w.writeheader()
            for row in na_rows: w.writerow(row)
        print(f"\nWrote {len(na_rows)} NA rows to {args.out_csv}")
    if args.out_jsonl:
        import json
        with open(args.out_jsonl, "w", encoding="utf-8") as f:
            for row in na_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(na_rows)} NA rows to {args.out_jsonl}")

    print(f"\nDone. NA rows: {n_na:,} / total: {n_total:,} ({(100.0*n_na/max(1,n_total)):.2f}%).")

if __name__ == "__main__":
    main()
