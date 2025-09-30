#!/usr/bin/env python3
import csv, argparse, math, sys, re, gzip

def bump_csv_field_limit():
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int); break
        except OverflowError:
            max_int //= 10

def open_maybe_gzip(path):
    if path.endswith(".gz"):
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return open(path, mode="r", encoding="utf-8", newline="")

def parse_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser(
        description="Print rows whose 'ppl' falls within a given range (inclusive) and show full text, ordered by ppl."
    )
    ap.add_argument("csv_path", help="CSV (or .gz) with columns: idx,source,ppl,mnll,text")
    ap.add_argument("--min", dest="ppl_min", type=float, default=None, help="Minimum ppl (inclusive)")
    ap.add_argument("--max", dest="ppl_max", type=float, default=None, help="Maximum ppl (inclusive)")
    ap.add_argument("--contains", type=str, default=None, help="Only rows whose text contains this substring (case-insensitive)")
    ap.add_argument("--source", type=str, default=None, help="Only rows whose source contains this substring (case-insensitive)")
    ap.add_argument("--limit", type=int, default=None, help="Print only the first N matches after sorting")
    ap.add_argument("--save_csv", type=str, default=None, help="Optional path to save matching rows as CSV")
    ap.add_argument("--desc", action="store_true", help="Sort in descending ppl (default is ascending)")
    args = ap.parse_args()

    if args.ppl_min is None and args.ppl_max is None:
        print("Error: specify at least --min or --max.", file=sys.stderr)
        sys.exit(1)

    bump_csv_field_limit()

    matches = []
    fieldnames = None

    with open_maybe_gzip(args.csv_path) as f:
        r = csv.DictReader(f)
        fieldnames = r.fieldnames
        need = {"idx", "source", "ppl", "text"}
        if not need.issubset(set(fieldnames or [])):
            print(f"Error: CSV missing required columns: {sorted(list(need - set(fieldnames or [])))}", file=sys.stderr)
            sys.exit(1)

        for row in r:
            ppl = parse_float(row.get("ppl", ""))
            if ppl is None:
                continue
            if args.ppl_min is not None and ppl < args.ppl_min:
                continue
            if args.ppl_max is not None and ppl > args.ppl_max:
                continue

            txt = row.get("text", "")
            src = row.get("source", "")
            if args.contains and (args.contains.lower() not in txt.lower()):
                continue
            if args.source and (args.source.lower() not in (src or "").lower()):
                continue

            # keep ppl as float on the row for sorting convenience
            row["_ppl_float"] = ppl
            matches.append(row)

    if not matches:
        print("No rows matched the given filters.")
        return

    # Sort by ppl (then by idx for stability)
    matches.sort(key=lambda r: (r["_ppl_float"], r.get("idx","")), reverse=args.desc)

    # Apply limit after sorting
    if args.limit is not None and args.limit > 0:
        matches = matches[:args.limit]

    # Print in order
    for row in matches:
        ppl = row["_ppl_float"]
        src = row.get("source", "") or "-"
        print(f"\n[idx {row.get('idx','')}] ppl={ppl:.6f}  source={src}")
        print(row.get("text", ""))

    # Optional: save CSV of matches (drop helper field)
    if args.save_csv:
        out_fields = [fn for fn in (fieldnames or [])]  # original columns only
        with open(args.save_csv, "w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=out_fields)
            w.writeheader()
            for m in matches:
                m = dict(m)
                m.pop("_ppl_float", None)
                w.writerow(m)
        print(f"\nSaved {len(matches)} matching rows to: {args.save_csv}")

if __name__ == "__main__":
    main()
