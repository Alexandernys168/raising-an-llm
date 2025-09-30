#!/usr/bin/env python3
import csv, heapq, argparse, math, sys, re

def shorten(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: max(0, n - 1)] + "…"

def parse_float(x):
    try:
        return float(x)
    except Exception:
        return math.inf  # invalid ppl -> treated as worst and skipped for "easiest"


def bump_csv_field_limit():
    # Increase csv field size limit safely across platforms
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int = int(max_int / 10)
def main():
    ap = argparse.ArgumentParser(description="Print top-K easiest and hardest rows by ppl from a CSV.")
    ap.add_argument("csv_path", help="Path to CSV with columns: idx,source,ppl,mnll,text")
    ap.add_argument("--k", type=int, default=100, help="How many to print in each list")
    ap.add_argument("--preview", type=int, default=160, help="Chars of text to preview")
    args = ap.parse_args()

    bump_csv_field_limit()
    # Two heaps:
    # easiest_k: max-heap (store (-ppl, ...)) to keep K smallest ppl
    # hardest_k: min-heap (store (ppl, ...)) to keep K largest ppl
    easiest_k = []  # entries: (-ppl, idx, source, ppl, text)
    hardest_k = []  # entries: (ppl, idx, source, ppl, text)

    with open(args.csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # normalize expected headers
        expected = {"idx", "source", "ppl", "mnll", "text"}
        missing = [h for h in ["idx", "source", "ppl", "text"] if h not in reader.fieldnames]
        if missing:
            print(f"Error: CSV missing required columns: {missing}", file=sys.stderr)
            sys.exit(1)

        for row in reader:
            ppl = parse_float(row.get("ppl", ""))
            if not math.isfinite(ppl):
                continue  # skip rows without valid ppl

            idx = row.get("idx", "")
            src = row.get("source", "")
            txt = row.get("text", "")

            # Maintain easiest (lowest ppl): max-heap via negative key
            key_easy = (-ppl, idx, src, ppl, txt)
            if len(easiest_k) < args.k:
                heapq.heappush(easiest_k, key_easy)
            else:
                if key_easy > easiest_k[0]:  # compare on -ppl -> effectively ppl < current worst-easy
                    heapq.heapreplace(easiest_k, key_easy)

            # Maintain hardest (highest ppl): min-heap of size k
            key_hard = (ppl, idx, src, ppl, txt)
            if len(hardest_k) < args.k:
                heapq.heappush(hardest_k, key_hard)
            else:
                if ppl > hardest_k[0][0]:
                    heapq.heapreplace(hardest_k, key_hard)

    # Extract & sort properly for printing
    easiest = sorted([(-e[0], e[1], e[2], e[3], e[4]) for e in easiest_k], key=lambda x: x[0])  # by ppl asc
    hardest = sorted([h for h in hardest_k], key=lambda x: -x[0])  # by ppl desc

    k = args.k
    print(f"\n=== Top {k} Easiest (lowest ppl) ===")
    for ppl, idx, src, ppl_dup, txt in easiest:
        preview = shorten(txt, args.preview)
        print(f"[idx {idx}] ppl={ppl:.6f}  src={src or '-'}  text=\"{preview}\"")

    print(f"\n=== Top {k} Most Difficult (highest ppl) ===")
    for ppl, idx, src, ppl_dup, txt in hardest:
        preview = shorten(txt, args.preview)
        print(f"[idx {idx}] ppl={ppl:.6f}  src={src or '-'}  text=\"{preview}\"")

if __name__ == "__main__":
    main()
