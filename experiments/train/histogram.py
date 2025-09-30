#!/usr/bin/env python3
import csv, sys, argparse, math, gzip
from collections import Counter, OrderedDict
import matplotlib.pyplot as plt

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

def parse_ppl(x):
    try:
        v = float(x); 
        return v if math.isfinite(v) else None
    except Exception:
        return None

def to_bin(v, method="floor"):
    return int({"floor": math.floor, "round": round, "ceil": math.ceil}[method](v))

def percentile_bins_from_counts(counts, p_lo=1.0, p_hi=99.0):
    """Compute percentile bins (on integer bins) from counts only."""
    bins = sorted(counts.keys())
    total = sum(counts.values())
    if total == 0: return None, None
    cum = 0
    lo_bin = bins[0]; hi_bin = bins[-1]
    for b in bins:
        cum += counts[b]
        if cum / total * 100 >= p_lo:
            lo_bin = b; break
    cum = 0
    for b in bins:
        cum += counts[b]
        if cum / total * 100 >= p_hi:
            hi_bin = b; break
    return lo_bin, hi_bin

def main():
    ap = argparse.ArgumentParser(description="Improved integer-bin PPL histogram with focus window + cumulative line.")
    ap.add_argument("csv_path", help="CSV (or .gz) with a 'ppl' column")
    ap.add_argument("--out", default="ppl_hist.png", help="Output image path")
    ap.add_argument("--counts_csv", default=None, help="Optional: save (bin,count) CSV")
    ap.add_argument("--method", choices=["floor","round","ceil"], default="floor",
                    help="How to map ppl to integer bins")
    ap.add_argument("--focus_lo", type=float, default=1.0, help="Lower percentile for focus window (default 1)")
    ap.add_argument("--focus_hi", type=float, default=99.0, help="Upper percentile for focus window (default 99)")
    ap.add_argument("--ylog", action="store_true", help="Log scale on Y (helps show tails)")
    ap.add_argument("--width", type=float, default=12, help="Figure width (inches)")
    ap.add_argument("--height", type=float, default=6.5, help="Figure height (inches)")
    ap.add_argument("--dpi", type=int, default=200, help="DPI")
    ap.add_argument("--annotate_top", type=int, default=0, help="Annotate the top-N tallest bars (0=off)")
    args = ap.parse_args()

    bump_csv_field_limit()

    # 1) Count integer bins
    counts = Counter()
    total = 0
    with open_maybe_gzip(args.csv_path) as f:
        r = csv.DictReader(f)
        if "ppl" not in (r.fieldnames or []):
            sys.stderr.write("Error: CSV must have a 'ppl' column.\n"); sys.exit(1)
        for row in r:
            v = parse_ppl(row.get("ppl", ""))
            if v is None: continue
            counts[to_bin(v, args.method)] += 1
            total += 1

    if total == 0:
        print("No valid ppl values found."); return

    bins_all = sorted(counts.keys())
    full_min, full_max = bins_all[0], bins_all[-1]

    # 2) Determine focus window (by percentiles on integer bins)
    flo, fhi = percentile_bins_from_counts(counts, args.focus_lo, args.focus_hi)
    if flo is None: flo, fhi = full_min, full_max

    # 3) Prepare data for plotting
    def slice_counts(lo, hi):
        xs = [b for b in bins_all if lo <= b <= hi]
        ys = [counts[b] for b in xs]
        return xs, ys

    x_focus, y_focus = slice_counts(flo, fhi)

    # Cumulative percentage across the focus window
    cum = []
    s = 0
    for b in x_focus:
        s += counts[b]
        cum.append(100.0 * s / total)

    # 4) Plot
    plt.figure(figsize=(args.width, args.height))
    ax = plt.gca()
    ax.bar(x_focus, y_focus, align="center")
    if args.ylog:
        ax.set_yscale("log")
    ax.set_xlabel(f"Perplexity (integer bins via {args.method})")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Secondary axis: cumulative %
    ax2 = ax.twinx()
    ax2.plot(x_focus, cum, linestyle="-", marker=None)
    ax2.set_ylabel("Cumulative %")
    ax2.set_ylim(0, 100)

    title = f"PPL Histogram (n={total:,})   full range [{full_min}, {full_max}]   focus [{flo}, {fhi}]"
    plt.title(title)

    # Smarter x ticks
    if len(x_focus) > 25:
        step = max(1, len(x_focus)//20)
        ax.set_xticks(x_focus[::step])
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
            tick.set_ha("right")

    # Annotate top-N bars (in focus)
    if args.annotate_top > 0:
        top = sorted(zip(x_focus, y_focus), key=lambda t: t[1], reverse=True)[:args.annotate_top]
        for xi, yi in top:
            ax.text(xi, yi, f"{yi}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(args.out, dpi=args.dpi)
    print(f"Saved histogram -> {args.out}")


if __name__ == "__main__":
    main()
