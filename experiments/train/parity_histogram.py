#!/usr/bin/env python3
import csv, sys, argparse, math, gzip
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ---------- I/O helpers ----------
def open_maybe_gzip(path):
    return gzip.open(path, "rt", encoding="utf-8", newline="") if str(path).endswith(".gz") \
           else open(path, "r", encoding="utf-8", newline="")

def parse_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def bump_csv_field_limit():
    # Raise the per-field limit to the max the platform allows.
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int = int(max_int / 10)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Plot metadata from PPL+parity CSV.")
    ap.add_argument("--csv_path", default="babylm10m_ppl_parity_meta.csv",
                    help="Input CSV (or .gz) with columns: ppl, parity_intra, and metadata fields.")
    ap.add_argument("--out_prefix", default="meta_plots",
                    help="Prefix for output PNG files (dashboard+individuals).")
    ap.add_argument("--bins", type=int, default=50, help="Bins for histograms.")
    ap.add_argument("--max_points", type=int, default=50000,
                    help="Max points to plot in scatters (subsample for speed).")
    ap.add_argument("--hexbin", action="store_true", default=False,
                    help="Use hexbin instead of scatter for dense plots.")
    args = ap.parse_args()

    bump_csv_field_limit()

    path = Path(args.csv_path)
    if not path.exists():
        sys.exit(f"File not found: {path}")

    # Known columns (some may be missing)
    cols = [
        "ppl", "parity_intra",
        "token_len_model", "char_len", "num_words",
        "avg_sent_len_words", "quote_ratio", "speaker_tag_ratio", "alpha_frac"
    ]
    data = defaultdict(list)

    # -------- read CSV --------
    with open_maybe_gzip(path) as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            sys.exit("Empty CSV or missing header.")
        have = set(r.fieldnames)
        missing = [c for c in cols if c not in have]
        if missing:
            print(f"[warn] missing columns: {missing} — will skip plots that need them.", file=sys.stderr)

        for row in r:
            for c in cols:
                if c in have:
                    data[c].append(parse_float(row.get(c)))

    # Turn lists into numpy arrays with mask for valid values
    def arr(name):
        vals = data.get(name, [])
        if not vals:
            return np.array([]), np.array([])
        x = np.array([v if v is not None else np.nan for v in vals], dtype=float)
        mask = ~np.isnan(x)
        return x, mask

    ppl, m_ppl = arr("ppl")
    pintra, m_pintra = arr("parity_intra")
    toklen, m_tok = arr("token_len_model")
    charlen, m_char = arr("char_len")
    nwords, m_words = arr("num_words")
    asl, m_asl = arr("avg_sent_len_words")
    qratio, m_q = arr("quote_ratio")
    spratio, m_sp = arr("speaker_tag_ratio")
    alpha, m_alpha = arr("alpha_frac")

    # ---------- DASHBOARD FIGURE ----------
    fig = plt.figure(figsize=(14, 12))
    ax_idx = 1

    def maybe_hist(ax, x, m, title, xlabel):
        if x.size == 0 or m.sum() == 0:
            ax.text(0.5, 0.5, f"{title}\n(missing)", ha="center", va="center")
            ax.set_axis_off()
            return
        ax.hist(x[m], bins=args.bins)
        ax.set_title(title)
        ax.set_xlabel(xlabel); ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    def maybe_scatter(ax, x, mx, y, my, title, xlabel, ylabel):
        if x.size == 0 or y.size == 0:
            ax.text(0.5, 0.5, f"{title}\n(missing)", ha="center", va="center")
            ax.set_axis_off(); return
        m = mx & my
        if m.sum() == 0:
            ax.text(0.5, 0.5, f"{title}\n(no valid rows)", ha="center", va="center")
            ax.set_axis_off(); return
        X = x[m]; Y = y[m]
        n = X.shape[0]
        if n > args.max_points:
            idx = np.random.default_rng(0).choice(n, size=args.max_points, replace=False)
            X, Y = X[idx], Y[idx]
        if args.hexbin:
            hb = ax.hexbin(X, Y, gridsize=40)
            cb = fig.colorbar(hb, ax=ax); cb.set_label("count")
        else:
            ax.scatter(X, Y, s=4, alpha=0.5)
        ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.3)

    # Row 1: histograms
    ax1 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_hist(ax1, toklen, m_tok, "Token Length (model targets+1)", "token_len_model")

    ax2 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_hist(ax2, charlen, m_char, "Character Length", "char_len")

    ax3 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_hist(ax3, nwords, m_words, "Word Count", "num_words")

    # Row 2: more histograms
    ax4 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_hist(ax4, asl, m_asl, "Avg Sentence Length (words)", "avg_sent_len_words")

    ax5 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_hist(ax5, qratio, m_q, "Quote Ratio (chars with \")", "quote_ratio")

    ax6 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_hist(ax6, spratio, m_sp, "Speaker-Tag Ratio (lines like Name:)", "speaker_tag_ratio")

    # Row 3: hist + scatter
    ax7 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_hist(ax7, alpha, m_alpha, "Alphabetic Fraction", "alpha_frac")

    ax8 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_scatter(ax8, toklen, m_tok, ppl, m_ppl, "PPL vs Token Length", "token_len_model", "ppl")

    ax9 = fig.add_subplot(3, 3, ax_idx); ax_idx += 1
    maybe_scatter(ax9, pintra, m_pintra, ppl, m_ppl, "PPL vs Intra-Parity", "parity_intra", "ppl")

    fig.tight_layout()
    out_dash = f"{args.out_prefix}_dashboard.png"
    fig.savefig(out_dash, dpi=200)
    print(f"Saved dashboard -> {out_dash}")

    # ---------- EXTRA: 2 focused plots ----------
    # parity vs quote ratio
    if pintra.size and qratio.size:
        fig2 = plt.figure(figsize=(6,5))
        ax = fig2.gca()
        maybe_scatter(ax, qratio, m_q, pintra, m_pintra,
                      "Intra-Parity vs Quote Ratio", "quote_ratio", "parity_intra")
        fig2.tight_layout()
        p = f"{args.out_prefix}_parity_vs_quote.png"
        fig2.savefig(p, dpi=200); print(f"Saved -> {p}")

    # parity vs avg sentence length
    if pintra.size and asl.size:
        fig3 = plt.figure(figsize=(6,5))
        ax = fig3.gca()
        maybe_scatter(ax, asl, m_asl, pintra, m_pintra,
                      "Intra-Parity vs Avg Sent Len (words)", "avg_sent_len_words", "parity_intra")
        fig3.tight_layout()
        p = f"{args.out_prefix}_parity_vs_asl.png"
        fig3.savefig(p, dpi=200); print(f"Saved -> {p}")

if __name__ == "__main__":
    main()
