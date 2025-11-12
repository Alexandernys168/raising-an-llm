# label_and_rank_ppl_parity.py
# Scores each example with PPL + Information-Parity-style metrics.
# - Perplexity (PPL)
# - Intra-sample Parity (uniformity of surprisal within the doc)
# - (Optional) Inter-sample Parity vs a reference distribution (1 - JSD)

import math, os, re, string, unicodedata, csv, sys
from typing import List, Tuple, Optional, Dict
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ----------------- CONFIG -----------------
CFG = {
    "model_dir": "./runs/llama-tinystories/checkpoint-4041",
    "dataset_id": "ltg/babylm-2024-baby-cosmo-fine-10m",
    "split": "train",
    "max_len": 512,        # cap used for each forward pass
    "window": 1024,        # sliding window size
    "stride": 1024,        # stride = window => no overlap
    "top_k": 100,
    "preview_chars": 160,

    # Intra-parity (surprisal uniformity)
    "intra_win_tokens": 32,    # smoothing window over token surprisals
    "min_len_for_parity": 64,  # don't compute intra-parity for very short items

    # Inter-parity (1 - JSD) -- optional (2-pass; memory heavier)
    "compute_inter_parity": False,   # set True to enable
    "inter_smoothing_alpha": 1.0,    # add-alpha smoothing for unigram probs
    "vocab_cap_for_jsd": None,       # optionally cap vocab to top-K tokens by corpus freq (e.g., 50000)
    "ref_subset_max_items": None,    # optionally limit how many items to build the reference on
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if torch.cuda.is_available() else None
# ------------------------------------------

def normalize_text_basic(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return (s.replace("’", "'").replace("‘", "'")
             .replace("“", '"').replace("”", '"')
             .replace("–", "-").replace("—", "-").replace("…", "..."))

def pick_text(row: dict) -> str:
    for key in ("text", "content", "document", "raw", "source"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key]
    for k, v in row.items():
        if isinstance(v, str) and v.strip():
            return v
    return str(row)

def pick_source(row: dict) -> str:
    for key in ("source", "domain", "corpus", "dataset", "origin"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key]
    return ""

def build_model(model_dir: str):
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=DTYPE).to(DEVICE).eval()
    model_max = getattr(tok, "model_max_length", None)
    eff_max_len = min(CFG["max_len"], model_max) if isinstance(model_max, int) and 0 < model_max < 10**9 else CFG["max_len"]
    return tok, model, eff_max_len

@torch.inference_mode()
def token_surprisals_sliding(
    text: str, tok, model, max_len: int, window: int, stride: int
) -> Tuple[List[float], List[int]]:
    """
    Return per-token surprisals (in nats) and token ids for the entire text,
    computed via sliding windows so we can handle long docs.
    Note: surprisal excludes the first token in each window due to teacher forcing shift.
    We stitch windows end-to-end without overlap when stride == window. If you use overlap,
    this uses each window independently (no de-dup of logits); keep stride==window for clean stitching.
    """
    enc = tok(text, return_tensors="pt", truncation=False)
    ids = enc["input_ids"][0].to(DEVICE)
    L = ids.size(0)
    win = min(window, max_len)

    surprisals: List[float] = []
    toks: List[int] = []

    if L <= win:
        logits = model(input_ids=ids.unsqueeze(0)).logits  # [1, T, V]
        # shift for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[1:].contiguous()
        # per-token NLL (nats)
        ce = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                             shift_labels.view(-1),
                             reduction='none')
        s = ce.detach().float().tolist()
        # align token ids with these targets
        t = ids[1:].detach().tolist()
        return s, t

    # Sliding over long sequence
    i = 0
    first_chunk = True
    while i < L:
        j = min(i + win, L)
        chunk = ids[i:j].unsqueeze(0)
        logits = model(input_ids=chunk).logits  # [1, chunk_len, V]
        # shift inside chunk
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = chunk[0, 1:].contiguous()
        ce = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                             shift_labels.view(-1),
                             reduction='none')
        s_chunk = ce.detach().float().tolist()
        t_chunk = shift_labels.detach().tolist()

        # For non-overlapping windows (stride == window), we can append directly
        # If you use overlap, you'll double-score overlap regions; avoid overlap unless you handle trimming.
        surprisals.extend(s_chunk)
        toks.extend(t_chunk)

        if j == L: break
        i += stride
        first_chunk = False

    return surprisals, toks

def mean_nll_from_surprisals(surprisals: List[float]) -> float:
    # surprisals are per-token NLL (in nats) for T targets
    if not surprisals:
        return float("nan")
    return float(sum(surprisals) / len(surprisals))

def ppl_from_mean_nll(mean_nll: float) -> float:
    # PPL = exp(mean NLL)
    return float(math.exp(mean_nll))

def intra_parity_from_surprisals(surprisals: List[float], win: int, eps: float = 1e-8) -> Optional[float]:
    """
    Intra-sample parity: 1 - (std / mean) of windowed mean surprisals.
    Higher -> more uniform information rate. Returns None for short sequences.
    """
    T = len(surprisals)
    if T < max(win * 2, CFG["min_len_for_parity"]):
        return None
    # Moving average over surprisal sequence
    import numpy as np
    s = np.array(surprisals, dtype=np.float64)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    # 'valid' : only positions where the full window fits
    ws = np.convolve(s, kernel, mode='valid')
    mu = float(ws.mean())
    sigma = float(ws.std(ddof=0))
    cv = sigma / (mu + eps)
    return 1.0 - cv

# -------- Optional Inter-sample Parity (1 - JSD) helpers --------
def _entropy_base2(p):
    import numpy as np
    p = np.asarray(p, dtype=np.float64)
    mask = p > 0
    return float(-np.sum(p[mask] * np.log2(p[mask])))

def jsd_base2(p, q):
    import numpy as np
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    return 0.5 * _entropy_base2(p) + 0.5 * _entropy_base2(q) - _entropy_base2(m)

def build_ref_distribution(
    corpus_counts: Counter, vocab_size: int, alpha: float, cap_k: Optional[int] = None
):
    """
    Build smoothed unigram P_ref over [0..vocab_size-1].
    Optionally cap to top-K types; mass outside top-K is pooled into an <OTHER> bin.
    Returns (P_ref, id_mapping) where id_mapping maps original token id -> column index in P_ref.
    """
    import numpy as np
    if cap_k is not None:
        most_common = [tid for tid, _ in corpus_counts.most_common(cap_k)]
        id_to_col = {tid: i for i, tid in enumerate(most_common)}
        other_col = len(most_common)
        K = other_col + 1
        counts = np.full(K, alpha, dtype=np.float64)
        # fill
        for tid, c in corpus_counts.items():
            if tid in id_to_col:
                counts[id_to_col[tid]] += c
            else:
                counts[other_col] += c
    else:
        K = vocab_size
        counts = np.full(K, alpha, dtype=np.float64)
        for tid, c in corpus_counts.items():
            if tid < K:
                counts[tid] += c
        id_to_col = None

    P_ref = counts / counts.sum()
    return P_ref, id_to_col

def doc_distribution(token_ids: List[int], K: int, alpha: float, id_to_col: Optional[Dict[int,int]] = None):
    import numpy as np
    counts = np.full(K, alpha, dtype=np.float64)
    if id_to_col is None:
        for t in token_ids:
            if t < K:
                counts[t] += 1
    else:
        other_col = K - 1
        for t in token_ids:
            col = id_to_col.get(t, other_col)
            counts[col] += 1
    return counts / counts.sum()

# ----------------- MAIN -----------------
def main():
    print(f"Device: {DEVICE}  |  dtype: {DTYPE}")
    print("Loading model & tokenizer...")
    tok, model, eff_max = build_model(CFG["model_dir"])
    print(f"  model_dir={CFG['model_dir']}  eff_max_len={eff_max}")

    print(f"\nLoading dataset: {CFG['dataset_id']} / {CFG['split']}")
    ds = load_dataset(CFG["dataset_id"], split=CFG["split"])

    # (Optional) prepare structures for inter-parity (two-pass)
    all_doc_token_ids = []     # store per-doc token ids (for inter-parity)
    corpus_counts = Counter()
    will_inter = bool(CFG["compute_inter_parity"])

    print("\nScoring with PPL + Intra-Parity...")
    records = []
    for i, row in enumerate(ds):
        raw = pick_text(row)
        src = pick_source(row)
        text = normalize_text_basic(raw)

        # Token surprisals + ids
        surprisals, t_ids = token_surprisals_sliding(
            text, tok, model, eff_max, CFG["window"], CFG["stride"]
        )
        mnll = mean_nll_from_surprisals(surprisals)  # in nats
        ppl  = ppl_from_mean_nll(mnll)

        parity_intra = intra_parity_from_surprisals(
            surprisals, win=CFG["intra_win_tokens"]
        )

        if will_inter:
            all_doc_token_ids.append(t_ids)
            corpus_counts.update(t_ids)

        records.append({
            "idx": i,
            "source": src,
            "ppl": ppl,
            "mnll": mnll,
            "parity_intra": parity_intra,
            "text": raw,
        })

        if (i + 1) % 1000 == 0:
            print(f"  scored {i+1:,} rows")

        # Optional early stop for building the reference on a subset
        if will_inter and CFG["ref_subset_max_items"] is not None and (i + 1) >= CFG["ref_subset_max_items"]:
            # Still score all docs, but we won't update corpus_counts after this.
            will_inter = False  # stop accumulating counts; still keep doc ids if desired

    # (Optional) compute Inter-Parity (1 - JSD) in a second pass
    if CFG["compute_inter_parity"]:
        print("\nBuilding reference distribution for Inter-Parity (1 - JSD)...")
        vocab_size = int(getattr(tok, "vocab_size", 50000))
        cap_k = CFG["vocab_cap_for_jsd"]
        alpha = float(CFG["inter_smoothing_alpha"])

        P_ref, id_to_col = build_ref_distribution(
            corpus_counts, vocab_size=vocab_size, alpha=alpha, cap_k=cap_k
        )
        K = len(P_ref)

        print("Computing Inter-Parity for each document...")
        for rec, token_ids in zip(records, all_doc_token_ids):
            P_doc = doc_distribution(token_ids, K=K, alpha=alpha, id_to_col=id_to_col)
            jsd = jsd_base2(P_doc, P_ref)
            parity_inter = 1.0 - float(jsd)
            rec["parity_inter"] = parity_inter

    # Sort & print leaderboards by PPL
    k = CFG["top_k"]
    prev = CFG["preview_chars"]
    easiest = sorted(records, key=lambda r: r["ppl"])[:k]
    hardest = sorted(records, key=lambda r: r["ppl"], reverse=True)[:k]

    def shorten(s: str, n: int) -> str:
        s2 = re.sub(r"\s+", " ", s).strip()
        return s2 if len(s2) <= n else (s2[:n-1] + "…")

    print(f"\n=== Top {k} Easiest (lowest ppl) ===")
    for r in easiest:
        print(f"[idx {r['idx']:>6}] ppl={r['ppl']:.4f}  src={r['source'] or '-'}  parity_intra={('%.3f'%r['parity_intra']) if r['parity_intra'] is not None else 'NA'}  text=\"{shorten(r['text'], prev)}\"")

    print(f"\n=== Top {k} Most Difficult (highest ppl) ===")
    for r in hardest:
        print(f"[idx {r['idx']:>6}] ppl={r['ppl']:.4f}  src={r['source'] or '-'}  parity_intra={('%.3f'%r['parity_intra']) if r['parity_intra'] is not None else 'NA'}  text=\"{shorten(r['text'], prev)}\"")

    # Optional: write full CSV
    out_csv = "babylm10m_ppl_parity.csv"
    fieldnames = ["idx", "source", "ppl", "mnll", "parity_intra", "text"]
    if "parity_inter" in records[0]:
        fieldnames.insert(5, "parity_inter")  # before text

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            row = {k: r.get(k, None) for k in fieldnames}
            # Format floats
            if row["ppl"] is not None: row["ppl"] = f"{row['ppl']:.6f}"
            if row["mnll"] is not None: row["mnll"] = f"{row['mnll']:.8f}"
            if row["parity_intra"] is not None: row["parity_intra"] = f"{row['parity_intra']:.6f}"
            if "parity_inter" in row and row["parity_inter"] is not None:
                row["parity_inter"] = f"{row['parity_inter']:.6f}"
            w.writerow(row)

    print(f"\nWrote full scores to {out_csv}")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
