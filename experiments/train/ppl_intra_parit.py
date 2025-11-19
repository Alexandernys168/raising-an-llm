# label_rank_ppl_parity_meta.py
# Scores each example with:
#   - Perplexity (PPL)
#   - Intra-sample parity (steadiness of surprisal within the doc)
#   - Useful metadata (lengths, style proxies)
#
# Intra-parity definition:
#   1 - (std / mean) of the moving-average token surprisal (window=32 by default).
#   Higher => steadier information rate; Lower => spikier difficulty.

import math, os, re, unicodedata, csv
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ----------------- CONFIG -----------------
CFG = {
    "model_dir": "./runs/llama/checkpoint-4032",      # <- your trained checkpoint folder
    "dataset_id": "ltg/babylm-2024-baby-cosmo-fine-10m",
    "split": "train",

    # Forward-pass / scoring settings
    "max_len": 1024,         # max tokens per forward pass (<= model context)
    "window": 1024,          # sliding window size (targets per chunk ~ window-1)
    "stride": 1024,          # use stride==window for no-overlap (recommended)

    # Intra-parity smoothing
    "parity_win_tokens": 32, # moving-average window over token surprisals
    "min_tokens_for_parity": 64,  # require at least this many target tokens

    # Reporting
    "top_k": 100,            # how many to print in each list
    "preview_chars": 160,    # truncate text previews when printing

    # CSV output
    "out_csv": "babylm10m_ppl_parity_meta.csv",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if torch.cuda.is_available() else None
# ------------------------------------------

# ---------- text utils ----------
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

def shorten(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else (s[:n-1] + "…")

# ---------- metadata ----------
_word_re  = re.compile(r"[A-Za-z']+")
_token_re = re.compile(r"\S+")
_speaker_re = re.compile(r'^[A-Z][A-Za-z]+:', re.MULTILINE)

def metadata_from_text(text: str) -> Dict[str, float]:
    chars = len(text)
    lines = text.splitlines()
    num_lines = len(lines) if lines else 1
    # sentences: rough split (., !, ?)
    sents = re.split(r'[.!?]+', text)
    num_sents = max(1, sum(1 for s in sents if s.strip()))
    words = _word_re.findall(text)
    num_words = len(words)
    tokens_rough = _token_re.findall(text)
    num_tokens_rough = len(tokens_rough)

    quote_ratio = text.count('"') / max(1, chars)
    speaker_tag_ratio = (sum(1 for ln in lines if _speaker_re.match(ln)) / max(1, num_lines))
    avg_sent_len_words = num_words / max(1, num_sents)
    alpha_frac = num_words / max(1, num_tokens_rough)

    return {
        "char_len": chars,
        "num_lines": num_lines,
        "num_sents": num_sents,
        "num_words": num_words,
        "avg_sent_len_words": avg_sent_len_words,
        "quote_ratio": quote_ratio,
        "speaker_tag_ratio": speaker_tag_ratio,
        "alpha_frac": alpha_frac,
    }

# ---------- model ----------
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
    Compute per-token surprisals (NLL in nats) for the whole text using sliding windows.
    Returns:
      surprisals: list of size ~ total_targets (sum over chunks of (len-1))
      target_token_ids: aligned token ids for those targets
    Note: For each chunk, the first input token isn't predicted; targets are tokens 1..T-1 in the chunk.
    """
    enc = tok(text, return_tensors="pt", truncation=False)
    ids = enc["input_ids"][0].to(DEVICE)
    L = ids.size(0)
    win = min(window, max_len)

    surprisals: List[float] = []
    t_ids: List[int] = []

    if L <= win:
        logits = model(input_ids=ids.unsqueeze(0)).logits  # [1, T, V]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[1:].contiguous()
        ce = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        )
        surpr = ce.detach().float().tolist()
        t_ids = shift_labels.detach().tolist()
        return surpr, t_ids

    i = 0
    while i < L:
        j = min(i + win, L)
        chunk = ids[i:j].unsqueeze(0)  # [1, chunk_len]
        logits = model(input_ids=chunk).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = chunk[0, 1:].contiguous()
        ce = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        )
        surprisals.extend(ce.detach().float().tolist())
        t_ids.extend(shift_labels.detach().tolist())

        if j == L:
            break
        i += stride

    return surprisals, t_ids

def mean_nll_from_surprisals(surprisals: List[float]) -> float:
    return float(np.mean(surprisals)) if len(surprisals) else float("nan")

def ppl_from_mean_nll(mean_nll: float) -> float:
    return float(math.exp(mean_nll)) if math.isfinite(mean_nll) else float("nan")

def intra_parity_from_surprisals(
    surprisals: List[float], win: int, min_len: int, eps: float = 1e-8
) -> Optional[float]:
    """
    Intra-sample parity:
      1 - (std / mean) of the moving-average surprisal with window 'win'.
      Returns None if not enough tokens to estimate reliably.
    """
    T = len(surprisals)
    if T < max(min_len, win * 2):
        return None
    s = np.asarray(surprisals, dtype=np.float64)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    # moving average over valid positions
    ws = np.convolve(s, kernel, mode="valid")
    mu = float(ws.mean())
    sigma = float(ws.std(ddof=0))
    cv = sigma / (mu + eps)
    return 1.0 - cv

# ---------- main ----------
def main():
    print(f"Device: {DEVICE}  |  dtype: {DTYPE}")
    print("Loading model & tokenizer...")
    tok, model, eff_max = build_model(CFG["model_dir"])
    print(f"  model_dir={CFG['model_dir']}  eff_max_len={eff_max}")

    print(f"\nLoading dataset: {CFG['dataset_id']} / {CFG['split']}")
    ds = load_dataset(CFG["dataset_id"], split=CFG["split"])

    print("\nScoring with PPL + Intra-Parity (this may take a bit)...")
    records = []
    for i, row in enumerate(ds):
        raw = pick_text(row)
        src = pick_source(row)
        text = normalize_text_basic(raw)

        # token surprisals (nats) + ids
        surprisals, tgt_ids = token_surprisals_sliding(
            text, tok, model, eff_max, CFG["window"], CFG["stride"]
        )
        mnll = mean_nll_from_surprisals(surprisals)
        ppl  = ppl_from_mean_nll(mnll)
        parity_intra = intra_parity_from_surprisals(
            surprisals, win=CFG["parity_win_tokens"], min_len=CFG["min_tokens_for_parity"]
        )

        # metadata
        meta = metadata_from_text(raw)
        meta["token_len_model"] = len(tgt_ids) + 1  # approximate original tokens (targets + 1)

        records.append({
            "idx": i,
            "source": src or "",
            "ppl": ppl,
            "mnll": mnll,
            "parity_intra": parity_intra,
            "text": raw,
            **meta,
        })

        if (i + 1) % 1000 == 0:
            print(f"  scored {i+1:,} rows")

    # Sort by difficulty
    easiest = sorted(records, key=lambda r: (float("inf") if r["ppl"] is None else r["ppl"]))[:CFG["top_k"]]
    hardest = sorted(records, key=lambda r: (-float("inf") if r["ppl"] is None else -r["ppl"]))[:CFG["top_k"]]

    # Print results
    k = CFG["top_k"]
    prev = CFG["preview_chars"]
    print(f"\n=== Top {k} Easiest (lowest ppl) ===")
    for r in easiest:
        pintra = "NA" if r["parity_intra"] is None else f"{r['parity_intra']:.3f}"
        print(f"[idx {r['idx']:>6}] ppl={r['ppl']:.4f}  pintra={pintra}  src={r['source'] or '-'}  text=\"{shorten(r['text'], prev)}\"")

    print(f"\n=== Top {k} Most Difficult (highest ppl) ===")
    for r in hardest:
        pintra = "NA" if r["parity_intra"] is None else f"{r['parity_intra']:.3f}"
        print(f"[idx {r['idx']:>6}] ppl={r['ppl']:.4f}  pintra={pintra}  src={r['source'] or '-'}  text=\"{shorten(r['text'], prev)}\"")

    # Write CSV with full scores & metadata
    fieldnames = [
        "idx","source","ppl","mnll","parity_intra",
        "char_len","token_len_model","num_lines","num_sents","num_words",
        "avg_sent_len_words","quote_ratio","speaker_tag_ratio","alpha_frac","text"
    ]
    with open(CFG["out_csv"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            row = {k: r.get(k, None) for k in fieldnames}
            # format floats nicely
            if row["ppl"] is not None: row["ppl"] = f"{row['ppl']:.6f}"
            if row["mnll"] is not None: row["mnll"] = f"{row['mnll']:.8f}"
            if row["parity_intra"] is not None: row["parity_intra"] = f"{row['parity_intra']:.6f}"
            if row["avg_sent_len_words"] is not None: row["avg_sent_len_words"] = f"{float(row['avg_sent_len_words']):.3f}"
            if row["quote_ratio"] is not None: row["quote_ratio"] = f"{float(row['quote_ratio']):.6f}"
            if row["speaker_tag_ratio"] is not None: row["speaker_tag_ratio"] = f"{float(row['speaker_tag_ratio']):.6f}"
            if row["alpha_frac"] is not None: row["alpha_frac"] = f"{float(row['alpha_frac']):.6f}"
            w.writerow(row)

    print(f"\nWrote full scores + metadata to {CFG['out_csv']}")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
