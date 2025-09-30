# label_and_rank_ppl.py
# Uses YOUR trained model to label each example with ppl, then prints top-100 easiest & hardest.

import math, os, re, string, unicodedata
from typing import List, Tuple
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ----------------- CONFIG -----------------
CFG = {
    "model_dir": "./runs/llama-tinystories/checkpoint-4041",          # <- your trained checkpoint folder
    "dataset_id": "ltg/babylm-2024-baby-cosmo-fine-10m",
    "split": "train",
    "max_len": 512,       # model context cap used for heur + fast path
    "window": 1024,        # sliding window size
    "stride": 1024,        # 1024 = no overlap; 512 = 50% overlap
    "top_k": 100,          # how many to print in each list
    "preview_chars": 160,  # truncate text previews when printing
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
def mean_nll_sliding(text: str, tok, model, max_len: int, window: int, stride: int) -> float:
    """Mean NLL over the text using sliding windows (handles long docs)."""
    enc = tok(text, return_tensors="pt", truncation=False)
    ids = enc["input_ids"][0].to(DEVICE)
    L = ids.size(0)
    win = min(window, max_len)

    if L <= win:  # fits in one go
        out = model(input_ids=ids.unsqueeze(0), labels=ids.unsqueeze(0))
        return float(out.loss.item())

    losses, i = [], 0
    while i < L:
        j = min(i + win, L)
        chunk = ids[i:j].unsqueeze(0)
        out = model(input_ids=chunk, labels=chunk)
        losses.append(float(out.loss.item()))
        if j == L:
            break
        i += stride
    return sum(losses) / len(losses)

def shorten(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else (s[:n-1] + "…")

def main():
    print(f"Device: {DEVICE}  |  dtype: {DTYPE}")
    print("Loading model & tokenizer...")
    tok, model, eff_max = build_model(CFG["model_dir"])
    print(f"  model_dir={CFG['model_dir']}  eff_max_len={eff_max}")

    print(f"\nLoading dataset: {CFG['dataset_id']} / {CFG['split']}")
    ds = load_dataset(CFG["dataset_id"], split=CFG["split"])

    print("\nScoring with ppl (this may take a bit)...")
    records = []
    for i, row in enumerate(ds):
        raw = pick_text(row)
        src = pick_source(row)
        text = normalize_text_basic(raw)

        mnll = mean_nll_sliding(text, tok, model, eff_max, CFG["window"], CFG["stride"])
        ppl  = math.exp(mnll)
        records.append({
            "idx": i,
            "source": src,
            "ppl": ppl,
            "mnll": mnll,
            "text": raw,
        })

        if (i + 1) % 1000 == 0:
            print(f"  scored {i+1:,} rows")

    # Sort by difficulty
    easiest  = sorted(records, key=lambda r: r["ppl"])[:CFG["top_k"]]
    hardest  = sorted(records, key=lambda r: r["ppl"], reverse=True)[:CFG["top_k"]]

    # Print results
    k = CFG["top_k"]
    prev = CFG["preview_chars"]
    print(f"\n=== Top {k} Easiest (lowest ppl) ===")
    for r in easiest:
        print(f"[idx {r['idx']:>6}] ppl={r['ppl']:.4f}  src={r['source'] or '-'}  text=\"{shorten(r['text'], prev)}\"")

    print(f"\n=== Top {k} Most Difficult (highest ppl) ===")
    for r in hardest:
        print(f"[idx {r['idx']:>6}] ppl={r['ppl']:.4f}  src={r['source'] or '-'}  text=\"{shorten(r['text'], prev)}\"")

    #Optional: write a CSV with full scores (uncomment to save)
    import csv
    out_csv = "babylm10m_ppl_scored_single_model.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "source", "ppl", "mnll", "text"])
        for r in records:
            w.writerow([r["idx"], r["source"], f"{r['ppl']:.6f}", f"{r['mnll']:.8f}", r["text"]])
    print(f"\nWrote full scores to {out_csv}")

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
