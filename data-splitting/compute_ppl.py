# run_ensemble_to_csv.py
# Score the full BabyLM-2024 10M (train split) with an ensemble and write CSV.
# Prints elapsed time & throughput every 1000 lines.

import csv, math, os, sys, time, argparse, re, string, unicodedata
from typing import List, Tuple
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ----------------- CONFIG (can be overridden by CLI) -----------------
DEFAULT_MODELS = [
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
    "EleutherAI/pythia-1.4b-deduped",
    "microsoft/phi-2",
]
DEFAULT_TAGS   = ["tl1.1b", "py1.4b", "phi2"]  # short labels in same order
DATASET_ID     = "ltg/babylm-2024-baby-cosmo-fine-10m"
SPLIT          = "train"
MAX_LEN        = 1024
WINDOW         = 1024   # sliding window size (use MAX_LEN)
STRIDE         = 1024   # 1024 = no overlap; 512 = 50% overlap
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE          = torch.float16 if torch.cuda.is_available() else None
PRINT_EVERY    = 1000
# ---------------------------------------------------------------------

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
    # If truly no string, stringify the row (last resort)
    return str(row)

def pick_source(row: dict) -> str:
    # Try common source-ish fields
    for key in ("source", "domain", "corpus", "dataset", "origin"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key]
    return ""

def build_model(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=DTYPE).to(DEVICE).eval()
    model_max = getattr(tok, "model_max_length", None)
    eff_max_len = min(MAX_LEN, model_max) if isinstance(model_max, int) and 0 < model_max < 10**9 else MAX_LEN
    return tok, model, eff_max_len

@torch.inference_mode()
def mean_nll_sliding(text: str, tok, model, max_len: int, window: int, stride: int) -> float:
    # Tokenize once without truncation; then slide windows
    enc = tok(text, return_tensors="pt", truncation=False)
    ids = enc["input_ids"][0].to(DEVICE)
    L = ids.size(0)

    # Fast path: single shot if it fits
    win = min(window, max_len)
    if L <= win:
        out = model(input_ids=ids.unsqueeze(0), labels=ids.unsqueeze(0))
        return float(out.loss.item())

    # Sliding windows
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

def simple_sentence_count(text: str) -> int:
    s = re.sub(r"[.!?]+", ".", text)
    parts = [p.strip() for p in re.split(r"[.\n]+", s)]
    parts = [p for p in parts if p]
    return max(1, len(parts))

def compute_heuristics(text: str, ref_tok, max_len: int):
    # Basic counts
    num_chars = len(text)
    num_sent = simple_sentence_count(text)
    words = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
    num_words = max(1, len(words))
    uniq_words = len(set(w.lower() for w in words))

    # GPT-2-style token count proxy
    enc = ref_tok(text, return_tensors="pt", truncation=True, max_length=max_len)
    tokens_gpt2 = int(enc["input_ids"].size(-1))

    letters = sum(ch.isalpha() for ch in text)
    digits  = sum(ch.isdigit() for ch in text)
    punct   = sum(ch in set(string.punctuation + "“”‘’—–·•…") for ch in text)
    uppers  = sum(ch.isupper() for ch in text)

    heur = {
        "words": num_words,
        "sents": num_sent,
        "wps": (num_words / max(1, num_sent)),
        "ttr": (uniq_words / num_words),
        "tokens": tokens_gpt2,
        "ppw": (tokens_gpt2 / num_words),
        "digit_ratio": (digits / max(1, num_chars)),
        "punct_ratio": (punct / max(1, num_chars)),
        "upper_ratio": (uppers / max(1, letters) if letters else 0.0),
        "nonascii": int(any(ord(c) > 127 for c in text)),
    }

    # Optional readability (if textstat available)
    try:
        import textstat
        heur["fk_grade"] = float(textstat.flesch_kincaid_grade(text))
        heur["flesch_re"] = float(textstat.flesch_reading_ease(text))
    except Exception:
        heur["fk_grade"] = ""
        heur["flesch_re"] = ""

    return heur

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="babylm10m_ppl.csv", help="Output CSV path")
    ap.add_argument("--models", type=str, nargs="+", default=DEFAULT_MODELS, help="HF model IDs")
    ap.add_argument("--tags", type=str, nargs="+", default=DEFAULT_TAGS, help="Short labels for models")
    ap.add_argument("--max_len", type=int, default=MAX_LEN)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--print_every", type=int, default=PRINT_EVERY)
    ap.add_argument("--dataset", type=str, default=DATASET_ID)
    ap.add_argument("--split", type=str, default=SPLIT)
    return ap.parse_args()

def main():
    args = parse_args()
    assert len(args.models) == len(args.tags), "models and tags must have same length"

    print(f"Device: {DEVICE}  |  dtype: {DTYPE}  |  max_len={args.max_len}  window={args.window}  stride={args.stride}")
    print("Loading models...")
    packs: List[Tuple[str, AutoTokenizer, AutoModelForCausalLM, int]] = []
    for mid in args.models:
        tok, mdl, eff_max = build_model(mid)
        packs.append((mid, tok, mdl, eff_max))
        print(f"  loaded {mid} (eff_max_len={eff_max})")

    # Reference tokenizer for heuristics (first model)
    ref_tok = packs[0][1]

    print(f"\nLoading dataset: {args.dataset} / {args.split}")
    ds = load_dataset(args.dataset, split=args.split)

    # Prepare CSV
    fieldnames = [
        "idx", "source", "text",
    ]
    # Per-model outputs
    for tag in args.tags:
        fieldnames += [f"mnll_{tag}", f"ppl_{tag}"]
    fieldnames += ["ppl_ensemble",
                   "words","sents","wps","ttr","tokens","ppw",
                   "digit_ratio","punct_ratio","upper_ratio","nonascii",
                   "fk_grade","flesch_re"]

    out_path = args.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    f = open(out_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    print("\nScoring...")
    t0 = time.time()
    t_last = t0
    tokens_processed = 0

    for i, row in enumerate(ds):
        raw = pick_text(row)
        src = pick_source(row)
        text = normalize_text_basic(raw)

        # Score with each model
        mnlls, ppls = [], []
        for (_, tok, mdl, eff_max) in packs:
            m = mean_nll_sliding(text, tok, mdl, eff_max, window=args.window, stride=args.stride)
            mnlls.append(m)
            ppls.append(math.exp(m))

            # crude token count for throughput: use the tokenizer length of the first model
        tok_len = packs[0][1](text, return_tensors="pt", truncation=False)["input_ids"].size(-1)
        tokens_processed += int(tok_len)

        # Ensemble (avg mean-NLL then exp)
        ppl_ens = math.exp(sum(mnlls) / len(mnlls))

        # Heuristics
        heur = compute_heuristics(text, ref_tok, args.max_len)

        # Write CSV row
        rec = {
            "idx": i,
            "source": src,
            "text": raw,
            "ppl_ensemble": f"{ppl_ens:.6f}",
            "words": heur["words"], "sents": heur["sents"], "wps": f"{heur['wps']:.6f}",
            "ttr": f"{heur['ttr']:.6f}", "tokens": heur["tokens"], "ppw": f"{heur['ppw']:.6f}",
            "digit_ratio": f"{heur['digit_ratio']:.6f}",
            "punct_ratio": f"{heur['punct_ratio']:.6f}",
            "upper_ratio": f"{heur['upper_ratio']:.6f}",
            "nonascii": heur["nonascii"],
            "fk_grade": heur["fk_grade"],
            "flesch_re": heur["flesch_re"],
        }
        for tag, m, p in zip(args.tags, mnlls, ppls):
            rec[f"mnll_{tag}"] = f"{m:.8f}"
            rec[f"ppl_{tag}"]  = f"{p:.6f}"

        writer.writerow(rec)

        # Progress every N lines
        if (i + 1) % args.print_every == 0:
            now = time.time()
            dt = now - t_last
            total = now - t0
            tok_per_s = tokens_processed / total if total > 0 else 0.0
            print(f"[{i+1:,}] chunk_time={dt:6.2f}s  total_time={total/3600:6.2f}h  tokens={tokens_processed:,}  throughput={tok_per_s:,.1f} tok/s")
            t_last = now

    f.close()
    total = time.time() - t0
    print(f"\nDone. Wrote: {out_path}")
    print(f"Total rows: {len(ds):,}  |  Total time: {total/3600:.2f} h  |  Avg throughput: {tokens_processed/total:,.1f} tok/s")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
