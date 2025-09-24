# compute_ppl_ensemble_ranked.py
# Ranks samples by ensemble PPL (hardest → easiest).

import math, re, string, unicodedata
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

# ================== CONFIG ==================
MODELS = [
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
    "EleutherAI/pythia-1.4b-deduped",
    "microsoft/phi-2",
]
MODEL_TAGS = ["tl1.1b", "py1.4b", "phi2"]  # same order as MODELS

DATASET_ID = "ltg/babylm-2024-baby-cosmo-fine-10m"
SPLIT = "train"
MAX_LEN = 1024
TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else None

# Rank these strings (if empty, it will use INDICES from the dataset)
CUSTOM_TEXTS = [
    #"Paris is the capital of France.",
    #"The quick brown fox jumps over the lazy dog.",
    #"The mitochondria is the powerhouse of the cell.",
    #"The capital of Sweden is Stockholm.",
    #"Berlin is a city in France.",
    #"Shakespeare wrote novels in the twentieth century.",
    #"My name is John.",
    #"My name is Zacharias-Łukasz.",
    #"Her name is X Æ A-12.",
    #"stockholm is the Capital of sweden.",
    #"Th quik brownn fox jumpd ovver teh lazi dog.",
    #"Hej, hur mår du idag?",
    #"¿Cómo estás? Estoy bien, gracias.",
    #"東京は日本の首都です。",
    #"The price was $1,234.56 on 12/31/2024.",
    #"At 09:45 UTC on 2025-09-23, the server rebooted.",
    #"def add(a, b):\n    return a + b",
    #"E = mc^2 relates energy to mass and the speed of light.",
    #"Although the experiment appeared successful at first, subsequent analyses revealed confounding variables that forced the team to rerun the study under stricter conditions.",
    #"“I can’t believe it,” she whispered, “it’s already midnight.”",
    #"Stockholm is Sweden’s largest city.",
    #"Sweden’s largest city is Stockholm.",
]
INDICES = [i*100 for i in range(100)]  # used only if CUSTOM_TEXTS is empty
# ============================================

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
    raise ValueError("No text field found in the sample row.")

def build_model(model_id: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=TORCH_DTYPE).to(device).eval()
    model_max = getattr(tok, "model_max_length", None)
    eff_max_len = min(MAX_LEN, model_max) if isinstance(model_max, int) and 0 < model_max < 10**9 else MAX_LEN
    return tok, model, eff_max_len

def mean_nll_sliding(text, tok, model, device: str, max_len: int, window=1024, stride=512):
    enc = tok(text, return_tensors="pt", truncation=False)
    ids = enc["input_ids"][0]
    L = ids.size(0)
    if L <= window:
        with torch.no_grad():
            out = model(input_ids=ids.unsqueeze(0).to(device), labels=ids.unsqueeze(0).to(device))
        return float(out.loss.item())

    losses, i = [], 0
    while i < L:
        j = min(i + window, L)
        chunk = ids[i:j].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(input_ids=chunk, labels=chunk)
        losses.append(float(out.loss.item()))
        if j == L: break
        i += stride
    return sum(losses) / len(losses)

def compact_preview(text: str, n=1000):
    pv = text.replace("\n", " ")
    return pv if len(pv) <= n else pv[:n] + "..."

def score_texts(texts):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Load models once
    packs = [(mid, *build_model(mid, device)) for mid in MODELS]

    results = []
    for i, raw in enumerate(texts):
        text = normalize_text_basic(raw)
        mnlls, ppls = [], []
        for (_, tok, mdl, eff_max) in packs:
            m = mean_nll_sliding(text, tok, mdl, device, eff_max)
            mnlls.append(m)
            ppls.append(math.exp(m))
        ens_ppl = math.exp(sum(mnlls) / len(mnlls))
        results.append({
            "idx": i,
            "text": raw,
            "ppls": ppls,              # same order as MODEL_TAGS
            "ens": ens_ppl
        })

    # Rank by ensemble PPL: highest (hardest) → lowest (easiest)
    results.sort(key=lambda r: r["ens"], reverse=True)

    # Pretty print ranking
    print("\n=== Difficulty ranking (hardest → easiest) ===\n")
    for rank, r in enumerate(results, 1):
        per_model = " | ".join(f"{tag}={p:.3f}" for tag, p in zip(MODEL_TAGS, r["ppls"]))
        print(f"{rank:2d}. ens={r['ens']:.3f}  [{per_model}]")
        print(f"    {compact_preview(r['text'])}\n")

def main():
    if CUSTOM_TEXTS:
        score_texts(CUSTOM_TEXTS)
        return
    ds = load_dataset(DATASET_ID, split=SPLIT)
    texts = [pick_text(ds[i]) for i in INDICES if 0 <= i < len(ds)]
    score_texts(texts)

if __name__ == "__main__":
    main()
