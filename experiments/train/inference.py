# finish_sentences.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

CFG = {
    "model_dir": "./runs/llama/checkpoint-4032",
    "max_new_tokens": 40,
    "preset": "balanced",  # "deterministic", "balanced", "creative"
    "dtype": "auto",       # "auto" | "bf16" | "fp16" | "fp32"
}

PRESETS = {
    "deterministic": dict(do_sample=False, temperature=1.0, top_p=1.0, top_k=0,
                          repetition_penalty=1.1, no_repeat_ngram_size=3, max_new_tokens=40),
    "balanced":      dict(do_sample=True,  temperature=0.7, top_p=0.9, top_k=50,
                          repetition_penalty=1.1, no_repeat_ngram_size=3, max_new_tokens=40),
    "creative":      dict(do_sample=True,  temperature=0.9, top_p=0.95, top_k=50,
                          repetition_penalty=1.05, no_repeat_ngram_size=2, max_new_tokens=60),
}

def pick_dtype():
    if CFG["dtype"] == "auto":
        if torch.cuda.is_available():
            # Prefer bfloat16 on Ampere+; else fp16; else fp32
            major = torch.cuda.get_device_capability(0)[0]
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[CFG["dtype"]]

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(CFG["model_dir"], use_fast=True)
    # Use the tokenizer’s saved special tokens (from your BPE training)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token  # fallback, though your tokenizer likely has <|pad|>
    dtype = pick_dtype()
    model = AutoModelForCausalLM.from_pretrained(CFG["model_dir"])
    model.to(device, dtype=dtype).eval()
    return tok, model, device

@torch.no_grad()
def complete(prompt, tok, model, device):
    p = PRESETS[CFG["preset"]]
    max_ctx = getattr(model.config, "max_position_embeddings", 1024)
    max_prompt_len = max(8, max_ctx - p["max_new_tokens"])

    enc = tok(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_len,
        return_token_type_ids=False,   # <- don't create them
    ).to(device)
    enc.pop("token_type_ids", None)    # <- guard if present

    out = model.generate(
        **enc,
        max_new_tokens=p["max_new_tokens"],
        do_sample=p["do_sample"],
        temperature=p["temperature"],
        top_p=p["top_p"],
        top_k=p["top_k"],
        repetition_penalty=p["repetition_penalty"],
        no_repeat_ngram_size=p["no_repeat_ngram_size"],
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
    )
    return tok.decode(out[0][enc["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def main():
    tok, model, device = load_model()
    print("Type a prompt and press Enter. Empty line to quit.")
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            break
        print("→", complete(prompt, tok, model, device))

if __name__ == "__main__":
    main()
