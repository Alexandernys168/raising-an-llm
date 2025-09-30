#!/usr/bin/env python3
# train_tokenizer_only.py
import os
from typing import Iterable

from datasets import load_dataset
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

# -------------------- CONFIG --------------------
CFG = {
    "dataset_name": "ltg/babylm-2024-baby-cosmo-fine-10m",
    "text_column": "text",
    "output_dir": "./runs/llama",     # where tokenizer files will be saved
    "vocab_size": 8196,
    "min_frequency": 2,
    "special_tokens": ["<s>", "</s>", "<|pad|>", "<|unk|>"],
    "add_prefix_space": True,         # important for clean decoding
}
# ------------------------------------------------

def stream_texts(ds, text_column: str) -> Iterable[str]:
    for ex in ds:
        t = ex.get(text_column, "")
        if isinstance(t, str) and t.strip():
            yield t

def train_tokenizer(corpus: Iterable[str], cfg=CFG) -> PreTrainedTokenizerFast:
    # Byte-Level BPE (GPT-2 style), with proper decoder to avoid Ġ/Ċ artifacts
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = NFKC()
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=cfg["add_prefix_space"])
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=cfg["vocab_size"],
        min_frequency=cfg["min_frequency"],
        special_tokens=cfg["special_tokens"],
        show_progress=True,
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)

    tok_fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    tok_fast.pad_token = "<|pad|>"
    tok_fast.unk_token = "<|unk|>"
    tok_fast.bos_token = "<s>"
    tok_fast.eos_token = "</s>"
    return tok_fast

def main():
    print(f"Loading dataset: {CFG['dataset_name']}")
    ds = load_dataset(CFG["dataset_name"])
    train_ds = ds["train"]  # train split is enough for tokenizer fitting

    print("Training Byte-Level BPE tokenizer...")
    tok = train_tokenizer(stream_texts(train_ds, CFG["text_column"]), CFG)

    os.makedirs(CFG["output_dir"], exist_ok=True)
    tok.save_pretrained(CFG["output_dir"])
    print(f"Saved tokenizer to: {CFG['output_dir']}")
    print(f"Vocab size (including specials): {len(tok)}")

    # Quick sanity check: encode+decode a sample
    sample = "Hello, Byte-Level BPE!  This should decode cleanly."

    ids = tok.encode(sample, add_special_tokens=False)
    dec = tok.decode(ids)
    print("\nSanity check:")
    print(" sample:", sample)
    print(" ids   :", ids[:40], "...")
    print(" decode:", dec)

if __name__ == "__main__":
    main()
