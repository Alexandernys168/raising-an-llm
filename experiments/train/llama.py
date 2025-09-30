# train_from_scratch_babylm.py
import os, math, sys, random
from typing import Iterable

import torch
from datasets import load_dataset
from transformers import (
    PreTrainedTokenizerFast,
    LlamaConfig, LlamaForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer, TrainingArguments,
)
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

# -------------------- CONFIG (edit here) --------------------
CFG = {
    # Data
    "dataset_name": "roneneldan/TinyStories",
    "text_column": "text",
    "eval_holdout": 0.02,           # 2% of train for eval

    # Tokenizer (Byte-Level BPE, GPT-2 style)
    "vocab_size": 8196,
    "min_frequency": 2,
    "special_tokens": ["<s>", "</s>", "<|pad|>", "<|unk|>"],
    "add_prefix_space": True,       # IMPORTANT for clean decoding

    # Model (Llama-style; solid for ~10M tokens)
    "max_len": 1024,
    "hidden_size": 576,             # d_model
    "n_layer": 12,
    "n_head": 9,                    # must divide hidden_size evenly
    "n_kv_head": 3,                 # GQA (<= n_head, divides n_head)
    "intermediate_size": 1536,      # ~2.7x d_model with SwiGLU works well
    "rope_theta": 500000.0,

    # Train
    "output_dir": "./runs/llama-tinystories",
    "seed": 42,
    "epochs": 3,
    "batch_size": 16,
    "lr": 3e-4,
    "warmup_steps": 1000,
    "weight_decay": 0.1,
    "logging_steps": 50,
    "gradient_checkpointing": True,
}
# ------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def stream_texts(ds, text_column: str) -> Iterable[str]:
    for ex in ds:
        t = ex.get(text_column, "")
        if isinstance(t, str) and t.strip():
            yield t

def train_tokenizer(corpus: Iterable[str], vocab_size: int, min_frequency: int, special_tokens, add_prefix_space: bool):
    """
    Train a proper Byte-Level BPE with:
      - NFKC normalization
      - ByteLevel pre-tokenizer **with add_prefix_space=True**
      - ByteLevel decoder (prevents Ġ / Ċ artifacts)
    """
    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.normalizer = NFKC()
    tok.pre_tokenizer = ByteLevel(add_prefix_space=add_prefix_space)
    tok.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        show_progress=True,
    )
    tok.train_from_iterator(corpus, trainer=trainer)

    # Wrap as HF fast tokenizer and set specials
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok)
    hf_tok.pad_token = "<|pad|>"
    hf_tok.unk_token = "<|unk|>"
    hf_tok.bos_token = "<s>"
    hf_tok.eos_token = "</s>"

    # Optional niceties
    hf_tok.model_max_length = CFG["max_len"]
    hf_tok.clean_up_tokenization_spaces = True
    return hf_tok

def build_model(tokenizer: PreTrainedTokenizerFast):
    cfg = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=CFG["hidden_size"],
        intermediate_size=CFG["intermediate_size"],
        num_hidden_layers=CFG["n_layer"],
        num_attention_heads=CFG["n_head"],
        num_key_value_heads=CFG["n_kv_head"],  # GQA
        max_position_embeddings=CFG["max_len"],
        rope_theta=CFG["rope_theta"],
        tie_word_embeddings=True,
        use_cache=False,
    )
    model = LlamaForCausalLM(cfg)
    # ensure embedding size matches tokenizer size
    model.resize_token_embeddings(len(tokenizer))
    if CFG["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    return model

def main():
    set_seed(CFG["seed"])

    # 1) Load dataset
    ds = load_dataset(CFG["dataset_name"])
    train_raw = ds["validation"].shuffle(seed=CFG["seed"])
    split = train_raw.train_test_split(test_size=CFG["eval_holdout"], seed=CFG["seed"])
    train_ds, eval_ds = split["train"], split["test"]

    # 2) Train tokenizer on TRAIN ONLY (no eval leakage)
    print("Training Byte-Level BPE tokenizer...")
    tok = train_tokenizer(
        corpus=stream_texts(train_ds, CFG["text_column"]),
        vocab_size=CFG["vocab_size"],
        min_frequency=CFG["min_frequency"],
        special_tokens=CFG["special_tokens"],
        add_prefix_space=CFG["add_prefix_space"],
    )

    # Save tokenizer (so checkpoints are self-contained)
    os.makedirs(CFG["output_dir"], exist_ok=True)
    tok.save_pretrained(CFG["output_dir"])
    print(f"Saved tokenizer to: {CFG['output_dir']}  |  vocab_size={len(tok)}")

    # 3) Tokenize datasets
    def tok_map(batch):
        return tok(
            batch[CFG["text_column"]],
            truncation=True,
            max_length=CFG["max_len"],
            padding=False,
            return_token_type_ids=False,  # avoid unused kwargs later
        )
    cols = train_ds.column_names
    train_tok = train_ds.map(tok_map, batched=True, remove_columns=cols)
    eval_tok  = eval_ds.map(tok_map,  batched=True, remove_columns=cols)

    # 4) Model from scratch (random init)
    model = build_model(tok)

    # 5) Collator & training args
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    training_args = TrainingArguments(
        output_dir=CFG["output_dir"],
        per_device_train_batch_size=CFG["batch_size"],
        per_device_eval_batch_size=CFG["batch_size"],
        learning_rate=CFG["lr"],
        weight_decay=CFG["weight_decay"],
        warmup_steps=CFG["warmup_steps"],
        num_train_epochs=CFG["epochs"],
        logging_steps=CFG["logging_steps"],
        seed=CFG["seed"],
        fp16=torch.cuda.is_available(),
        # bf16 optional if your GPU supports it:
        # bf16=(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=collator,
    )

    # 6) Train
    trainer.train()

    # 7) Evaluate ppl
    metrics = trainer.evaluate(eval_dataset=eval_tok)
    eval_loss = metrics["eval_loss"]
    ppl = float("inf") if eval_loss > 20 else math.exp(eval_loss)
    print(f"Eval loss: {eval_loss:.4f}")
    print(f"Eval perplexity: {ppl:.4f}")

    # 8) Save final model and tokenizer together
    trainer.save_model(CFG["output_dir"])
    tok.save_pretrained(CFG["output_dir"])
    print(f"Saved model + tokenizer to: {CFG['output_dir']}")

if __name__ == "__main__":
    main()
