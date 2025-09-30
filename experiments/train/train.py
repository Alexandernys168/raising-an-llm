# train_ppl_babylm.py
import os, math, numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    GPT2Config, GPT2LMHeadModel,
    DataCollatorForLanguageModeling,
    Trainer, TrainingArguments,
)
import torch

# -------- training config (edit here) --------
CFG = {
    "dataset_name": "ltg/babylm-2024-baby-cosmo-fine-10m",
    "text_column": "text",       # dataset has a 'text' column
    "output_dir": "./runs/babylm-simple",
    "seed": 42,
    # model shape (tiny, fast)
    "max_len": 512,
    "n_embd": 512,
    "n_layer": 8,
    "n_head": 8,
    "n_inner": 1024,             # FFN hidden size
    # training
    "epochs": 4,
    "batch_size": 16,
    "lr": 3e-4,
    "warmup_steps": 200,
    "weight_decay": 0.1,
    "logging_steps": 50,
}
# --------------------------------------------

def main():
    # 1) Load dataset from Hugging Face
    ds = load_dataset(CFG["dataset_name"])
    train_split = ds["train"]

    # If no eval split, carve 2% from train for evaluation
    split = train_split.shuffle(seed=CFG["seed"]).train_test_split(test_size=0.02, seed=CFG["seed"])
    train_ds, eval_ds = split["train"], split["test"]

    # 2) Tokenizer (reuse GPT-2 tokenizer for simplicity)
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tok_map(batch):
        return tok(
            batch[CFG["text_column"]],
            truncation=True,
            max_length=CFG["max_len"],
            padding=False,
        )

    cols = train_ds.column_names
    train_tok = train_ds.map(tok_map, batched=True, remove_columns=cols)
    eval_tok  = eval_ds.map(tok_map,  batched=True, remove_columns=cols)

    # 3) Tiny GPT2-style model from scratch
    cfg = GPT2Config(
        vocab_size=len(tok),
        n_positions=CFG["max_len"],
        n_ctx=CFG["max_len"],
        n_embd=CFG["n_embd"],
        n_layer=CFG["n_layer"],
        n_head=CFG["n_head"],
        n_inner=CFG["n_inner"],
        layer_norm_epsilon=1e-5,
        bos_token_id=tok.bos_token_id or tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    model = GPT2LMHeadModel(cfg)
    model.resize_token_embeddings(len(tok))

    # 4) Collator & training args
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    os.makedirs(CFG["output_dir"], exist_ok=True)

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
        fp16=torch.cuda.is_available(),  # use fp16 only if CUDA is available
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=collator,
    )

    trainer.train()
    metrics = trainer.evaluate(eval_dataset=eval_tok)
    import math
    eval_loss = metrics["eval_loss"]
    ppl = float("inf") if eval_loss > 20 else math.exp(eval_loss)
    print(f"Eval loss: {eval_loss:.4f}")
    print(f"Eval perplexity: {ppl:.4f}")


    # Uncomment if you want full-train ppl (can take longer):
    # print("Train split perplexity:", dataset_ppl(train_tok))

if __name__ == "__main__":
    main()
