#!/usr/bin/env python3
"""Calculate training statistics: tokens seen and FLOPs per epoch."""

import yaml
import json
from pathlib import Path

def calculate_model_params(config):
    """Calculate total model parameters from config."""
    model_cfg = config["model"]["model_config"]

    hidden_size = model_cfg["hidden_size"]
    num_layers = model_cfg["num_hidden_layers"]
    intermediate_size = model_cfg["intermediate_size"]
    vocab_size = model_cfg["vocab_size"]
    num_attention_heads = model_cfg["num_attention_heads"]
    num_kv_heads = model_cfg.get("num_key_value_heads", num_attention_heads)

    # Embedding parameters
    embed_params = vocab_size * hidden_size

    # Per-layer parameters
    # Attention: Q, K, V projections + output projection
    head_dim = hidden_size // num_attention_heads
    q_params = hidden_size * hidden_size
    k_params = hidden_size * (num_kv_heads * head_dim)
    v_params = hidden_size * (num_kv_heads * head_dim)
    o_params = hidden_size * hidden_size
    attention_params = q_params + k_params + v_params + o_params

    # MLP: gate, up, down projections (for SiLU/SwiGLU)
    mlp_params = 3 * hidden_size * intermediate_size

    # Layer norms (2 per layer)
    ln_params = 2 * hidden_size

    layer_params = attention_params + mlp_params + ln_params

    # Final layer norm
    final_ln_params = hidden_size

    # Output projection (if not tied with embeddings)
    if not model_cfg.get("tie_word_embeddings", False):
        output_params = vocab_size * hidden_size
    else:
        output_params = 0

    total_params = embed_params + (num_layers * layer_params) + final_ln_params + output_params

    return total_params

def calculate_flops_per_token(num_params, num_layers, hidden_size, intermediate_size, sequence_length, num_attention_heads):
    """
    Calculate FLOPs per token for forward pass.
    Using the approximation: 6 * N for forward + backward (or 2 * N for forward only)

    More detailed calculation:
    - Attention: 4 * seq_len * hidden^2 + 2 * seq_len^2 * hidden
    - MLP: 6 * seq_len * hidden * intermediate (for SwiGLU)
    - Per layer, per token
    """
    # Simplified: ~6N FLOPs per token for forward+backward pass
    # This is the commonly used approximation
    flops_per_token = 6 * num_params

    return flops_per_token

def main():
    config_path = Path("/home/matah/raising-an-llm/nanotron_liunlp/examples/hypercloning/hypercloning_baseline.yaml")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Extract relevant parameters
    micro_batch_size = config["tokens"]["micro_batch_size"]
    sequence_length = config["tokens"]["sequence_length"]
    train_steps = config["tokens"]["train_steps"]
    batch_accumulation = config["tokens"].get("batch_accumulation_per_replica", 1)
    dp_size = config["parallelism"]["dp"]

    model_cfg = config["model"]["model_config"]
    hidden_size = model_cfg["hidden_size"]
    num_layers = model_cfg["num_hidden_layers"]
    intermediate_size = model_cfg["intermediate_size"]
    num_attention_heads = model_cfg["num_attention_heads"]

    # Calculate global batch size
    global_batch_size = micro_batch_size * batch_accumulation * dp_size

    # Calculate model parameters
    num_params = calculate_model_params(config)

    # Extract epoch information from data_stages
    data_stages = config["data_stages"]
    num_epochs = len(data_stages)

    # Calculate steps per epoch (from stage boundaries)
    epoch_steps = []
    for i, stage in enumerate(data_stages):
        start_step = stage["start_training_step"]
        if i < len(data_stages) - 1:
            end_step = data_stages[i + 1]["start_training_step"] - 1
        else:
            end_step = train_steps
        steps = end_step - start_step + 1
        epoch_steps.append(steps)

    # Calculate tokens per step
    tokens_per_step = global_batch_size * sequence_length

    # Calculate FLOPs per token
    flops_per_token = calculate_flops_per_token(
        num_params, num_layers, hidden_size,
        intermediate_size, sequence_length, num_attention_heads
    )

    # Calculate stats
    stats = {
        "model": {
            "parameters": num_params,
            "parameters_millions": round(num_params / 1e6, 2),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "intermediate_size": intermediate_size,
        },
        "training": {
            "total_train_steps": train_steps,
            "micro_batch_size": micro_batch_size,
            "global_batch_size": global_batch_size,
            "sequence_length": sequence_length,
            "num_epochs": num_epochs,
        },
        "per_step": {
            "tokens": tokens_per_step,
            "flops": tokens_per_step * flops_per_token,
        },
        "total": {
            "tokens": train_steps * tokens_per_step,
            "tokens_billions": round(train_steps * tokens_per_step / 1e9, 4),
            "flops": train_steps * tokens_per_step * flops_per_token,
            "flops_in_exaflops": round(train_steps * tokens_per_step * flops_per_token / 1e18, 6),
        },
        "per_epoch": []
    }

    # Calculate per-epoch stats
    for i, steps in enumerate(epoch_steps):
        epoch_tokens = steps * tokens_per_step
        epoch_flops = epoch_tokens * flops_per_token

        epoch_stats = {
            "epoch": i + 1,
            "name": data_stages[i]["name"],
            "start_step": data_stages[i]["start_training_step"],
            "steps": steps,
            "tokens": epoch_tokens,
            "tokens_millions": round(epoch_tokens / 1e6, 2),
            "flops": epoch_flops,
            "flops_in_petaflops": round(epoch_flops / 1e15, 4),
        }
        stats["per_epoch"].append(epoch_stats)

    # Print summary
    print("=" * 60)
    print("TRAINING STATISTICS")
    print("=" * 60)
    print()

    print("MODEL:")
    print(f"  Parameters: {num_params:,} ({stats['model']['parameters_millions']}M)")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Num layers: {num_layers}")
    print(f"  Intermediate size: {intermediate_size}")
    print()

    print("TRAINING CONFIG:")
    print(f"  Total steps: {train_steps:,}")
    print(f"  Micro batch size: {micro_batch_size}")
    print(f"  Global batch size: {global_batch_size}")
    print(f"  Sequence length: {sequence_length}")
    print(f"  Number of epochs: {num_epochs}")
    print()

    print("TOTALS:")
    print(f"  Total tokens: {stats['total']['tokens']:,} ({stats['total']['tokens_billions']}B)")
    print(f"  Total FLOPs: {stats['total']['flops']:.2e} ({stats['total']['flops_in_exaflops']} ExaFLOPs)")
    print()

    print("PER EPOCH:")
    print("-" * 60)
    for epoch in stats["per_epoch"]:
        print(f"  {epoch['name']}:")
        print(f"    Steps: {epoch['steps']:,} (starts at {epoch['start_step']})")
        print(f"    Tokens: {epoch['tokens']:,} ({epoch['tokens_millions']}M)")
        print(f"    FLOPs: {epoch['flops']:.2e} ({epoch['flops_in_petaflops']} PetaFLOPs)")
    print()

    # Save to JSON
    output_path = Path("/home/matah/raising-an-llm/training_stats.json")
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Stats saved to: {output_path}")

if __name__ == "__main__":
    main()
